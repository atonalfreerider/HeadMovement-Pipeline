package dev.hm.intake.secrets

import dev.hm.intake.cloud.Redact
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SecretVaultTest {
    @get:Rule val tmp = TemporaryFolder()

    private fun vault(dir: File = File(tmp.root, "secrets"), box: CipherBox = TestKeys.box()) =
        SecretVault(dir, box) { 1_800_000_000_000L }

    @After fun clearRedact() = Redact.forgetAll()

    @Test fun roundTripAndMeta() {
        val v = vault()
        val info = v.put("hf_token", "hf_token", TestKeys.HF, source = "~/.secrets/api-keys/x.txt", created = "2026-11-26T12:00:00Z")
        assertEquals(secretFingerprint(TestKeys.HF), info.fingerprint)
        assertEquals(8, info.fingerprint.length)
        assertEquals(TestKeys.HF, v.get("hf_token"))
        assertEquals(TestKeys.HF, v.hfToken())
        assertEquals(SecretStatus.Present, v.status("hf_token"))
        assertEquals(SecretStatus.Missing, v.status("runpod_api_key"))
        assertEquals(listOf("hf_token"), v.list().map { it.name })
        val listed = v.list().single()
        assertEquals("2026-11-26T12:00:00Z", listed.created)
        assertEquals("2027-01-15T08:00:00Z", listed.importedAt)

        // blob layout: version byte, 12-byte IV, ciphertext + 16-byte tag
        val blob = File(tmp.root, "secrets/hf_token.bin").readBytes()
        assertEquals(0x01.toByte(), blob[0])
        assertEquals(1 + 12 + TestKeys.HF.toByteArray().size + 16, blob.size)
        assertFalse(String(blob, Charsets.ISO_8859_1).contains(TestKeys.HF))

        // overwrite keeps one meta entry
        v.put("hf_token", "hf_token", TestKeys.HF + "2")
        assertEquals(1, v.list().size)
        assertEquals(TestKeys.HF + "2", v.get("hf_token"))
    }

    @Test fun metaJsonHasNoValues() {
        val v = vault()
        v.put("runpod_api_key", "runpod_api_key", TestKeys.RUNPOD)
        v.put("colab_oauth", "colab_oauth", TestKeys.COLAB)
        v.put("ssh_key", "ssh_private_key", TestKeys.SSH)
        val meta = File(tmp.root, "secrets/meta.json").readText()
        for (secret in listOf(TestKeys.RUNPOD, "TESTONLY-refresh-token-xyz", "TESTONLY-client-secret", "TESTONLYkeymaterial"))
            assertFalse(meta.contains(secret))
        assertEquals(3, JSONObject(meta).getJSONArray("secrets").length())
        assertFalse(meta.contains("\"value\""))
    }

    @Test fun tamperOneByteGivesNull() {
        val v = vault()
        v.put("hf_token", "hf_token", TestKeys.HF)
        val f = File(tmp.root, "secrets/hf_token.bin")
        val b = f.readBytes()
        b[b.size - 5] = (b[b.size - 5].toInt() xor 0x01).toByte()
        f.writeBytes(b)
        assertNull(v.get("hf_token"))
        assertEquals(SecretStatus.NeedsReprovision, v.status("hf_token"))
    }

    @Test fun renamedBlobFailsOnAad() {
        val v = vault()
        v.put("hf_token", "hf_token", TestKeys.HF)
        v.put("hf_token_b", "hf_token", "hf_TESTONLY-other-token")
        File(tmp.root, "secrets/hf_token.bin").copyTo(File(tmp.root, "secrets/hf_token_b.bin"), overwrite = true)
        assertNull(v.get("hf_token_b"))
        assertEquals(TestKeys.HF, v.get("hf_token"))
    }

    @Test fun newKeyAfterReinstallNeedsReprovision() {
        val dir = File(tmp.root, "secrets")
        vault(dir).put("runpod_api_key", "runpod_api_key", TestKeys.RUNPOD)
        val other = vault(dir, TestKeys.box())   // fresh Keystore key, same files
        assertNull(other.get("runpod_api_key"))
        assertEquals(SecretStatus.NeedsReprovision, other.status("runpod_api_key"))
        // a key provider that cannot produce a key at all also degrades to null
        val broken = vault(dir, JceCipherBox { throw java.security.UnrecoverableKeyException("gone") })
        assertNull(broken.get("runpod_api_key"))
    }

    @Test fun toStringsAreRedacted() {
        val v = vault()
        val info = v.put("runpod_api_key", "runpod_api_key", TestKeys.RUNPOD)
        assertFalse(info.toString().contains(TestKeys.RUNPOD))
        val sv = v.reveal("runpod_api_key")!!
        assertEquals("SecretValue(runpod_api_key, ****)", sv.toString())
        assertEquals(TestKeys.RUNPOD, sv.reveal())
        assertFalse("$sv".contains(TestKeys.RUNPOD))
        // get() registered the value with Redact
        assertEquals("x ${Redact.MASK} y", Redact.scrub("x ${TestKeys.RUNPOD} y"))
        val env = ColabCredential.toOrchestratorEnv(v)
        assertEquals(TestKeys.RUNPOD, env["HM_CRED_RUNPOD_API_KEY"])
        assertFalse(env.toString().contains(TestKeys.RUNPOD))
        val colab = ColabCredential.parse(TestKeys.COLAB)!!
        assertTrue(colab.isComplete)
        assertFalse(colab.toString().contains("TESTONLY"))
    }

    @Test fun accessorsAndForget() {
        val v = vault()
        v.put("colab_oauth", "colab_oauth", TestKeys.COLAB)
        v.put("rclone_drive", "rclone_drive", TestKeys.RCLONE)
        v.put("ssh_key", "ssh_private_key", TestKeys.SSH)
        assertEquals(TestKeys.COLAB, v.colabOAuthJson())
        assertEquals(TestKeys.RCLONE, v.rcloneDriveSection())
        val (priv, pub) = v.sshKeyPair()!!
        assertTrue(priv.contains("TESTONLYkeymaterial"))
        assertTrue(pub.startsWith("ssh-ed25519"))
        v.forget("ssh_key")
        assertNull(v.sshKeyPair())
        assertFalse(File(tmp.root, "secrets/ssh_key.bin").exists())
        assertEquals(2, v.list().size)
        v.forgetAll()
        assertTrue(v.list().isEmpty())
        assertTrue(File(tmp.root, "secrets").listFiles()!!.isEmpty())
    }

    @Test fun shellExportsQuote() {
        val env = SecretEnv(mapOf("HM_CRED_X" to "a'b"))
        assertEquals("export HM_CRED_X='a'\\''b'\n", env.toShellExports())
    }

    @Test(expected = IllegalArgumentException::class) fun badNameRejected() { vault().put("Bad-Name", "hf_token", "v") }
    @Test(expected = IllegalArgumentException::class) fun badKindRejected() { vault().put("ok", "password", "v") }
}
