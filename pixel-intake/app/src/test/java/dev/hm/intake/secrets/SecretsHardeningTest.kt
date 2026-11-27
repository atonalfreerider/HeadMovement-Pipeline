package dev.hm.intake.secrets

import dev.hm.intake.cloud.Redact
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/** Regressions from the adversarial review: truncation after scrub, escaped/partial echoes, stale .part, Keystore errors. */
class SecretsHardeningTest {
    @get:Rule val tmp = TemporaryFolder()

    @After fun clearRedact() = Redact.forgetAll()

    private fun expectScrubbed(answer: Pair<Int, String>, value: String, vararg mustNotContain: String) {
        try {
            PodSecretRefs.ensureRunpodSecret({ _, _, _ -> answer }, "hm_x", value); fail()
        } catch (e: PodSecretException) {
            for (s in mustNotContain) assertFalse("leaked '${s.take(6)}…'", e.message!!.contains(s))
        }
    }

    @Test fun longEchoIsScrubbedBeforeTruncation() {
        val value = "TESTONLY-" + "q".repeat(400) + "-TAIL-SECRET-PART"
        // the value starts inside the first 300 chars: truncating first would keep an unmasked prefix of it
        expectScrubbed(500 to "x".repeat(250) + value, value, value.take(40))
    }

    @Test fun jsonEscapedRcloneEchoIsScrubbed() {
        val body = JSONObject().put("value", TestKeys.RCLONE).toString()   // newlines + quotes escaped
        expectScrubbed(422 to "invalid: $body", TestKeys.RCLONE, "TESTONLY-drive-token")
        // a server that does not escape '/' (Go, Python) still gets masked
        val slashy = "[r]\ntype = drive\ntoken = {\"access_token\":\"TESTONLY/slash/token/abc\"}\n"
        expectScrubbed(500 to "echo " + slashy.replace("\n", "\\n").replace("\"", "\\\""), slashy, "TESTONLY/slash/token/abc")
    }

    @Test fun pemLineAndOauthLeafMaskedAfterImport() {
        val v = SecretVault(File(tmp.root, "secrets"), TestKeys.box()) { 0L }
        v.put("ssh_key", "ssh_private_key", TestKeys.SSH)
        v.put("colab_oauth", "colab_oauth", TestKeys.COLAB)
        assertFalse(Redact.scrub("ssh: bad line TESTONLYkeymaterial").contains("TESTONLYkeymaterial"))
        assertFalse(Redact.scrub("grant TESTONLY-refresh-token-xyz").contains("TESTONLY-refresh-token-xyz"))
        assertFalse(Redact.scrub("x TESTONLY-client-secret").contains("TESTONLY-client-secret"))
    }

    @Test fun staleLonePartIsWipedFreshOneKept() {
        val dir = File(tmp.root, "secrets-import").apply { mkdirs() }
        val part = File(dir, "bundle.json.part").apply { writeText("partial " + TestKeys.HF) }
        val vault = SecretVault(File(tmp.root, "secrets"), TestKeys.box()) { 0L }
        val t0 = part.lastModified()
        assertNull(BundleImporter(dir, vault) { t0 + 60_000 }.importIfPresent())
        assertTrue(part.exists())
        assertNull(BundleImporter(dir, vault) { t0 + BundleImporter.STALE_PART_MS + 1 }.importIfPresent())
        assertFalse(part.exists())
    }

    @Test fun keystoreRuntimeFailureDegradesToNull() {
        val dir = File(tmp.root, "secrets")
        SecretVault(dir, TestKeys.box()).put("hf_token", "hf_token", TestKeys.HF)
        val providerFail = SecretVault(dir, JceCipherBox { throw java.security.ProviderException("keystore daemon died") })
        assertNull(providerFail.get("hf_token"))
        assertEquals(SecretStatus.NeedsReprovision, providerFail.status("hf_token"))
    }

    @Test fun ivIsFreshPerSeal() {
        val box = TestKeys.box()
        val a = box.seal("same".toByteArray(), "n|k".toByteArray())
        val b = box.seal("same".toByteArray(), "n|k".toByteArray())
        assertFalse(a.copyOfRange(1, 13).contentEquals(b.copyOfRange(1, 13)))
        assertEquals("same", String(box.open(b, "n|k".toByteArray())))
    }
}
