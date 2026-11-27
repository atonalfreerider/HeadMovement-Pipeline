package dev.hm.intake.secrets

import dev.hm.intake.cloud.Redact
import org.json.JSONArray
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

class BundleImporterTest {
    @get:Rule val tmp = TemporaryFolder()

    private val importDir get() = File(tmp.root, "secrets-import").apply { mkdirs() }
    private fun vault(box: CipherBox = TestKeys.box()) = SecretVault(File(tmp.root, "secrets"), box) { 0L }

    @After fun clearRedact() = Redact.forgetAll()

    private fun entry(name: String, kind: String, value: String, fp: String = secretFingerprint(value)) = JSONObject()
        .put("name", name).put("kind", kind).put("created", "2026-11-26T12:00:00Z")
        .put("source", "test").put("fingerprint", fp).put("value", value)

    private fun bundle(vararg entries: JSONObject, schema: String = "hm-credentials", version: Int = 1) = JSONObject()
        .put("schema", schema).put("version", version).put("created", "2026-11-26T12:00:00Z")
        .put("source_host", "abcdef012345").put("secrets", JSONArray(entries.toList())).toString()

    private fun deliver(text: String): File = File(importDir, "bundle.json").apply { writeText(text) }

    private fun fullBundle() = bundle(
        entry("runpod_api_key", "runpod_api_key", TestKeys.RUNPOD),
        entry("hf_token", "hf_token", TestKeys.HF),
        entry("colab_oauth", "colab_oauth", TestKeys.COLAB),
        entry("rclone_drive", "rclone_drive", TestKeys.RCLONE),
        entry("ssh_key", "ssh_private_key", TestKeys.SSH),
    )

    private fun assertGone() {
        assertFalse(File(importDir, "bundle.json").exists())
        assertFalse(File(importDir, "bundle.json.part").exists())
    }

    @Test fun absentGivesNull() {
        assertNull(BundleImporter(importDir, vault()).importIfPresent())
    }

    @Test fun validBundleImportsAll() {
        val v = vault()
        deliver(fullBundle())
        val r = BundleImporter(importDir, v).importIfPresent()!!
        assertTrue(r.errors.toString(), r.ok)
        assertEquals(listOf("runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_key"), r.imported.map { it.name })
        assertEquals(TestKeys.RUNPOD, v.runpodKey())
        assertEquals(TestKeys.HF, v.hfToken())
        assertEquals(TestKeys.COLAB, v.colabOAuthJson())
        assertEquals(TestKeys.RCLONE, v.rcloneDriveSection())
        assertTrue(v.sshKeyPair()!!.second.startsWith("ssh-ed25519"))
        assertFalse(r.toString().contains(TestKeys.RUNPOD))
        assertGone()
    }

    @Test fun badSchemaRejectedAndDeleted() {
        deliver(bundle(entry("hf_token", "hf_token", TestKeys.HF), schema = "something-else"))
        val r = BundleImporter(importDir, vault()).importIfPresent()!!
        assertTrue(r.imported.isEmpty())
        assertEquals(1, r.errors.size)
        assertGone()
        deliver(bundle(entry("hf_token", "hf_token", TestKeys.HF), version = 2))
        assertFalse(BundleImporter(importDir, vault()).importIfPresent()!!.ok)
        assertGone()
    }

    @Test fun fingerprintMismatchIsPartial() {
        val v = vault()
        deliver(bundle(
            entry("runpod_api_key", "runpod_api_key", TestKeys.RUNPOD),
            entry("hf_token", "hf_token", TestKeys.HF, fp = "00000000"),
            entry("Bad Name", "hf_token", "hf_TESTONLY-badname-value"),
            entry("dup", "hf_token", "hf_TESTONLY-dup-1"),
            entry("dup", "hf_token", "hf_TESTONLY-dup-2"),
            entry("colab_oauth", "colab_oauth", """{"type":"authorized_user","client_id":"x"}"""),
            entry("weird", "password", "TESTONLY-unknown-kind"),
        ))
        val r = BundleImporter(importDir, v).importIfPresent()!!
        assertEquals(listOf("runpod_api_key", "dup"), r.imported.map { it.name })
        assertEquals(5, r.errors.size)
        assertTrue(r.errors.any { it.contains("'hf_token'") && it.contains("fingerprint") })
        assertTrue(r.errors.any { it.contains("duplicate") })
        assertNull(v.get("hf_token"))
        val all = r.errors.joinToString("\n")
        for (s in listOf(TestKeys.HF, "hf_TESTONLY-badname-value", "TESTONLY-unknown-kind", "hf_TESTONLY-dup-2"))
            assertFalse(all.contains(s))
        assertGone()
    }

    @Test fun malformedJsonDeleted() {
        deliver("{not json " + TestKeys.HF)
        val r = BundleImporter(importDir, vault()).importIfPresent()!!
        assertFalse(r.ok)
        assertFalse(r.errors.joinToString().contains(TestKeys.HF))
        assertGone()
    }

    @Test fun storeExceptionScrubbedAndFileStillDeleted() {
        val leaky = object : CipherBox {
            override fun seal(plain: ByteArray, aad: ByteArray): ByteArray =
                throw IllegalStateException("boom while sealing " + String(plain))
            override fun open(blob: ByteArray, aad: ByteArray): ByteArray = throw IllegalStateException("no")
        }
        val f = deliver(fullBundle())
        val r = BundleImporter(importDir, vault(leaky)).importIfPresent()!!
        assertTrue(r.imported.isEmpty())
        assertEquals(5, r.errors.size)
        val all = r.errors.joinToString("\n")
        for (s in listOf(TestKeys.RUNPOD, TestKeys.HF, "TESTONLY-refresh-token-xyz", "TESTONLY-drive-token", "TESTONLYkeymaterial"))
            assertFalse(s, all.contains(s))
        assertTrue(all.contains(Redact.MASK))
        assertFalse(f.exists())
        assertGone()
    }

    @Test fun partFileCleanedUp() {
        File(importDir, "bundle.json.part").writeText("stale " + TestKeys.HF)
        deliver(fullBundle())
        BundleImporter(importDir, vault()).importIfPresent()!!
        assertGone()
    }

    @Test fun partAloneIsLeftForTheWriter() {
        File(importDir, "bundle.json.part").writeText("in flight")
        assertNull(BundleImporter(importDir, vault()).importIfPresent())
        assertTrue(File(importDir, "bundle.json.part").exists())
    }

    @Test fun overOneMiBRefusedAndDeleted() {
        val big = bundle(entry("hf_token", "hf_token", TestKeys.HF)).dropLast(1) +
            ",\"pad\":\"" + "x".repeat(1 shl 20) + "\"}"
        deliver(big)
        val v = vault()
        val r = BundleImporter(importDir, v).importIfPresent()!!
        assertTrue(r.imported.isEmpty())
        assertTrue(r.errors.single().contains("limit"))
        assertNull(v.hfToken())
        assertGone()
    }

    @Test fun exactlyAtLimitIsAccepted() {
        val base = bundle(entry("hf_token", "hf_token", TestKeys.HF)).dropLast(1) + ",\"pad\":\"\"}"
        val padded = base.dropLast(2) + "x".repeat((1 shl 20) - base.length) + "\"}"
        assertEquals(1 shl 20, padded.toByteArray().size)
        deliver(padded)
        val r = BundleImporter(importDir, vault()).importIfPresent()!!
        assertTrue(r.errors.toString(), r.ok)
        assertGone()
    }
}
