package dev.hm.intake.secrets

import dev.hm.intake.cloud.Redact
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class PodSecretRefsTest {
    private data class Call(val method: String, val url: String, val body: String?)

    private class FakeHttp(vararg answers: Pair<Int, String>) {
        val calls = ArrayList<Call>()
        private val q = ArrayDeque(answers.toList())
        val fn: (String, String, String?) -> Pair<Int, String> = { m, u, b -> calls += Call(m, u, b); q.removeFirst() }
    }

    @After fun clearRedact() = Redact.forgetAll()

    @Test fun envRefShape() {
        assertEquals("{{ RUNPOD_SECRET_hm_hf_token }}", PodSecretRefs.envRef(PodSecretRefs.HF_SECRET_NAME))
        assertEquals("hm_colab_oauth", PodSecretRefs.podSecretName("colab_oauth"))
    }

    @Test fun created() {
        val h = FakeHttp(201 to """{"name":"hm_hf_token"}""")
        assertEquals(SecretSync.Created, PodSecretRefs.ensureRunpodSecret(h.fn, "hm_hf_token", TestKeys.HF))
        val c = h.calls.single()
        assertEquals("POST", c.method)
        assertEquals("https://api.runpod.io/v2/account/secrets", c.url)
        val body = JSONObject(c.body!!)
        assertEquals("hm_hf_token", body.getString("name"))
        assertEquals(TestKeys.HF, body.getString("value"))
    }

    @Test fun conflictThenUpdate() {
        val h = FakeHttp(409 to "exists", 200 to "{}")
        assertEquals(SecretSync.Updated, PodSecretRefs.ensureRunpodSecret(h.fn, "hm_hf_token", TestKeys.HF))
        assertEquals(listOf("POST", "PATCH"), h.calls.map { it.method })
        assertEquals("https://api.runpod.io/v2/account/secrets/hm_hf_token", h.calls[1].url)
        assertEquals(TestKeys.HF, JSONObject(h.calls[1].body!!).getString("value"))
    }

    @Test fun forbiddenIsNoScope() {
        assertEquals(SecretSync.NoScope, PodSecretRefs.ensureRunpodSecret(FakeHttp(403 to "forbidden").fn, "hm_hf_token", TestKeys.HF))
        assertEquals(SecretSync.NoScope, PodSecretRefs.ensureRunpodSecret(FakeHttp(401 to "").fn, "hm_hf_token", TestKeys.HF))
    }

    @Test fun errorsNeverCarryTheValue() {
        val short = "abc12"   // below Redact's 8-char minimum: still masked by the exact-value scrub
        for (v in listOf(TestKeys.HF, short)) {
            val echo = FakeHttp(500 to """{"error":"bad value $v"}""")
            try {
                PodSecretRefs.ensureRunpodSecret(echo.fn, "hm_hf_token", v); fail()
            } catch (e: PodSecretException) {
                assertFalse(e.message!!.contains(v)); assertTrue(e.message!!.contains("500"))
            }
            val updFail = FakeHttp(409 to "", 422 to "value $v rejected")
            try {
                PodSecretRefs.ensureRunpodSecret(updFail.fn, "hm_hf_token", v); fail()
            } catch (e: PodSecretException) {
                assertFalse(e.message!!.contains(v))
            }
            val throwing: (String, String, String?) -> Pair<Int, String> = { _, _, b -> throw java.io.IOException("io with body $b") }
            try {
                PodSecretRefs.ensureRunpodSecret(throwing, "hm_hf_token", v); fail()
            } catch (e: PodSecretException) {
                assertFalse(e.message!!.contains(v)); assertTrue(e.message!!.contains("IOException"))
            }
        }
    }
}
