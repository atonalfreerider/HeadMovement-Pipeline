package dev.hm.intake.cloud

import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RedactTest {
    @After fun tearDown() = Redact.forgetAll()

    @Test fun authorizationHeadersAndTokenShapesAreMasked() {
        val raw = """
            > PUT /8ncxy247rb/hm/jobs/x HTTP/1.1
            > Authorization: AWS4-HMAC-SHA256 Credential=user_ABCDEF123/20261126/EU-RO-1/s3/aws4_request, SignedHeaders=host, Signature=0123abcd
            > authorization: Bearer rpa_SECRETSECRET
            headers={Authorization=[Bearer rpa_ZZZZZZZZ], Host=[x]}
            token hmq_abcdefghijk and rps_qwertyuiop
        """.trimIndent()
        val s = Redact.scrub(raw)
        listOf("user_ABCDEF123", "0123abcd", "rpa_SECRETSECRET", "rpa_ZZZZZZZZ", "hmq_abcdefghijk", "rps_qwertyuiop").forEach {
            assertFalse("$it leaked: $s", s.contains(it))
        }
        assertTrue(s.contains("PUT /8ncxy247rb/hm/jobs/x"))
    }

    @Test fun registeredValuesAreMaskedAnywhere() {
        Redact.register("plainsecretvalue42")
        val e = CloudException("failed with key plainsecretvalue42 in it")
        assertFalse(e.message!!.contains("plainsecretvalue42"))
        assertFalse(Redact.describe(RuntimeException("x plainsecretvalue42")).contains("plainsecretvalue42"))
    }

    @Test fun clientErrorsNeverCarryTheKeys() {
        FakeS3().use { s3 ->
            val c = S3Client({ S3Creds(s3.accessKey, "wrong-secret-value-123") }, s3.baseUrl, sleeper = {})
            Redact.register("wrong-secret-value-123")
            val e = runCatching { c.getText("hm/cloudjob/CURRENT.json") }.exceptionOrNull()!!
            assertTrue(e.message!!, e.message!!.contains("SignatureDoesNotMatch"))
            assertFalse(e.message!!.contains("wrong-secret-value-123"))
            assertFalse(e.message!!.contains("Signature="))
            assertFalse(CloudKeys("rpa_abcdefgh1234", "user_xyz98765", "rps_sssss9999").toString().contains("abcdefgh"))
        }
    }
}
