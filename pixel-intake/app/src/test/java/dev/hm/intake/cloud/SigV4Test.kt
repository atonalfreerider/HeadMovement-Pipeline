package dev.hm.intake.cloud

import org.junit.Assert.assertEquals
import org.junit.Test

/** AWS published S3 SigV4 examples ("Signature Calculations for the Authorization Header: single chunk"). */
class SigV4Test {
    private val ak = "AKIAIOSFODNN7EXAMPLE"
    private val sk = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    private val date = "20130524T000000Z"
    private val host = "examplebucket.s3.amazonaws.com"

    @Test fun getObjectWithRange() {
        val s = SigV4.sign("GET", "/test.txt", emptyList(),
            mapOf("Host" to host, "Range" to "bytes=0-9", "x-amz-content-sha256" to SigV4.EMPTY_SHA256, "x-amz-date" to date),
            SigV4.EMPTY_SHA256, ak, sk, "us-east-1", "s3", date)
        assertEquals("""
            GET
            /test.txt

            host:examplebucket.s3.amazonaws.com
            range:bytes=0-9
            x-amz-content-sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
            x-amz-date:20130524T000000Z

            host;range;x-amz-content-sha256;x-amz-date
            e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
        """.trimIndent(), s.canonicalRequest)
        assertEquals("""
            AWS4-HMAC-SHA256
            20130524T000000Z
            20130524/us-east-1/s3/aws4_request
            7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972
        """.trimIndent(), s.stringToSign)
        assertEquals("f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41", s.signature)
        assertEquals("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, " +
            "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
            s.authorization)
    }

    @Test fun putObject() {
        val payload = "Welcome to Amazon S3."
        val ph = SigV4.sha256Hex(payload)
        assertEquals("44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072", ph)
        val s = SigV4.sign("PUT", "/" + SigV4.uriEncode("test\$file.text", true), emptyList(),
            mapOf("Host" to host, "Date" to "Fri, 24 May 2013 00:00:00 GMT", "x-amz-date" to date,
                "x-amz-storage-class" to "REDUCED_REDUNDANCY", "x-amz-content-sha256" to ph),
            ph, ak, sk, "us-east-1", "s3", date)
        assertEquals("/test%24file.text", s.canonicalRequest.lines()[1])
        assertEquals("98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd", s.signature)
    }

    @Test fun getBucketLifecycle() {
        val s = SigV4.sign("GET", "/", listOf("lifecycle" to ""),
            mapOf("Host" to host, "x-amz-date" to date, "x-amz-content-sha256" to SigV4.EMPTY_SHA256),
            SigV4.EMPTY_SHA256, ak, sk, "us-east-1", "s3", date)
        assertEquals("lifecycle=", s.canonicalRequest.lines()[2])
        assertEquals("fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543", s.signature)
    }

    @Test fun listObjects() {
        val s = SigV4.sign("GET", "/", listOf("prefix" to "J", "max-keys" to "2"),
            mapOf("Host" to host, "x-amz-date" to date, "x-amz-content-sha256" to SigV4.EMPTY_SHA256),
            SigV4.EMPTY_SHA256, ak, sk, "us-east-1", "s3", date)
        assertEquals("max-keys=2&prefix=J", s.canonicalRequest.lines()[2])
        assertEquals("34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7", s.signature)
    }

    /** Golden canonical request for a path-style Runpod S3 multipart part upload. */
    @Test fun canonicalRequestGolden() {
        val key = "hm/jobs/j20261126-140501-3fa2/in/IMG 0412+x.MOV"
        val uri = "/8ncxy247rb/" + SigV4.uriEncode(key, true)
        val ph = SigV4.sha256Hex("part-bytes")
        val s = SigV4.sign("PUT", uri, listOf("uploadId" to "a/b=c", "partNumber" to "2"),
            mapOf("host" to "s3api-eu-ro-1.runpod.io", "x-amz-content-sha256" to ph, "x-amz-date" to "20261126T140501Z"),
            ph, "user_x", "rps_y", "EU-RO-1", "s3", "20261126T140501Z")
        assertEquals("""
            PUT
            /8ncxy247rb/hm/jobs/j20261126-140501-3fa2/in/IMG%200412%2Bx.MOV
            partNumber=2&uploadId=a%2Fb%3Dc
            host:s3api-eu-ro-1.runpod.io
            x-amz-content-sha256:$ph
            x-amz-date:20261126T140501Z

            host;x-amz-content-sha256;x-amz-date
            $ph
        """.trimIndent(), s.canonicalRequest)
        assert(s.stringToSign.contains("20261126/EU-RO-1/s3/aws4_request"))
    }

    @Test fun amzDate() = assertEquals("20130524T000000Z", SigV4.amzDate(1369353600000L))
}
