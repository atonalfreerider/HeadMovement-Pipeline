package dev.hm.intake.cloud

import dev.hm.intake.net.ByteArraySource
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.random.Random

class S3ClientTest {
    @get:Rule val tmp = TemporaryFolder()
    private lateinit var s3: FakeS3
    private lateinit var c: S3Client
    private val sleeps = ArrayList<Long>()
    private val job = "j20261126-140501-3fa2"
    private val pre = "hm/jobs/$job/"

    @Before fun setUp() {
        s3 = FakeS3(pageSize = 3)
        c = S3Client({ S3Creds(s3.accessKey, s3.secretKey) }, s3.baseUrl, sleeper = { sleeps += it })
    }
    @After fun tearDown() = s3.close()

    @Test fun putGetHeadDeleteWithVerifiedSignatures() {
        c.putJson(pre + "spec.json", """{"a":1}""")
        assertEquals("""{"a":1}""", c.getText(pre + "spec.json"))
        assertEquals(7L, c.headObject(pre + "spec.json")!!.size)
        assertNull(c.headObject(pre + "nope"))
        assertNull(c.getText(pre + "nope"))
        c.deleteObject(pre + "spec.json")
        assertNull(c.headObject(pre + "spec.json"))
        assertEquals(0, s3.badSignatures.get())
        assertTrue(s3.lastAuthorization!!.startsWith("AWS4-HMAC-SHA256 Credential=${s3.accessKey}/"))
        assertTrue(s3.lastAuthorization!!.contains("/EU-RO-1/s3/aws4_request"))
    }

    @Test fun oddKeyCharactersSignCorrectly() {
        c.putObject(pre + "in/IMG 0412 (1)+ü.MOV", byteArrayOf(1, 2, 3))
        assertArrayEquals(byteArrayOf(1, 2, 3), c.getObject(pre + "in/IMG 0412 (1)+ü.MOV"))
        assertEquals(0, s3.badSignatures.get())
    }

    @Test fun wrongSecretIsRejected() {
        val bad = S3Client({ S3Creds(s3.accessKey, "nope-nope-nope") }, s3.baseUrl, sleeper = {})
        try { bad.getText("hm/cloudjob/CURRENT.json"); fail() } catch (e: S3Error) {
            assertEquals(403, e.status); assertEquals("SignatureDoesNotMatch", e.code)
        }
    }

    @Test fun listFollowsContinuation() {
        for (i in 0 until 8) s3.objects["hm/shelf/classes/c$i/quest_10k/aaaaaaaaaaaa/entry.json"] = "{}".toByteArray()
        s3.objects["hm/other/x"] = ByteArray(1)
        val l = c.list("hm/shelf/classes/")
        assertEquals(8, l.objects.size)
        assertTrue(s3.log.count { it.contains("list-type=2") } >= 3)
    }

    @Test fun rangeGetAndResumableDownload() {
        val data = Random(1).nextBytes(10_000)
        s3.objects["hm/shelf/blobs/sha256/ab/x"] = data
        assertArrayEquals(data.copyOfRange(10, 20), c.getObject("hm/shelf/blobs/sha256/ab/x", 10L..19L))
        val f = tmp.newFile("part")
        f.writeBytes(data.copyOfRange(0, 4000))   // an interrupted earlier download
        assertEquals(10_000L, c.getToFile("hm/shelf/blobs/sha256/ab/x", f, 10_000))
        assertArrayEquals(data, f.readBytes())
        assertTrue(s3.log.last().startsWith("GET"))
        assertEquals(10_000L, c.getToFile("hm/shelf/blobs/sha256/ab/x", f, 10_000))   // already complete: no request
    }

    @Test fun retriesOn503ThenSucceeds() {
        s3.fail503 = 3
        c.putJson(pre + "pod.json", "{}")
        assertEquals(3, sleeps.size)
        assertEquals("{}", s3.objects[pre + "pod.json"]!!.toString(Charsets.UTF_8))
    }

    @Test fun givesUpAfterTenTries() {
        s3.fail503 = 100
        try { c.putJson(pre + "pod.json", "{}"); fail() } catch (e: S3Error) { assertEquals(503, e.status) }
        assertEquals(9, sleeps.size)
    }

    @Test fun multipartUploadsWithRealPartHashes() {
        val data = Random(2).nextBytes(10_500)
        var state: MultipartState? = null
        c.uploadResumable(pre + "in/v.mov", ByteArraySource(data), null, { state = it }, partSize = 4096)
        assertArrayEquals(data, s3.objects[pre + "in/v.mov"])
        assertNull(state)
        assertEquals(3, s3.log.count { it.contains("partNumber=") })
        assertEquals(0, s3.badSignatures.get())
    }

    @Test fun multipartResumesFromListParts() {
        val data = Random(3).nextBytes(4096 * 4 + 7)
        var state: MultipartState? = null
        s3.failPartAlways = 3
        try {
            c.uploadResumable(pre + "in/v.mov", ByteArraySource(data), null, { state = it }, partSize = 4096); fail()
        } catch (e: S3Error) { }
        val st = state!!
        assertEquals(setOf(1, 2), st.etags.keys)
        s3.failPartAlways = null
        s3.log.clear()
        c.uploadResumable(pre + "in/v.mov", ByteArraySource(data), st, { state = it }, partSize = 4096)
        assertArrayEquals(data, s3.objects[pre + "in/v.mov"])
        // parts 1 and 2 were not sent again
        assertEquals(listOf(3, 4, 5), s3.log.filter { it.contains("partNumber=") }.map { Regex("partNumber=(\\d+)").find(it)!!.groupValues[1].toInt() })
        assertTrue(s3.log.any { it.startsWith("GET") && it.contains("uploadId=") })
    }

    @Test fun multipartResumeAfterLostCompleteAnswer() {
        val data = Random(4).nextBytes(9000)
        s3.objects[pre + "in/v.mov"] = data   // completed by an earlier run
        var persisted = false
        c.uploadResumable(pre + "in/v.mov", ByteArraySource(data), MultipartState(pre + "in/v.mov", "gone", 4096, 9000), { persisted = true }, partSize = 4096)
        assertTrue(persisted)
        assertEquals(0, s3.log.count { it.contains("partNumber=") })
    }

    @Test fun prefixGuard() {
        val denied = listOf<() -> Unit>(
            { c.putJson("hm/cloudjob/CURRENT.json", "{}") },
            { c.putJson("hm/jobs/notajob/spec.json", "{}") },
            { c.putJson("hm/jobs/$job", "{}") },
            { c.putJson("hm/jobs/$job/../../code/x", "{}") },
            { c.putJson("hm/shelf/blobs/x", "{}") },
            { c.deleteObject("hm/shelf/classes/x/entry.json") },
            { c.deleteObject("hm/code/x.tar.gz") },
            { c.getText("hm/env/main.tar") },
            { c.getText("hm/bin/cloudjob_entry.sh") },
            { c.list("hm/") },
            { c.list("") },
            { c.getText("/hm/jobs/x") },
            { c.createMultipart("hm/code/x") },
        )
        denied.forEachIndexed { i, f ->
            try { f(); fail("case $i was allowed") } catch (e: S3Guard.Denied) { }
        }
        assertTrue("nothing reached the server", s3.log.isEmpty())
        c.getText("hm/cloudjob/CURRENT.json"); c.getText("hm/jobs/x/status.json"); c.getText("hm/shelf/classes/a/entry.json")
        c.putJson("$pre/spec.json".replace("//", "/"), "{}")
    }
}
