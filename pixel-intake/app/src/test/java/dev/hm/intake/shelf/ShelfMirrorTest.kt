package dev.hm.intake.shelf

import dev.hm.intake.cloud.FakeS3
import dev.hm.intake.cloud.S3Client
import dev.hm.intake.cloud.S3Creds
import dev.hm.intake.cloud.SigV4
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.random.Random

class ShelfMirrorTest {
    @get:Rule val tmp = TemporaryFolder()
    private lateinit var s3: FakeS3
    private lateinit var mirror: ShelfMirror
    private val a = Random(1).nextBytes(7000)
    private val b = Random(2).nextBytes(300)
    private lateinit var manifest: String

    @Before fun setUp() {
        s3 = FakeS3()
        mirror = ShelfMirror(S3Client({ S3Creds(s3.accessKey, s3.secretKey) }, s3.baseUrl, sleeper = {}), LocalShelf(tmp.newFolder("shelf")))
        for (x in listOf(a, b)) { val h = SigV4.sha256Hex(x); s3.objects["hm/shelf/blobs/sha256/${h.take(2)}/$h"] = x }
        manifest = JSONObject().put("schema", 1).put("class_id", "zouk1").put("version", "0123456789ab").put("tier", "quest_10k")
            .put("files", JSONArray().put(JSONObject().put("path", "a.bin").put("sha256", SigV4.sha256Hex(a)).put("size", a.size))
                .put(JSONObject().put("path", "b.bin").put("sha256", SigV4.sha256Hex(b)).put("size", b.size))).toString()
        val pre = "hm/shelf/classes/zouk1/quest_10k/0123456789ab/"
        s3.objects[pre + "manifest.json"] = manifest.toByteArray()
        s3.objects[pre + "entry.json"] = JSONObject().put("class_id", "zouk1").put("version", "0123456789ab").put("title", "Zouk")
            .put("subtitle", "").put("capture", "Mono_x").put("bytes", 7300).put("manifest_sha256", SigV4.sha256Hex(manifest))
            .put("tier", "quest_10k").put("created", 1795010000).toString().toByteArray()
    }
    @After fun tearDown() = s3.close()

    @Test fun listsRemoteAndDownloadsVerified() {
        val r = mirror.listRemote().single()
        assertEquals("zouk1", r.entry.classId); assertFalse(r.local)
        // a partial blob from an interrupted download resumes
        val ha = SigV4.sha256Hex(a)
        val part = java.io.File(mirror.shelf.blobFile(ha).parentFile.apply { mkdirs() }, "$ha.part")
        part.writeBytes(a.copyOfRange(0, 1000))
        val e = mirror.download("zouk1", "quest_10k", "0123456789ab", SigV4.sha256Hex(manifest))
        assertEquals("Zouk", e.title)
        assertArrayEquals(a, mirror.shelf.blobFile(ha).readBytes())
        assertTrue(s3.log.any { it.contains(ha) })
        assertTrue(mirror.listRemote().single().local)
        assertEquals(setOf(ha, SigV4.sha256Hex(b)), mirror.shelf.referencedBlobs("quest_10k"))
        assertEquals("zouk1", mirror.shelf.catalogFor("quest_10k").keys.single())
        mirror.shelf.remove("zouk1")
        assertTrue(mirror.shelf.catalogFor("quest_10k").isEmpty())
        assertFalse(mirror.shelf.blobFile(ha).exists())
    }

    @Test fun corruptBlobIsRejected() {
        val ha = SigV4.sha256Hex(a)
        s3.objects["hm/shelf/blobs/sha256/${ha.take(2)}/$ha"] = Random(99).nextBytes(7000)
        try { mirror.download("zouk1", "quest_10k", "0123456789ab", null); fail() } catch (e: Exception) { assertTrue(e.message!!.contains("sha256")) }
        assertTrue(mirror.shelf.catalogFor("quest_10k").isEmpty())   // no entry.json without every blob
    }

    @Test fun manifestShaMismatchIsRejected() {
        try { mirror.download("zouk1", "quest_10k", "0123456789ab", "0".repeat(64)); fail() } catch (e: Exception) { }
    }
}
