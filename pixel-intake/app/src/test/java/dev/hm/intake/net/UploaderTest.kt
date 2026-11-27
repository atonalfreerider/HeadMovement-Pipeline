package dev.hm.intake.net

import dev.hm.intake.model.TakeForm
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import kotlin.random.Random

class UploaderTest {
    private lateinit var server: FakeIntakeServer
    private lateinit var client: IntakeClient
    private val chunk = 1024
    private val sleeps = mutableListOf<Long>()

    @Before fun setUp() {
        server = FakeIntakeServer(chunkBytes = chunk)
        client = IntakeClient(server.baseUrl, { server.token }, connectTimeoutMs = 2000, readTimeoutMs = 5000)
    }

    @After fun tearDown() = server.close()

    private fun bytes(n: Int, seed: Int = n) = Random(seed).nextBytes(n)

    private fun file(id: String, data: ByteArray, name: String = "IMG_$id.MOV"): Uploader.UploadFile {
        val src = ByteArraySource(data)
        return Uploader.UploadFile(IntakeClient.FileSpec(id, name, data.size.toLong(), Hashing.sha256(src)), src)
    }

    private fun uploader(listener: Uploader.Listener = Uploader.Listener.NONE) =
        Uploader(client, listener, sleeper = { sleeps += it }, random = Random(1))

    private fun form() = TakeForm(
        take = "class_20261126_1", leadName = "Lucas", leadStatureM = 1.80, followName = "Luiza", followStatureM = 1.65,
        level = "professional", category = "demo", date = "2026-11-26",
        confirmedAtMs = 1_790_000_000_000, songTitle = "Song", songArtist = "Artist",
    )

    @Test fun healthAndWhoami() {
        val h = client.health()
        assertTrue(h.ok); assertEquals(1, h.version); assertEquals(chunk, h.chunkBytes)
        assertEquals("pixel", client.whoami().device)
    }

    @Test fun freshUploadOddSizes() {
        val files = listOf(
            file("file_small_0001", bytes(17)),                 // 0 < size < chunk
            file("file_exact_0002", bytes(chunk * 3)),          // multiple of chunk
            file("file_plus1_0003", bytes(chunk + 1)),          // chunk + 1
        )
        val res = uploader().run("batch_fresh_1", "class", "pixel", files, Wire.submitBody(form()))
        for (f in files) assertArrayEquals((f.source as ByteArraySource).bytes, server.fileBytes("batch_fresh_1", f.spec.fileId))
        assertEquals(1 + 3 + 2, server.puts.size)
        assertEquals(listOf("file_plus1_0003 0-1023/1025", "file_plus1_0003 1024-1024/1025"), server.puts.takeLast(2))
        assertEquals("submitted", res.submitted!!.state)
        assertEquals("job-1", res.submitted!!.jobId)
        assertEquals(3, res.completed.files.length())
    }

    @Test fun resumeAfterCrashMidFile() {
        val data = bytes(chunk * 4 + 10)
        val f = file("file_crash_0001", data)
        var n = 0
        val crashing = object : Uploader.Listener {
            override fun onProgress(fileId: String, received: Long, size: Long, done: Boolean, verified: Boolean) {
                if (received > 0 && ++n == 2) throw IllegalStateException("process killed")
            }
        }
        try {
            uploader(crashing).run("batch_crash_1", "c", "pixel", listOf(f), null)
            fail("expected crash")
        } catch (e: IllegalStateException) { /* simulated crash */ }
        val before = server.puts.size
        assertEquals(2, before)
        assertEquals(chunk * 2L, server.batches["batch_crash_1"]!!.files["file_crash_0001"]!!.received)

        // new process: new Uploader instance resumes from the server's offset
        uploader().run("batch_crash_1", "c", "pixel", listOf(file("file_crash_0001", data)), null)
        assertEquals("file_crash_0001 2048-3071/4106", server.puts[before])
        assertEquals(5, server.puts.size)
        assertArrayEquals(data, server.fileBytes("batch_crash_1", "file_crash_0001"))
    }

    @Test fun conflictResync() {
        // The server stores the chunk but the response is lost (503). The client retries the same chunk,
        // gets 409 offset_mismatch with received, and continues from there.
        val data = bytes(chunk * 3)
        server.lostPutResponses = 1
        uploader().run("batch_409_1", "c", "pixel", listOf(file("file_conf_0001", data)), null)
        assertEquals(listOf(
            "file_conf_0001 0-1023/3072",
            "file_conf_0001 0-1023/3072",      // retry -> 409 {received:1024}
            "file_conf_0001 1024-2047/3072",
            "file_conf_0001 2048-3071/3072",
        ), server.puts)
        assertEquals(1, sleeps.size)
        assertArrayEquals(data, server.fileBytes("batch_409_1", "file_conf_0001"))
    }

    @Test fun directConflictUsesReceived() {
        val data = bytes(chunk * 2)
        val f = file("file_conf_0002", data)
        client.createBatch("batch_409_2", "c", "pixel", listOf(f.spec))
        // another (stale) client already sent the first chunk
        client.putChunk("batch_409_2", "file_conf_0002", 0, data.size.toLong(), data.copyOfRange(0, chunk))
        try {
            client.putChunk("batch_409_2", "file_conf_0002", 0, data.size.toLong(), data.copyOfRange(0, chunk))
            fail("expected 409")
        } catch (e: IntakeError.Conflict) {
            assertEquals("offset_mismatch", e.code); assertEquals(chunk.toLong(), e.received)
        }
        uploader().run("batch_409_2", "c", "pixel", listOf(f), null)
        assertArrayEquals(data, server.fileBytes("batch_409_2", "file_conf_0002"))
    }

    @Test fun shaMismatchRestartsFile() {
        val data = bytes(chunk * 2 + 5)
        server.shaMismatchesToForce = 1
        var hashes = 0
        val up = Uploader(client, sleeper = { }, hasher = { hashes++; Hashing.sha256(it) })
        up.run("batch_sha_1", "c", "pixel", listOf(file("file_sha_0001", data)), null)
        assertEquals(1, hashes)
        assertEquals(6, server.puts.size)   // 3 chunks, mismatch, 3 again
        assertEquals("file_sha_0001 0-1023/2053", server.puts[3])
        assertArrayEquals(data, server.fileBytes("batch_sha_1", "file_sha_0001"))
    }

    @Test fun shaMismatchTwiceFailsFile() {
        server.shaMismatchesToForce = 5
        val failed = mutableListOf<String>()
        val l = object : Uploader.Listener {
            override fun onFileFailed(fileId: String, reason: String) { failed += fileId }
        }
        try {
            uploader(l).run("batch_sha_2", "c", "pixel", listOf(file("file_sha_0002", bytes(100))), null)
            fail("expected FileFailed")
        } catch (e: Uploader.FileFailed) { assertEquals("file_sha_0002", e.fileId) }
        assertEquals(listOf("file_sha_0002"), failed)
    }

    @Test fun unauthorizedSurfaced() {
        val bad = IntakeClient(server.baseUrl, { "x".repeat(43) })
        try {
            Uploader(bad, sleeper = { }).run("batch_401_1", "c", "pixel", listOf(file("file_auth_0001", bytes(10))), null)
            fail("expected 401")
        } catch (e: IntakeError.Unauthorized) { /* ok */ }
        // health needs no token
        assertTrue(bad.health().ok)
        // no token at all
        try { IntakeClient(server.baseUrl, { null }).whoami(); fail() } catch (e: IntakeError.Unauthorized) { }
    }

    @Test fun insufficientStorageSurfaced() {
        server.failCreateWith = 507
        try {
            uploader().run("batch_507_1", "c", "pixel", listOf(file("file_disk_0001", bytes(10))), null)
            fail("expected 507")
        } catch (e: IntakeError.ServerError) {
            assertEquals(507, e.status); assertEquals("insufficient_storage", e.code); assertFalse(e.retryable)
        }
        assertTrue(sleeps.isEmpty())
    }

    @Test fun transientFailuresBackOffThenGiveUp() {
        server.transientFailures = 3
        uploader().run("batch_503_1", "c", "pixel", listOf(file("file_tr_0001", bytes(10))), null)
        assertEquals(3, sleeps.size)
        assertTrue(sleeps[0] in 1_500L..2_500L)
        assertTrue(sleeps[1] in 3_000L..5_000L)

        server.transientFailures = 100
        try {
            uploader().run("batch_503_2", "c", "pixel", listOf(file("file_tr_0002", bytes(10))), null)
            fail("expected GaveUp")
        } catch (e: Uploader.GaveUp) { }
    }

    @Test fun backoffCappedAtFiveMinutes() {
        val u = uploader()
        for (a in 1..20) assertTrue(u.backoffMs(a) <= 300_000L)
        assertTrue(u.backoffMs(20) >= 225_000L)
    }

    @Test fun offlineIsTyped() {
        val port = server.baseUrl.substringAfterLast(':')
        server.close()
        try { IntakeClient("http://127.0.0.1:$port", { "t" }, 500, 500).health(); fail() }
        catch (e: IntakeError.Offline) { }
    }

    @Test fun submitBodyShapeMatchesContract() {
        uploader().run("batch_sub_1", "c", "pixel", listOf(file("file_sub_0001", bytes(10))), Wire.submitBody(form()))
        val b = server.submitBodies.single()
        assertEquals(setOf("take", "dancers", "dance", "consent", "song"), b.keyz())
        assertEquals("class_20261126_1", b.getString("take"))
        val d = b.getJSONObject("dancers")
        assertEquals(setOf("lead", "follow"), d.keyz())
        assertEquals(setOf("name", "stature_m"), d.getJSONObject("lead").keyz())
        assertEquals("Lucas", d.getJSONObject("lead").getString("name"))
        assertEquals(1.80, d.getJSONObject("lead").getDouble("stature_m"), 1e-9)
        assertEquals(setOf("name", "stature_m"), d.getJSONObject("follow").keyz())
        val dance = b.getJSONObject("dance")
        assertEquals(setOf("level", "category", "date"), dance.keyz())
        assertEquals("professional", dance.getString("level"))
        val c = b.getJSONObject("consent")
        // owner attestation, sent automatically: all scopes true for both dancers
        assertEquals(setOf("lead", "follow", "owner_attested", "confirmed_by", "confirmed_at"), c.keyz())
        assertTrue(c.getBoolean("owner_attested"))
        for (who in listOf("lead", "follow")) {
            assertEquals(setOf("cloud_processing", "publication"), c.getJSONObject(who).keyz())
            assertTrue(c.getJSONObject(who).getBoolean("cloud_processing"))
            assertTrue(c.getJSONObject(who).getBoolean("publication"))
        }
        assertEquals("owner", c.getString("confirmed_by"))
        assertTrue(c.getString("confirmed_at").matches(Regex("^\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\dZ$")))
        assertEquals(setOf("title", "artist"), b.getJSONObject("song").keyz())

        // song absent -> explicit null; no date -> no date key
        val b2 = Wire.submitBody(form().copy(songTitle = null, songArtist = null, date = null))
        assertTrue(b2.isNull("song"))
        assertEquals(setOf("level", "category"), b2.getJSONObject("dance").keyz())

        // idempotent re-submit returns the same answer
        val again = client.submit("batch_sub_1", Wire.submitBody(form()))
        assertEquals("job-1", again.jobId)
        assertEquals(1, server.submitBodies.size)
    }

    @Test fun createBatchWireShapeAndIdempotence() {
        val f = file("file_cb_00001", bytes(10))
        val r1 = client.createBatch("batch_cb_1", "c", "pixel", listOf(f.spec))
        val r2 = client.createBatch("batch_cb_1", "c", "pixel", listOf(f.spec))
        assertTrue(r1.created); assertFalse(r2.created)
        assertEquals("01_img_file_cb_00001.mov", r1.files[0].storedAs)
        val wire = f.spec.toWire()
        assertEquals(setOf("file_id", "name", "size", "sha256", "mtime", "duration_s", "width", "height", "fps",
            "rotation", "codec", "creation_time", "received_via"), wire.keyz())
        try {
            client.createBatch("batch_cb_1", "c", "pixel", listOf(file("file_cb_00002", bytes(11)).spec)); fail()
        } catch (e: IntakeError.Conflict) { assertEquals("batch_conflict", e.code); assertNull(e.received) }
    }

    @Test fun routeSwitchMidUploadResumesFromServerOffset() {
        // USB route = a proxy that forwards 2 chunk PUTs, forwards the 3rd and then dies before answering
        // (the server stored it). The uploader asks for another route (Tailscale = direct), re-reads the
        // file's offset there and continues without resending the stored chunk.
        val data = bytes(chunk * 5 + 10)
        UnpluggableProxy(server.baseUrl, forwardPutsThenUnplug = 2).use { usb ->
            val usbClient = IntakeClient(usb.baseUrl, { server.token }, 2000, 5000)
            val switched = mutableListOf<String>()
            val listener = object : Uploader.Listener {
                override fun onRouteChanged(baseUrl: String) { switched += baseUrl }
            }
            val up = Uploader(usbClient, listener, sleeper = { sleeps += it }, random = Random(1),
                reroute = { cur -> if (usb.unplugged && cur.base != client.base) client else null })
            val res = up.run("batch_route_1", "c", "pixel", listOf(file("file_route_001", data)), Wire.submitBody(form()))
            assertTrue(usb.unplugged)
            assertEquals(listOf(server.baseUrl), switched)
            assertEquals(server.baseUrl, up.client.base)
            assertEquals(listOf(
                "file_route_001 0-1023/5130",
                "file_route_001 1024-2047/5130",
                "file_route_001 2048-3071/5130",     // stored, response lost on the USB route
                "file_route_001 3072-4095/5130",     // resumed on the other route at the server's offset
                "file_route_001 4096-5119/5130",
                "file_route_001 5120-5129/5130",
            ), server.puts)
            assertTrue("no backoff sleep on a route switch", sleeps.isEmpty())
            assertArrayEquals(data, server.fileBytes("batch_route_1", "file_route_001"))
            assertEquals("submitted", res.submitted!!.state)
        }
    }

    @Test fun noOtherRouteFallsBackToBackoff() {
        val data = bytes(chunk * 2)
        UnpluggableProxy(server.baseUrl, forwardPutsThenUnplug = 0).use { usb ->
            val up = Uploader(IntakeClient(usb.baseUrl, { server.token }, 2000, 5000), sleeper = { sleeps += it },
                random = Random(1), maxConsecutiveFailures = 3, reroute = { null })
            try { up.run("batch_route_2", "c", "pixel", listOf(file("file_route_002", data)), null); fail() }
            catch (e: Uploader.GaveUp) { }
            assertEquals(2, sleeps.size)
            assertEquals(chunk.toLong(), server.batches["batch_route_2"]!!.files["file_route_002"]!!.received)
        }
    }

    @Test fun listGetDelete() {
        uploader().run("batch_ld_1", "c", "pixel", listOf(file("file_ld_00001", bytes(10))), null)
        assertEquals("batch_ld_1", client.listBatches().single().getString("batch_id"))
        assertEquals("complete", client.getBatch("batch_ld_1").getString("state"))
        assertTrue(client.deleteBatch("batch_ld_1"))
        try { client.getBatch("batch_ld_1"); fail() } catch (e: IntakeError.ServerError) { assertEquals(404, e.status) }
    }
}

/** Key set via keys(); Android's compile-time org.json stub has no keySet(). */
internal fun org.json.JSONObject.keyz(): Set<String> = keys().asSequence().toSet()
