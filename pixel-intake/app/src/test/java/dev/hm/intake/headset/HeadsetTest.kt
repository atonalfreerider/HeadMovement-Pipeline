package dev.hm.intake.headset

import dev.hm.intake.cloud.SigV4
import dev.hm.intake.shelf.LocalShelf
import dev.hm.intake.shelf.ShelfEntry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.HttpURLConnection
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.security.KeyPairGenerator
import java.security.Signature
import java.security.cert.CertificateFactory
import java.security.cert.X509Certificate
import java.security.spec.ECGenParameterSpec
import java.util.Date
import kotlin.random.Random

class IdentityTest {
    @Test fun keyCheckAndPhoneId() {
        val spki = "0001e240" + "a".repeat(56)          // 0x0001e240 = 123456
        assertEquals("123456", PhoneIdentity.keyCheckOf(spki))
        assertEquals("0001e240aaaaaaaa", PhoneIdentity.phoneIdOf(spki))
        assertEquals("000000", PhoneIdentity.keyCheckOf("000f4240" + "0".repeat(56)))   // 1000000 % 1e6
        assertEquals("967295", PhoneIdentity.keyCheckOf("ffffffff" + "0".repeat(56)))   // 4294967295 % 1e6
    }

    @Test fun selfSignedCertParsesAndVerifies() {
        val kp = KeyPairGenerator.getInstance("EC").apply { initialize(ECGenParameterSpec("secp256r1")) }.generateKeyPair()
        val spki = PhoneIdentity.spkiSha256(kp.public)
        val der = SelfSignedCert.build(kp.public, "classcap-" + spki.take(16), Date(1795000000000L), Date(1795000000000L + 20L * 365 * 86400_000),
            java.math.BigInteger.valueOf(0x7fabcdefL)) { tbs ->
            Signature.getInstance("SHA256withECDSA").run { initSign(kp.private); update(tbs); sign() }
        }
        val cert = CertificateFactory.getInstance("X.509").generateCertificate(der.inputStream()) as X509Certificate
        cert.verify(kp.public)
        assertEquals(3, cert.version)
        assertEquals("CN=classcap-${spki.take(16)}", cert.subjectX500Principal.name)
        assertEquals(cert.subjectX500Principal, cert.issuerX500Principal)
        assertEquals(spki, PhoneIdentity.spkiSha256(cert))
        assertTrue(cert.notAfter.after(Date(1795000000000L + 19L * 365 * 86400_000)))   // GeneralizedTime past 2050
        assertEquals("SHA256withECDSA", cert.sigAlgName)
    }
}

class PairingWindowTest {
    private var now = 0L
    private val w = PairingWindow({ now }, java.util.Random(5))

    @Test fun singleUse() {
        val s = w.open()
        assertEquals(6, s.code.length)
        assertEquals(PairingWindow.Result.OK, w.attempt(s.code))
        assertEquals(PairingWindow.Result.EXPIRED, w.attempt(s.code))
    }

    @Test fun expires() {
        val s = w.open()
        now += 120_000
        assertEquals(PairingWindow.Result.EXPIRED, w.attempt(s.code))
    }

    @Test fun fiveWrongTriesEndTheWindow() {
        val s = w.open()
        val wrong = if (s.code == "000000") "000001" else "000000"
        repeat(4) { assertEquals(PairingWindow.Result.BAD_CODE, w.attempt(wrong)) }
        assertEquals(PairingWindow.Result.TOO_MANY, w.attempt(wrong))
        assertEquals(PairingWindow.Result.TOO_MANY, w.attempt(s.code))
        assertFalse(w.isOpen)
    }

    @Test fun noWindow() = assertEquals(PairingWindow.Result.EXPIRED, PairingWindow({ 0 }).attempt("123456"))
}

class DiscoveryTest {
    private val id = PhoneIdentity("ab".repeat(32), "Pixel 10")

    @Test fun pairOnlyWhileWindowOpen() {
        assertNull(Discovery.reply("""{"hm":"pair?","v":1}""", id, 8443, listOf("192.168.1.23"), false))
        val r = JSONObject(Discovery.reply("""{"hm":"pair?","v":1}""", id, 8443, listOf("192.168.1.23", "10.42.0.1"), true)!!)
        assertEquals("here", r.getString("hm")); assertEquals(1, r.getInt("v")); assertEquals(id.phoneId, r.getString("phone_id"))
        assertEquals(8443, r.getInt("port")); assertEquals(id.spkiSha256, r.getString("spki_sha256")); assertEquals("Pixel 10", r.getString("name"))
        assertEquals(2, r.getJSONArray("addrs").length())
    }

    @Test fun whereOnlyForOwnId() {
        assertNull(Discovery.reply("""{"hm":"where?","v":1,"phone_id":"0000000000000000"}""", id, 8443, emptyList(), false))
        assertTrue(Discovery.reply("""{"hm":"where?","v":1,"phone_id":"${id.phoneId}"}""", id, 8443, emptyList(), false) != null)
        assertNull(Discovery.reply("""{"hm":"where?","v":2,"phone_id":"${id.phoneId}"}""", id, 8443, emptyList(), false))
        assertNull(Discovery.reply("garbage", id, 8443, emptyList(), true))
    }

    @Test fun udpRoundTrip() {
        val port = java.net.DatagramSocket(0).use { it.localPort }
        val d = DiscoveryResponder({ id }, 8443, { true }, port) { it.printStackTrace() }
        d.start()
        try {
            Thread.sleep(200)
            java.net.DatagramSocket().use { s ->
                s.soTimeout = 3000
                val b = """{"hm":"pair?","v":1}""".toByteArray()
                s.send(java.net.DatagramPacket(b, b.size, java.net.InetAddress.getLoopbackAddress(), port))
                val buf = ByteArray(2048); val p = java.net.DatagramPacket(buf, buf.size)
                s.receive(p)
                assertEquals(id.phoneId, JSONObject(String(p.data, 0, p.length)).getString("phone_id"))
            }
        } finally { d.stop() }
    }
}

/** The §9.7 routes over a real socket (plain TCP in the JVM; TLS is checked on the device). */
class HeadsetServerTest {
    @get:Rule val tmp = TemporaryFolder()
    private lateinit var shelf: LocalShelf
    private lateinit var reg: HeadsetRegistry
    private lateinit var pairing: PairingWindow
    private lateinit var server: MiniHttpServer
    private val id = PhoneIdentity("cd".repeat(32), "Pixel 10")
    private var nowMs = 1795010000_000L
    private val blob = Random(9).nextBytes(5000)
    private val blobSha = SigV4.sha256Hex(blob)
    private val other = Random(10).nextBytes(100)
    private val otherSha = SigV4.sha256Hex(other)
    private lateinit var base: String

    @Before fun setUp() {
        shelf = LocalShelf(tmp.newFolder("shelf"))
        reg = HeadsetRegistry(File(tmp.root, "headsets.json")) { nowMs / 1000 }
        pairing = PairingWindow({ nowMs })
        val api = HeadsetApi(shelf, reg, pairing, { id }, { nowMs / 1000 })
        server = MiniHttpServer(ServerSocket(0, 50, java.net.InetAddress.getLoopbackAddress()), api::handle).start()
        base = "http://127.0.0.1:${server.port}"
        // one class on the shelf + one stray blob not in any manifest
        put(shelf.blobFile(blobSha), blob); put(shelf.blobFile(otherSha), other)
        val man = JSONObject().put("schema", 1).put("class_id", "zouk1").put("version", "0123456789ab").put("tier", "quest_10k")
            .put("files", JSONArray().put(JSONObject().put("path", "x.bin").put("sha256", blobSha).put("size", blob.size)))
        put(shelf.manifestFile("zouk1", "quest_10k", "0123456789ab"), man.toString().toByteArray())
        put(shelf.entryFile("zouk1", "quest_10k", "0123456789ab"), ShelfEntry("zouk1", "0123456789ab", "quest_10k", "Zouk", "s", "Mono_x", 5000, SigV4.sha256Hex(man.toString()), 1.0).toJson().toString().toByteArray())
    }
    @After fun tearDown() = server.stop()

    private fun put(f: File, b: ByteArray) { f.parentFile.mkdirs(); f.writeBytes(b) }

    class R(val status: Int, val headers: Map<String, String>, val body: ByteArray) { val json get() = JSONObject(String(body)) }

    private fun call(method: String, path: String, token: String? = null, body: String? = null, range: String? = null): R {
        val c = URL(base + path).openConnection() as HttpURLConnection
        c.requestMethod = method
        token?.let { c.setRequestProperty("Authorization", "Bearer $it") }
        range?.let { c.setRequestProperty("Range", it) }
        if (body != null) { c.doOutput = true; c.setRequestProperty("Content-Type", "application/json"); c.outputStream.use { it.write(body.toByteArray()) } }
        val st = c.responseCode
        val b = (if (st >= 400) c.errorStream else c.inputStream)?.use { it.readBytes() } ?: ByteArray(0)
        val h = c.headerFields.filterKeys { it != null }.mapKeys { it.key.lowercase() }.mapValues { it.value.first() }
        return R(st, h, b)
    }

    private fun paired(name: String = "quest3"): String {
        val code = pairing.open().code
        val r = call("POST", "/v1/pair", body = """{"code":"$code","headset":"$name","app_version":"1.0"}""")
        assertEquals(200, r.status)
        return r.json.getString("token")
    }

    @Test fun healthWithoutToken() {
        val r = call("GET", "/v1/health")
        assertEquals(200, r.status)
        assertTrue(r.json.getBoolean("ok")); assertEquals(1, r.json.getInt("version")); assertEquals("classcap", r.json.getString("server"))
        assertEquals(id.phoneId, r.json.getString("phone_id"))
    }

    @Test fun pairingFlow() {
        assertEquals(410, call("POST", "/v1/pair", body = """{"code":"123456","headset":"quest3"}""").status)
        val code = pairing.open().code
        assertEquals(400, call("POST", "/v1/pair", body = """{"code":"$code","headset":"Quest 3!"}""").status)
        val wrong = if (code == "000000") "000001" else "000000"
        val bad = call("POST", "/v1/pair", body = """{"code":"$wrong","headset":"quest3"}""")
        assertEquals(401, bad.status); assertEquals("bad_code", bad.json.getJSONObject("error").getString("code"))
        val ok = call("POST", "/v1/pair", body = """{"code":"$code","headset":"quest3","app_version":"0.9"}""")
        assertEquals(200, ok.status)
        val t = ok.json.getString("token")
        assertTrue(t.startsWith("hmq_")); assertEquals(4 + 43, t.length)
        assertEquals("quest3", ok.json.getString("headset")); assertEquals("quest_10k", ok.json.getString("tier"))
        assertEquals(id.spkiSha256, ok.json.getString("spki_sha256")); assertEquals(id.phoneId, ok.json.getString("phone_id"))
        assertFalse(File(tmp.root, "headsets.json").readText().contains(t))          // only the hash is stored
        assertEquals(410, call("POST", "/v1/pair", body = """{"code":"$code","headset":"quest3"}""").status)   // single use
    }

    @Test fun pairWindowExpiresAndLimitsTries() {
        var code = pairing.open().code
        nowMs += 121_000
        assertEquals(410, call("POST", "/v1/pair", body = """{"code":"$code","headset":"quest3"}""").status)
        code = pairing.open().code
        val wrong = if (code == "000000") "000001" else "000000"
        repeat(4) { assertEquals(401, call("POST", "/v1/pair", body = """{"code":"$wrong","headset":"q"}""").status) }
        val last = call("POST", "/v1/pair", body = """{"code":"$wrong","headset":"q"}""")
        assertEquals(429, last.status); assertEquals("too_many", last.json.getJSONObject("error").getString("code"))
        assertEquals(429, call("POST", "/v1/pair", body = """{"code":"$code","headset":"q"}""").status)
    }

    @Test fun authRequired() {
        assertEquals(401, call("GET", "/v1/headset/catalog").status)
        assertEquals(401, call("GET", "/v1/headset/catalog", "hmq_nope").status)
        val t = paired()
        assertEquals(200, call("GET", "/v1/headset/catalog", t).status)
        reg.revoke("quest3")
        val r = call("GET", "/v1/headset/catalog", t)
        assertEquals(401, r.status); assertEquals("unauthorized", r.json.getJSONObject("error").getString("code"))
    }

    @Test fun catalogManifestWantReport() {
        val t = paired()
        val cat = call("GET", "/v1/headset/catalog", t).json
        assertEquals(1, cat.getInt("schema")); assertEquals("quest3", cat.getString("headset"))
        val c = cat.getJSONArray("classes").getJSONObject(0)
        assertEquals("zouk1", c.getString("class_id")); assertEquals("0123456789ab", c.getString("version")); assertFalse(c.getBoolean("wanted"))
        val m = call("GET", "/v1/headset/manifest/zouk1/0123456789ab", t)
        assertEquals(200, m.status); assertEquals(c.getString("manifest_sha256"), SigV4.sha256Hex(m.body))
        assertEquals(404, call("GET", "/v1/headset/manifest/zouk1/ffffffffffff", t).status)
        assertEquals(422, call("POST", "/v1/headset/want", t, """{"class_id":"zouk1","wanted":"yes"}""").status)
        assertEquals(404, call("POST", "/v1/headset/want", t, """{"class_id":"nope","wanted":true}""").status)
        assertEquals(200, call("POST", "/v1/headset/want", t, """{"class_id":"zouk1","wanted":true}""").status)
        assertTrue(call("GET", "/v1/headset/catalog", t).json.getJSONArray("classes").getJSONObject(0).getBoolean("wanted"))
        assertEquals(200, call("POST", "/v1/headset/report", t, """{"installed":[{"class_id":"zouk1","version":"0123456789ab"},{"class_id":"BAD!","version":"x"}],"free_bytes":123456789,"app_version":"1.2"}""").status)
        val h = reg.value["quest3"]!!
        assertEquals(listOf(Installed("zouk1", "0123456789ab")), h.installed); assertEquals(123456789L, h.freeBytes); assertEquals("1.2", h.appVersion)
        call("POST", "/v1/headset/report", t, """{"installed":[]}""")
        assertNull(reg.value["quest3"]!!.freeBytes)
    }

    @Test fun blobFullRangeAnd416() {
        val t = paired()
        val full = call("GET", "/v1/headset/blob/$blobSha", t)
        assertEquals(200, full.status); assertArrayEquals(blob, full.body)
        assertEquals("\"$blobSha\"", full.headers["etag"]); assertEquals("bytes", full.headers["accept-ranges"])
        val part = call("GET", "/v1/headset/blob/$blobSha", t, range = "bytes=100-199")
        assertEquals(206, part.status); assertArrayEquals(blob.copyOfRange(100, 200), part.body)
        assertEquals("bytes 100-199/5000", part.headers["content-range"])
        val tail = call("GET", "/v1/headset/blob/$blobSha", t, range = "bytes=4990-")
        assertEquals(206, tail.status); assertArrayEquals(blob.copyOfRange(4990, 5000), tail.body)
        val over = call("GET", "/v1/headset/blob/$blobSha", t, range = "bytes=5000-")
        assertEquals(416, over.status); assertEquals("bytes */5000", over.headers["content-range"])
        assertEquals(416, call("GET", "/v1/headset/blob/$blobSha", t, range = "bytes=300-200").status)
        val clipped = call("GET", "/v1/headset/blob/$blobSha", t, range = "bytes=4000-99999")
        assertEquals(206, clipped.status); assertEquals("bytes 4000-4999/5000", clipped.headers["content-range"])
    }

    @Test fun unknownOrUnreferencedBlobIs404() {
        val t = paired()
        assertEquals(404, call("GET", "/v1/headset/blob/${"0".repeat(64)}", t).status)
        assertEquals(404, call("GET", "/v1/headset/blob/$otherSha", t).status)      // on disk but in no manifest
        assertEquals(404, call("GET", "/v1/headset/blob/..%2F..%2Fx", t).status)
        assertEquals(404, call("GET", "/v1/nope").status)
    }

    @Test fun keepAliveServesSeveralRequestsOnOneConnection() {
        val t = paired()
        Socket("127.0.0.1", server.port).use { s ->
            val out = s.getOutputStream(); val inp = s.getInputStream().bufferedReader(Charsets.ISO_8859_1)
            repeat(3) {
                out.write("GET /v1/headset/blob/$blobSha HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer $t\r\nRange: bytes=0-9\r\n\r\n".toByteArray()); out.flush()
                assertEquals("HTTP/1.1 206 Partial Content", inp.readLine())
                var len = 0
                while (true) { val l = inp.readLine(); if (l.isEmpty()) break; if (l.startsWith("Content-Length:")) len = l.substringAfter(':').trim().toInt() }
                val buf = CharArray(len); var off = 0
                while (off < len) off += inp.read(buf, off, len - off)
                assertEquals(10, len)
            }
        }
    }
}
