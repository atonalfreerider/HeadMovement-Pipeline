package dev.hm.intake.net

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.InetSocketAddress
import java.security.MessageDigest

/** In-memory implementation of the intake API v1 contract on the JDK HttpServer. */
class FakeIntakeServer(val token: String = "t".repeat(43), val chunkBytes: Int = 1024) : AutoCloseable {
    class FileState(val fileId: String, val idx: Int, val name: String, val size: Long, val sha256: String) {
        val data = ByteArrayOutputStream()
        var done = false
        var verified = false
        val received: Long get() = data.size().toLong()
    }

    class BatchState(val id: String, val filesJson: String, val files: LinkedHashMap<String, FileState>) {
        var state = "uploading"
        var submitted: JSONObject? = null
        var submitBody: JSONObject? = null
    }

    val batches = LinkedHashMap<String, BatchState>()
    val puts = mutableListOf<String>()            // "fileId start-end/size"
    val submitBodies = mutableListOf<JSONObject>()

    /** class_id -> ClassInfo JSON (REMOTE_AND_HEADSET.md §11); tests fill it via [addClass]. */
    val classes = LinkedHashMap<String, JSONObject>()
    val headsets = LinkedHashMap<String, JSONObject>()
    val headsetCalls = mutableListOf<String>()   // "POST class/headset", "DELETE class/headset"

    fun addHeadset(name: String, tier: String = "quest_10k") {
        headsets[name] = JSONObject().put("name", name).put("tier", tier).put("created", 1.79e9).put("revoked", false)
            .put("last_seen", JSONObject.NULL).put("installed", JSONArray()).put("free_bytes", JSONObject.NULL)
    }

    /** [published] = version already on the shelf for every headset (send answers 200 queued), else 202 publishing. */
    /** [publishable] false = not ready (no film / no export); send answers 409 blocked with [blockers]. */
    fun addClass(id: String, created: Double, publishable: Boolean = true, blockers: List<String> = emptyList(), published: String? = null) {
        val hs = JSONObject()
        headsets.keys.forEach { h ->
            hs.put(h, JSONObject().put("wanted", false).put("published_version", published ?: JSONObject.NULL)
                .put("installed_version", JSONObject.NULL).put("job", JSONObject.NULL))
        }
        classes[id] = JSONObject().put("class_id", id).put("take", id).put("capture", "Mono_Test").put("title", "Class $id")
            .put("subtitle", "test").put("created", created).put("has_splats", true)
            .put("consent", JSONObject().put("lead", JSONObject().put("publication", true))
                .put("follow", JSONObject().put("publication", true)).put("owner_attested", true))
            .put("publishable", publishable).put("blockers", JSONArray(blockers)).put("headsets", hs)
    }

    // test hooks
    @Volatile var shaMismatchesToForce = 0
    @Volatile var lostPutResponses = 0              // process the PUT, then answer 503
    @Volatile var failCreateWith: Int? = null
    @Volatile var transientFailures = 0             // answer 503 without processing

    private val server: HttpServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    val baseUrl: String get() = "http://127.0.0.1:${server.address.port}"

    init {
        server.createContext("/") { ex -> synchronized(this) { handle(ex) } }
        server.start()
    }

    private var closed = false
    override fun close() { if (!closed) { closed = true; server.stop(0) } }

    private fun send(ex: HttpExchange, status: Int, body: JSONObject) {
        val b = body.toString().toByteArray()
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(status, b.size.toLong())
        ex.responseBody.use { it.write(b) }
    }

    private fun err(ex: HttpExchange, status: Int, code: String, details: JSONObject = JSONObject()) =
        send(ex, status, JSONObject().put("error", JSONObject().put("code", code).put("message", code).put("details", details)))

    private fun handle(ex: HttpExchange) {
        val path = ex.requestURI.path
        val m = ex.requestMethod
        val body = ex.requestBody.readBytes()
        if (path == "/v1/health" && m == "GET") {
            return send(ex, 200, JSONObject().put("ok", true).put("version", 1).put("chunk_bytes", chunkBytes)
                .put("server_time", System.currentTimeMillis() / 1000.0))
        }
        if (ex.requestHeaders.getFirst("Authorization") != "Bearer $token") return err(ex, 401, "unauthorized")
        if (transientFailures > 0) { transientFailures--; return err(ex, 503, "unavailable") }
        val seg = path.trim('/').split('/')
        if (seg.getOrNull(1) == "classes" || seg.getOrNull(1) == "headsets") return classesRoute(ex, m, seg, body)
        when {
            path == "/v1/whoami" -> send(ex, 200, JSONObject().put("device", "pixel").put("scopes", JSONArray(listOf("intake"))))
            path == "/v1/batches" && m == "POST" -> create(ex, JSONObject(String(body)))
            path == "/v1/batches" && m == "GET" -> send(ex, 200, JSONObject().put("batches", JSONArray(batches.values.map {
                JSONObject().put("batch_id", it.id).put("state", it.state)
            })))
            seg.size == 5 && seg[3] == "files" -> {
                val b = batches[seg[2]] ?: return err(ex, 404, "not_found")
                val f = b.files[seg[4]] ?: return err(ex, 404, "not_found")
                if (m == "GET") send(ex, 200, JSONObject().put("received", f.received).put("size", f.size)
                    .put("done", f.done).put("verified", f.verified))
                else put(ex, f, body)
            }
            seg.size == 4 && seg[3] == "complete" -> {
                val b = batches[seg[2]] ?: return err(ex, 404, "not_found")
                val missing = b.files.values.filter { !it.verified }.map { it.fileId }
                if (missing.isNotEmpty()) return err(ex, 409, "incomplete", JSONObject().put("missing", JSONArray(missing)))
                if (b.state == "uploading") b.state = "complete"
                send(ex, 200, JSONObject().put("files", JSONArray(b.files.values.map {
                    JSONObject().put("file_id", it.fileId).put("idx", it.idx).put("ok", true)
                })).put("warnings", JSONArray()))
            }
            seg.size == 4 && seg[3] == "submit" -> {
                val b = batches[seg[2]] ?: return err(ex, 404, "not_found")
                b.submitted?.let { return send(ex, 202, it) }
                if (b.state != "complete") return err(ex, 409, "not_complete")
                val req = JSONObject(String(body))
                submitBodies += req
                b.submitBody = req
                b.state = "submitted"
                val resp = JSONObject().put("take", req.getString("take")).put("job_id", "job-1")
                    .put("state", "submitted").put("warnings", JSONArray())
                b.submitted = resp
                send(ex, 202, resp)
            }
            seg.size == 3 && m == "GET" -> {
                val b = batches[seg[2]] ?: return err(ex, 404, "not_found")
                send(ex, 200, JSONObject().put("batch_id", b.id).put("state", b.state))
            }
            seg.size == 3 && m == "DELETE" -> {
                val b = batches[seg[2]] ?: return err(ex, 404, "not_found")
                if (b.state != "uploading" && b.state != "complete") return err(ex, 409, "submitted")
                batches.remove(b.id)
                send(ex, 200, JSONObject().put("deleted", true))
            }
            else -> err(ex, 404, "not_found")
        }
    }

    private fun classesRoute(ex: HttpExchange, m: String, seg: List<String>, body: ByteArray) {
        when {
            seg.size == 2 && seg[1] == "headsets" && m == "GET" ->
                send(ex, 200, JSONObject().put("headsets", JSONArray(headsets.values.toList())))
            seg.size == 2 && seg[1] == "classes" && m == "GET" ->
                send(ex, 200, JSONObject().put("classes", JSONArray(classes.values.sortedByDescending { it.getDouble("created") })))
            seg.size == 4 && seg[3] == "send-to-headset" && m == "POST" -> {
                val c = classes[seg[2]] ?: return err(ex, 404, "unknown_class")
                val h = JSONObject(String(body)).optString("headset")
                headsetCalls += "POST ${seg[2]}/$h"
                val st = c.getJSONObject("headsets").optJSONObject(h) ?: return err(ex, 404, "unknown_headset")
                if (!c.getBoolean("publishable"))
                    return err(ex, 409, "blocked", JSONObject().put("blockers", c.getJSONArray("blockers")))
                st.put("wanted", true)
                if (!st.isNull("published_version")) {
                    send(ex, 200, JSONObject().put("class_id", seg[2]).put("headset", h).put("state", "queued"))
                } else {
                    st.put("job", JSONObject().put("state", "running").put("label", "publish ${seg[2]}").put("started", 1.79e9))
                    send(ex, 202, JSONObject().put("class_id", seg[2]).put("headset", h).put("state", "publishing"))
                }
            }
            seg.size == 5 && seg[3] == "headsets" && m == "DELETE" -> {
                val c = classes[seg[2]] ?: return err(ex, 404, "unknown_class")
                headsetCalls += "DELETE ${seg[2]}/${seg[4]}"
                val st = c.getJSONObject("headsets").optJSONObject(seg[4]) ?: return err(ex, 404, "unknown_headset")
                st.put("wanted", false)
                send(ex, 200, JSONObject().put("class_id", seg[2]).put("headset", seg[4]).put("wanted", false))
            }
            else -> err(ex, 404, "not_found")
        }
    }

    private fun create(ex: HttpExchange, req: JSONObject) {
        failCreateWith?.let { return err(ex, it, if (it == 507) "insufficient_storage" else "error") }
        val id = req.getString("batch_id")
        val filesJson = req.getJSONArray("files").toString()
        val existing = batches[id]
        if (existing != null && existing.filesJson != filesJson) return err(ex, 409, "batch_conflict")
        val b = existing ?: run {
            val fa = req.getJSONArray("files")
            val map = LinkedHashMap<String, FileState>()
            for (i in 0 until fa.length()) {
                val f = fa.getJSONObject(i)
                map[f.getString("file_id")] = FileState(f.getString("file_id"), i + 1, f.getString("name"), f.getLong("size"), f.getString("sha256"))
            }
            BatchState(id, filesJson, map).also { batches[id] = it }
        }
        send(ex, if (existing == null) 201 else 200, JSONObject().put("batch_id", id).put("chunk_bytes", chunkBytes)
            .put("files", JSONArray(b.files.values.map {
                JSONObject().put("file_id", it.fileId).put("idx", it.idx)
                    .put("stored_as", "%02d_%s".format(it.idx, it.name.lowercase()))
                    .put("received", it.received).put("done", it.done).put("verified", it.verified)
            })))
    }

    private val RANGE = Regex("^bytes (\\d+)-(\\d+)/(\\d+)$")

    private fun put(ex: HttpExchange, f: FileState, body: ByteArray) {
        val cr = ex.requestHeaders.getFirst("Content-Range") ?: return err(ex, 416, "bad_range")
        val mm = RANGE.matchEntire(cr) ?: return err(ex, 416, "bad_range")
        val (s, e, total) = mm.destructured.toList().map { it.toLong() }
        puts += "${f.fileId} $s-$e/$total"
        if (total != f.size || e < s || e >= total || body.size.toLong() != e - s + 1 || body.size > chunkBytes)
            return err(ex, 416, "bad_range")
        if (s != f.received) return err(ex, 409, "offset_mismatch", JSONObject().put("received", f.received))
        f.data.write(body)
        if (f.received == f.size) {
            val sha = MessageDigest.getInstance("SHA-256").digest(f.data.toByteArray()).joinToString("") { "%02x".format(it) }
            if (sha != f.sha256 || shaMismatchesToForce > 0) {
                if (shaMismatchesToForce > 0) shaMismatchesToForce--
                f.data.reset()
                return err(ex, 422, "sha256_mismatch")
            }
            f.done = true; f.verified = true
        }
        if (lostPutResponses > 0) { lostPutResponses--; return err(ex, 503, "lost") }
        send(ex, 200, JSONObject().put("received", f.received).put("done", f.done).put("verified", f.verified))
    }

    fun fileBytes(batchId: String, fileId: String): ByteArray = batches[batchId]!!.files[fileId]!!.data.toByteArray()
}
