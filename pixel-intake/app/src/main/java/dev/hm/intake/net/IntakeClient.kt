package dev.hm.intake.net

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/** Client for the dancecap intake API v1 (docs/PIXEL_INTAKE_AND_CLOUD_PLAYBACK.md §5), on HttpURLConnection. */
class IntakeClient(
    baseUrl: String,
    private val token: () -> String?,
    private val connectTimeoutMs: Int = 10_000,
    private val readTimeoutMs: Int = 120_000,
) {
    val base: String = baseUrl.trimEnd('/')

    data class Health(val ok: Boolean, val version: Int, val chunkBytes: Int, val serverTime: Double)
    data class WhoAmI(val device: String, val scopes: List<String>)

    data class FileSpec(
        val fileId: String, val name: String, val size: Long, val sha256: String,
        val mtime: String? = null, val durationS: Double? = null, val width: Int? = null, val height: Int? = null,
        val fps: Double? = null, val rotation: Int? = null, val codec: String? = null,
        val creationTime: String? = null, val receivedVia: String = "share",
    ) {
        fun toWire(): JSONObject = JSONObject()
            .put("file_id", fileId).put("name", name).put("size", size).put("sha256", sha256)
            .put("mtime", mtime ?: JSONObject.NULL).put("duration_s", durationS ?: JSONObject.NULL)
            .put("width", width ?: JSONObject.NULL).put("height", height ?: JSONObject.NULL)
            .put("fps", fps ?: JSONObject.NULL).put("rotation", rotation ?: JSONObject.NULL)
            .put("codec", codec ?: JSONObject.NULL).put("creation_time", creationTime ?: JSONObject.NULL)
            .put("received_via", receivedVia)
    }

    data class BatchFile(val fileId: String, val idx: Int, val storedAs: String, val received: Long, val done: Boolean, val verified: Boolean)
    data class CreatedBatch(val batchId: String, val chunkBytes: Int, val files: List<BatchFile>, val created: Boolean)
    data class FileStatus(val received: Long, val size: Long, val done: Boolean, val verified: Boolean)
    data class PutResult(val received: Long, val done: Boolean, val verified: Boolean)
    data class Completed(val files: JSONArray, val warnings: List<String>)
    data class Submitted(val take: String, val jobId: String?, val state: String, val warnings: List<String>)

    private class Resp(val status: Int, val body: String)

    fun health(): Health {
        val o = JSONObject(call("GET", "/v1/health", auth = false).body)
        return Health(o.optBoolean("ok"), o.optInt("version"), o.optInt("chunk_bytes", DEFAULT_CHUNK), o.optDouble("server_time", 0.0))
    }

    fun whoami(): WhoAmI {
        val o = JSONObject(call("GET", "/v1/whoami").body)
        val sc = o.optJSONArray("scopes")
        return WhoAmI(o.optString("device"), if (sc == null) emptyList() else List(sc.length()) { sc.getString(it) })
    }

    fun createBatch(batchId: String, label: String, device: String, files: List<FileSpec>): CreatedBatch {
        val body = JSONObject().put("batch_id", batchId).put("label", label).put("device", device)
            .put("files", JSONArray(files.map { it.toWire() }))
        val r = call("POST", "/v1/batches", json = body)
        val o = JSONObject(r.body)
        val fa = o.getJSONArray("files")
        val list = List(fa.length()) {
            val f = fa.getJSONObject(it)
            BatchFile(f.getString("file_id"), f.optInt("idx"), f.optString("stored_as"), f.optLong("received"),
                f.optBoolean("done"), f.optBoolean("verified"))
        }
        return CreatedBatch(o.optString("batch_id", batchId), o.optInt("chunk_bytes", DEFAULT_CHUNK), list, r.status == 201)
    }

    fun fileStatus(batchId: String, fileId: String): FileStatus {
        val o = JSONObject(call("GET", "/v1/batches/${enc(batchId)}/files/${enc(fileId)}").body)
        return FileStatus(o.getLong("received"), o.optLong("size"), o.optBoolean("done"), o.optBoolean("verified"))
    }

    /** PUT bytes [start, start+len) of a [size]-byte file. */
    fun putChunk(batchId: String, fileId: String, start: Long, size: Long, data: ByteArray, len: Int = data.size): PutResult {
        require(len > 0) { "empty chunk" }
        val end = start + len - 1
        val r = call("PUT", "/v1/batches/${enc(batchId)}/files/${enc(fileId)}",
            raw = data, rawLen = len, headers = mapOf("Content-Range" to "bytes $start-$end/$size"))
        val o = JSONObject(r.body)
        return PutResult(o.getLong("received"), o.optBoolean("done"), o.optBoolean("verified"))
    }

    fun complete(batchId: String): Completed {
        val o = JSONObject(call("POST", "/v1/batches/${enc(batchId)}/complete", json = JSONObject()).body)
        return Completed(o.optJSONArray("files") ?: JSONArray(), strings(o.optJSONArray("warnings")))
    }

    fun submit(batchId: String, body: JSONObject): Submitted {
        val o = JSONObject(call("POST", "/v1/batches/${enc(batchId)}/submit", json = body).body)
        return Submitted(o.optString("take"), if (o.isNull("job_id")) null else o.optString("job_id"),
            o.optString("state"), strings(o.optJSONArray("warnings")))
    }

    fun listBatches(limit: Int = 50): List<JSONObject> {
        val a = JSONObject(call("GET", "/v1/batches?limit=$limit").body).optJSONArray("batches") ?: JSONArray()
        return List(a.length()) { a.getJSONObject(it) }
    }

    fun getBatch(batchId: String): JSONObject = JSONObject(call("GET", "/v1/batches/${enc(batchId)}").body)

    fun deleteBatch(batchId: String): Boolean =
        JSONObject(call("DELETE", "/v1/batches/${enc(batchId)}").body).optBoolean("deleted")

    // classes / headsets (intake scope) ----------------------------------------------------------

    fun listClasses(): List<ClassInfo> = ClassesWire.parseClasses(JSONObject(call("GET", "/v1/classes").body))

    fun listHeadsets(): List<HeadsetInfo> = ClassesWire.parseHeadsets(JSONObject(call("GET", "/v1/headsets").body))

    /** 202 "publishing" or 200 "queued"; 409 consent|blocked -> [IntakeError.ConsentBlocked]; 404 -> ServerError(unknown_*). */
    fun sendToHeadset(classId: String, headset: String): SendResult {
        val r = call("POST", "/v1/classes/${enc(classId)}/send-to-headset", json = JSONObject().put("headset", headset))
        val o = JSONObject(r.body)
        return SendResult(o.optString("class_id", classId), o.optString("headset", headset), o.optString("state"), r.status)
    }

    /** DELETE: unmark wanted; returns the server's "wanted" (false). */
    fun removeFromHeadset(classId: String, headset: String): Boolean =
        JSONObject(call("DELETE", "/v1/classes/${enc(classId)}/headsets/${enc(headset)}").body).optBoolean("wanted", false)

    // --------------------------------------------------------------------------------------------

    private fun call(
        method: String, path: String, auth: Boolean = true, json: JSONObject? = null,
        raw: ByteArray? = null, rawLen: Int = 0, headers: Map<String, String> = emptyMap(),
    ): Resp {
        val conn = try {
            (URL(base + path).openConnection() as HttpURLConnection)
        } catch (e: IOException) { throw IntakeError.Offline(e) }
        try {
            conn.requestMethod = method
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.useCaches = false
            conn.instanceFollowRedirects = false
            conn.setRequestProperty("Accept", "application/json")
            if (auth) {
                val t = token() ?: throw IntakeError.Unauthorized("not paired")
                conn.setRequestProperty("Authorization", "Bearer $t")
            }
            headers.forEach { (k, v) -> conn.setRequestProperty(k, v) }
            when {
                raw != null -> {
                    conn.doOutput = true
                    conn.setRequestProperty("Content-Type", "application/octet-stream")
                    conn.setFixedLengthStreamingMode(rawLen)
                    conn.outputStream.use { it.write(raw, 0, rawLen) }
                }
                json != null -> {
                    val b = json.toString().toByteArray(Charsets.UTF_8)
                    conn.doOutput = true
                    conn.setRequestProperty("Content-Type", "application/json")
                    conn.setFixedLengthStreamingMode(b.size)
                    conn.outputStream.use { it.write(b) }
                }
            }
            val status = conn.responseCode
            val stream = if (status >= 400) conn.errorStream else conn.inputStream
            val body = stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            if (status in 200..299) return Resp(status, body.ifEmpty { "{}" })
            throw toError(status, body)
        } catch (e: IntakeError) {
            throw e
        } catch (e: IOException) {
            throw IntakeError.Offline(e)
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        const val DEFAULT_CHUNK = 8 * 1024 * 1024

        private fun enc(s: String) = URLEncoder.encode(s, "UTF-8")
        private fun strings(a: JSONArray?) = if (a == null) emptyList() else List(a.length()) { a.optString(it) }

        fun toError(status: Int, body: String): IntakeError {
            val err = runCatching { JSONObject(body).optJSONObject("error") }.getOrNull()
            val code = err?.optString("code").orEmpty().ifEmpty { "http_$status" }
            val msg = err?.optString("message").orEmpty().ifEmpty { body.take(200) }
            val details = err?.optJSONObject("details") ?: JSONObject()
            return when {
                status == 401 -> IntakeError.Unauthorized(msg)
                status == 409 && (code == "consent" || code == "blocked") -> IntakeError.ConsentBlocked(
                    details.optJSONArray("blockers")?.let { a -> List(a.length()) { a.optString(it) } }.orEmpty(), msg)
                status == 403 && code == "scope" -> IntakeError.Scope(msg)
                status == 409 -> IntakeError.Conflict(code, if (details.has("received")) details.getLong("received") else null, details, msg)
                status == 416 -> IntakeError.RangeError(msg)
                status == 422 && code == "sha256_mismatch" -> IntakeError.ShaMismatch(msg)
                else -> IntakeError.ServerError(status, code, msg, details)
            }
        }
    }
}
