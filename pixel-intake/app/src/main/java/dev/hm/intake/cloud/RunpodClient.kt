package dev.hm.intake.cloud

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/** A pod as REST v2 returns it (docs/RUNPOD_REST_V2.md §3), reduced to what the app reads. */
data class Pod(
    val id: String, val name: String, val status: String, val costPerHr: Double,
    val gpuId: String?, val gpuCount: Int, val createdAt: String?, val image: String?,
) {
    val isJobPod: Boolean get() = name.startsWith(RunpodClient.JOB_PREFIX)
    val jobId: String? get() = if (isJobPod) name.removePrefix(RunpodClient.JOB_PREFIX).takeIf { Volume.JOB_ID_RE.matches(it) } else null
    val gone: Boolean get() = status in setOf("EXITED", "TERMINATED", "ERROR")

    companion object {
        fun parse(o: JSONObject): Pod {
            val gpu = o.optJSONObject("gpu")
            return Pod(
                o.optString("id"), o.optString("name"), o.optString("status", o.optString("desiredStatus")),
                o.optDouble("cost", o.optDouble("costPerHr", 0.0)).let { if (it.isNaN()) 0.0 else it },
                gpu?.optString("id")?.ifEmpty { null }, gpu?.optInt("count", 0) ?: 0,
                o.optString("createdAt").ifEmpty { null }, o.optString("image").ifEmpty { null },
            )
        }
    }
}

/** A GPU type from GET /v2/catalog/gpus with its stock in the volume's data center. */
data class GpuOffer(
    val id: String, val name: String, val memoryGb: Int, val securePrice: Double?, val maxSecure: Int,
    val availability: String, val dcAvailability: String?,
) {
    /** Stock in [Volume.DATA_CENTER] (the volume lives there): anything but NONE / missing. */
    val inStock: Boolean get() = dcAvailability != null && dcAvailability != "NONE"
}

sealed class RunpodError(msg: String) : CloudException(msg) {
    class NoStock(val gpuId: String, msg: String) : RunpodError("no stock for $gpuId: $msg")
    class Balance(msg: String) : RunpodError("402 balance too low: $msg")
    class Unauthorized(msg: String) : RunpodError("401 Runpod key rejected: $msg")
    class Http(val status: Int, msg: String) : RunpodError("Runpod $status: $msg")
    class Unreachable(msg: String) : RunpodError("Runpod unreachable: $msg")
}

/**
 * Runpod REST v2 (`https://api.runpod.io/v2`, Bearer key). Only the calls ClassCap needs; the create body is fixed
 * by [PodBody] (§9.4) and the client never builds any other pod.
 */
class RunpodClient(
    private val apiKey: () -> String,
    baseUrl: String = BASE,
    private val sleeper: (Long) -> Unit = { Thread.sleep(it) },
    private val connectTimeoutMs: Int = 15_000,
    private val readTimeoutMs: Int = 60_000,
) {
    val base = baseUrl.trimEnd('/')

    class Resp(val status: Int, val body: String, val retryAfter: String?)

    private fun exchange(method: String, path: String, json: JSONObject? = null): Resp {
        val conn = URL(base + path).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.instanceFollowRedirects = false
            conn.setRequestProperty("Authorization", "Bearer " + apiKey())
            conn.setRequestProperty("Accept", "application/json")
            conn.setRequestProperty("User-Agent", "classcap")
            if (json != null) {
                val b = json.toString().toByteArray(Charsets.UTF_8)
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                conn.setFixedLengthStreamingMode(b.size)
                conn.outputStream.use { it.write(b) }
            }
            val st = conn.responseCode
            val s = (if (st >= 400) conn.errorStream else conn.inputStream)?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            return Resp(st, s, conn.getHeaderField("Retry-After"))
        } catch (e: IOException) {
            throw RunpodError.Unreachable(Redact.describe(e))
        } finally {
            conn.disconnect()
        }
    }

    private fun detail(r: Resp): String = runCatching {
        val o = JSONObject(r.body)
        o.optString("detail").ifEmpty { o.optString("title") }.ifEmpty { o.optString("error") }
    }.getOrNull()?.ifEmpty { null } ?: r.body.take(200)

    private fun fail(r: Resp): Nothing = when (r.status) {
        401, 403 -> throw RunpodError.Unauthorized(detail(r))
        402 -> throw RunpodError.Balance(detail(r))
        else -> throw RunpodError.Http(r.status, detail(r))
    }

    /** GETs retry a few times on 5xx / 429 / network errors. */
    private fun get(path: String, okStatuses: Set<Int> = emptySet()): Resp {
        var last: Exception? = null
        for (i in 0 until 4) {
            try {
                val r = exchange("GET", path)
                if (r.status in 200..299 || r.status in okStatuses) return r
                if (r.status == 429 || r.status >= 500) { last = RunpodError.Http(r.status, detail(r)); sleeper(retryAfterMs(r.retryAfter, i)); continue }
                fail(r)
            } catch (e: RunpodError.Unreachable) {
                last = e; sleeper(1000L shl i)
            }
        }
        throw last ?: RunpodError.Unreachable("?")
    }

    private fun retryAfterMs(h: String?, attempt: Int): Long =
        h?.trim()?.toLongOrNull()?.coerceIn(1, 120)?.times(1000) ?: (2000L shl minOf(attempt, 4))

    fun getPod(id: String): Pod? {
        val r = get("/pods/" + enc(id), okStatuses = setOf(404))
        return if (r.status == 404) null else Pod.parse(JSONObject(r.body))
    }

    /** Every pod on the account (follows the cursor). */
    fun listPods(): List<Pod> {
        val out = ArrayList<Pod>()
        var cursor: String? = null
        var pages = 0
        do {
            val r = get("/pods" + (cursor?.let { "?cursor=" + enc(it) } ?: ""))
            val t = r.body.trim()
            if (t.startsWith("[")) { val a = JSONArray(t); for (i in 0 until a.length()) out += Pod.parse(a.getJSONObject(i)); break }
            val o = JSONObject(t)
            o.optJSONArray("pods")?.let { a -> for (i in 0 until a.length()) out += Pod.parse(a.getJSONObject(i)) }
            val pg = o.optJSONObject("pagination")
            cursor = if (pg?.optBoolean("hasNextPage") == true) pg.optString("nextCursor").ifEmpty { null } else null
            pages++
        } while (cursor != null && pages < 50)
        return out
    }

    /** Pods named hmjob-* (the only ones the app may ever delete). */
    fun listJobPods(): List<Pod> = listPods().filter { it.isJobPod }

    fun findByName(name: String): Pod? = listPods().firstOrNull { it.name == name && !it.gone }

    /** DELETE /pods/{id}; on failure POST /pods/{id}/action terminate. True when the pod is gone. Only hmjob-* pods. */
    fun deletePod(id: String, name: String): Boolean {
        require(name.startsWith(JOB_PREFIX)) { "refusing to delete a pod not named $JOB_PREFIX*" }
        for (i in 0 until 3) {
            val r = runCatching { exchange("DELETE", "/pods/" + enc(id)) }.getOrNull()
            if (r != null && (r.status in 200..299 || r.status == 404)) return true
            val t = runCatching { exchange("POST", "/pods/" + enc(id) + "/action", JSONObject().put("action", "terminate")) }.getOrNull()
            if (t != null && (t.status in 200..299 || t.status == 404)) return true
            sleeper(1500L shl i)
        }
        return false
    }

    fun balance(): Double {
        val o = JSONObject(get("/billing/balance").body)
        return o.optDouble("balanceAmount", o.optDouble("clientBalance", Double.NaN))
    }

    /** Actual spend of one pod (sum of the billing records); null if the API has none yet. */
    fun podCost(podId: String): Double? {
        val r = get("/billing/pods?bucketSize=day&podId=" + enc(podId), okStatuses = setOf(404))
        if (r.status == 404) return null
        val t = r.body.trim()
        val recs = if (t.startsWith("[")) JSONArray(t) else JSONObject(t).optJSONArray("records")
        val totals = if (t.startsWith("{")) JSONObject(t).optJSONObject("metadata")?.optJSONObject("totals") else null
        totals?.optDouble("totalAmount")?.takeIf { !it.isNaN() }?.let { return it }
        if (recs == null || recs.length() == 0) return null
        var s = 0.0
        for (i in 0 until recs.length()) {
            val o = recs.getJSONObject(i)
            if (o.optString("podId", podId) == podId) s += o.optDouble("totalAmount", o.optDouble("amount", 0.0))
        }
        return s
    }

    fun gpuCatalog(dataCenter: String = Volume.DATA_CENTER): List<GpuOffer> {
        val t = get("/catalog/gpus?include=AVAILABILITY&product=POD").body.trim()
        val a = if (t.startsWith("[")) JSONArray(t) else JSONObject(t).optJSONArray("gpus") ?: JSONArray()
        return List(a.length()) { i ->
            val o = a.getJSONObject(i)
            val price = o.optJSONObject("price")
            val dcs = o.optJSONArray("dataCenters")
            var dc: String? = null
            if (dcs != null) for (j in 0 until dcs.length()) {
                val d = dcs.getJSONObject(j)
                if (d.optString("id") == dataCenter) dc = d.optString("availability", "NONE").uppercase()
            }
            GpuOffer(
                o.optString("id"), o.optString("name"), o.optInt("memory"),
                price?.optDouble("secure")?.takeIf { !it.isNaN() && it > 0 },
                o.optJSONObject("maxCount")?.optInt("secure", 0) ?: 0,
                o.optString("availability", "NONE").uppercase(), dc,
            )
        }
    }

    /**
     * POST /pods for one GPU type. 400 -> [RunpodError.NoStock] (try the next type), 402 -> [RunpodError.Balance],
     * 429 -> wait Retry-After and try again, 5xx/network -> list pods by name first (the create may have worked), then
     * retry. Returns the pod.
     */
    fun createPod(body: JSONObject): Pod {
        val name = body.getString("name")
        require(name.startsWith(JOB_PREFIX))
        val gpuId = body.optJSONObject("gpu")?.optString("id")?.ifEmpty { null } ?: body.optString("computeType", "CPU")
        var lastErr: RunpodError? = null
        for (attempt in 0 until 5) {
            val r = try {
                exchange("POST", "/pods", body)
            } catch (e: RunpodError.Unreachable) {
                lastErr = e
                null
            }
            if (r != null) {
                when {
                    r.status == 200 || r.status == 201 || r.status == 202 -> return Pod.parse(JSONObject(r.body))
                    r.status == 400 -> throw RunpodError.NoStock(gpuId, detail(r))
                    r.status == 402 -> throw RunpodError.Balance(detail(r))
                    r.status == 401 || r.status == 403 -> throw RunpodError.Unauthorized(detail(r))
                    r.status == 429 -> { sleeper(retryAfterMs(r.retryAfter, attempt)); lastErr = RunpodError.Http(429, detail(r)); continue }
                    r.status in 500..599 -> lastErr = RunpodError.Http(r.status, detail(r))
                    else -> throw RunpodError.Http(r.status, detail(r))   // 409, 422: never retry
                }
            }
            // 5xx or no answer: the create may have succeeded
            sleeper(2000L shl minOf(attempt, 3))
            runCatching { findByName(name) }.getOrNull()?.let { return it }
        }
        throw lastErr ?: RunpodError.Unreachable("create failed")
    }

    companion object {
        const val BASE = "https://api.runpod.io/v2"
        const val JOB_PREFIX = "hmjob-"
        private fun enc(s: String) = URLEncoder.encode(s, "UTF-8").replace("+", "%20")
    }
}
