package dev.hm.intake.cloud

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** One cloud job as the phone tracks it. Times: *Ms = phone ms, *S = unix seconds. */
data class CloudJob(
    val jobId: String,
    val createdMs: Long,
    val title: String,
    val take: String,
    /** uploading | submitting | starting | preparing | running | publishing | done | failed | cancelled */
    val state: String,
    val message: String? = null,
    val batchId: String? = null,
    val clipId: String? = null,
    val input: JobInput,
    /** The spec as last written (gpu and limits are set per create attempt). */
    val specJson: String,
    val deployJson: String,
    /** Ordered candidates [{id,label,count,price_hr,max_minutes,est_min,est_usd}]. */
    val candidatesJson: String = "[]",
    val maxUsd: Double,
    val estMinutes: Double = 0.0,
    val estUsd: Double = 0.0,
    val upload: MultipartState? = null,
    val uploadedBytes: Long = 0,
    val needsUpload: Boolean = true,
    val podName: String = JobIds.podName(jobId),
    val podId: String? = null,
    val gpuId: String? = null,
    val gpuLabel: String? = null,
    val gpuCount: Int = 0,
    val priceHr: Double = 0.0,
    val maxMinutes: Int = 0,
    val podCreatedS: Long? = null,
    val hardCeil: Long? = null,
    val podDeleted: Boolean = false,
    val statusJson: String? = null,
    val lastPollMs: Long = 0,
    val costSoFar: Double = 0.0,
    val costActual: Double? = null,
    val costChecks: Int = 0,
    val resultJson: String? = null,
    /** "" | downloading | done | failed: ... */
    val shelf: String = "",
    val retryOf: String? = null,
    val finishedMs: Long? = null,
) {
    val final: Boolean get() = state in JobStatus.FINAL
    /** Still needs the phone: not final, or final with the pod not yet confirmed deleted / cost not yet recorded. */
    val active: Boolean get() = !final || (podId != null && !podDeleted)
    val status: JobStatus? get() = statusJson?.let { runCatching { JobStatus.parse(it) }.getOrNull() }
    val result: JobResult? get() = resultJson?.let { runCatching { JobResult.parse(it) }.getOrNull() }
    val deploy: Deploy get() = Deploy.parse(deployJson)
    /** Money this job may still spend today: max $ while not final, else what it cost. */
    val spendUsd: Double get() = costActual ?: costSoFar

    fun toJson(): JSONObject = JSONObject()
        .put("jobId", jobId).put("createdMs", createdMs).put("title", title).put("take", take).put("state", state)
        .putOpt("message", message).putOpt("batchId", batchId).putOpt("clipId", clipId).put("input", input.toJson())
        .put("specJson", specJson).put("deployJson", deployJson).put("candidatesJson", candidatesJson)
        .put("maxUsd", maxUsd).put("estMinutes", estMinutes).put("estUsd", estUsd)
        .putOpt("upload", upload?.let { u ->
            JSONObject().put("key", u.key).put("uploadId", u.uploadId).put("partSize", u.partSize).put("size", u.size)
                .put("etags", JSONObject().apply { u.etags.forEach { (n, e) -> put(n.toString(), e) } })
        })
        .put("uploadedBytes", uploadedBytes).put("needsUpload", needsUpload).put("podName", podName).putOpt("podId", podId)
        .putOpt("gpuId", gpuId).putOpt("gpuLabel", gpuLabel).put("gpuCount", gpuCount).put("priceHr", priceHr)
        .put("maxMinutes", maxMinutes).putOpt("podCreatedS", podCreatedS).putOpt("hardCeil", hardCeil)
        .put("podDeleted", podDeleted).putOpt("statusJson", statusJson).put("lastPollMs", lastPollMs)
        .put("costSoFar", costSoFar).putOpt("costActual", costActual).put("costChecks", costChecks)
        .putOpt("resultJson", resultJson).put("shelf", shelf).putOpt("retryOf", retryOf).putOpt("finishedMs", finishedMs)

    companion object {
        private fun JSONObject.s(k: String) = if (has(k) && !isNull(k)) optString(k) else null
        private fun JSONObject.l(k: String) = if (has(k) && !isNull(k)) optLong(k) else null
        private fun JSONObject.d(k: String) = if (has(k) && !isNull(k)) optDouble(k) else null

        fun fromJson(o: JSONObject): CloudJob {
            val i = o.getJSONObject("input")
            val up = o.optJSONObject("upload")?.let { u ->
                val e = u.optJSONObject("etags") ?: JSONObject()
                MultipartState(u.getString("key"), u.getString("uploadId"), u.getLong("partSize"), u.getLong("size"),
                    e.keys().asSequence().associate { it.toInt() to e.getString(it) })
            }
            return CloudJob(
                jobId = o.getString("jobId"), createdMs = o.optLong("createdMs"), title = o.optString("title"),
                take = o.optString("take"), state = o.optString("state", "failed"), message = o.s("message"),
                batchId = o.s("batchId"), clipId = o.s("clipId"),
                input = JobInput(i.getString("key"), i.getString("name"), i.optLong("bytes"), i.optString("sha256")),
                specJson = o.optString("specJson", "{}"), deployJson = o.optString("deployJson", "{}"),
                candidatesJson = o.optString("candidatesJson", "[]"), maxUsd = o.optDouble("maxUsd", 0.0),
                estMinutes = o.optDouble("estMinutes", 0.0), estUsd = o.optDouble("estUsd", 0.0), upload = up,
                uploadedBytes = o.optLong("uploadedBytes"), needsUpload = o.optBoolean("needsUpload", true),
                podName = o.optString("podName", JobIds.podName(o.getString("jobId"))), podId = o.s("podId"),
                gpuId = o.s("gpuId"), gpuLabel = o.s("gpuLabel"), gpuCount = o.optInt("gpuCount"), priceHr = o.optDouble("priceHr", 0.0),
                maxMinutes = o.optInt("maxMinutes"), podCreatedS = o.l("podCreatedS"), hardCeil = o.l("hardCeil"),
                podDeleted = o.optBoolean("podDeleted"), statusJson = o.s("statusJson"), lastPollMs = o.optLong("lastPollMs"),
                costSoFar = o.optDouble("costSoFar", 0.0), costActual = o.d("costActual"), costChecks = o.optInt("costChecks"),
                resultJson = o.s("resultJson"), shelf = o.optString("shelf", ""), retryOf = o.s("retryOf"), finishedMs = o.l("finishedMs"),
            )
        }
    }
}

/** Jobs in filesDir/cloud_jobs.json; atomic writes (tmp + rename), serialized updates. Pure JVM (testable). */
class JobRepo(private val file: File) {
    private val lock = Any()
    private val _jobs = MutableStateFlow(load())
    val jobs: StateFlow<Map<String, CloudJob>> = _jobs.asStateFlow()
    val value: Map<String, CloudJob> get() = _jobs.value

    private fun load(): Map<String, CloudJob> = try {
        if (!file.exists()) emptyMap() else {
            val a = JSONObject(file.readText()).optJSONArray("jobs") ?: JSONArray()
            List(a.length()) { CloudJob.fromJson(a.getJSONObject(it)) }.associateBy { it.jobId }
        }
    } catch (e: Exception) {
        file.renameTo(File(file.parentFile, "cloud_jobs.corrupt.${System.currentTimeMillis()}.json"))
        emptyMap()
    }

    operator fun get(id: String) = _jobs.value[id]

    fun put(j: CloudJob) = synchronized(lock) { write(_jobs.value + (j.jobId to j)) }

    fun update(id: String, fn: (CloudJob) -> CloudJob): CloudJob? = synchronized(lock) {
        val j = _jobs.value[id] ?: return null
        val n = fn(j)
        if (n != j) write(_jobs.value + (id to n))
        n
    }

    fun remove(id: String) = synchronized(lock) { write(_jobs.value - id) }

    private fun write(m: Map<String, CloudJob>) {
        file.parentFile?.mkdirs()
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(JSONObject().put("version", 1).put("jobs", JSONArray(m.values.map { it.toJson() })).toString())
        if (!tmp.renameTo(file)) { file.delete(); if (!tmp.renameTo(file)) throw java.io.IOException("could not replace ${file.name}") }
        _jobs.value = m
    }
}
