package dev.hm.intake.cloud

import org.json.JSONArray
import org.json.JSONObject

/** The five GPU types the phone ever asks for (§5, §9.2); CURRENT.json is intersected with this list. */
object GpuAllowlist {
    data class Builtin(val id: String, val label: String)

    val BUILTIN = listOf(
        Builtin("NVIDIA GeForce RTX 4090", "RTX 4090"),
        Builtin("NVIDIA L40S", "L40S"),
        Builtin("NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada"),
        Builtin("NVIDIA RTX A6000", "RTX A6000"),
        Builtin("NVIDIA H100 80GB HBM3", "H100"),
    )
    val IDS = BUILTIN.map { it.id }.toSet()
    const val MAX_GPUS = 4
}

class DeployError(msg: String) : CloudException("CURRENT.json: $msg")

/** hm/cloudjob/CURRENT.json, schema dancecap.cloudjob.deploy/1 (§9.2). */
data class Deploy(
    val deployId: String, val created: Long, val codeKey: String, val image: String, val entry: List<String>,
    val mount: String, val dataCenter: String, val volumeId: String, val diskGb: Int, val minCuda: String?,
    val gpus: List<Gpu>, val estimate: Estimate, val limits: Limits, val raw: JSONObject,
) {
    data class Gpu(val id: String, val label: String, val speed: Double, val maxCount: Int, val vramGb: Int)
    data class Estimate(val fixedMin: Double, val gpuMinPerVideoS: Double, val chunkS: Double, val splatMin: Double, val avatarsMin: Double)
    data class Limits(val maxGpus: Int, val maxHours: Double, val maxUsdPerJob: Double)

    companion object {
        const val SCHEMA = "dancecap.cloudjob.deploy/1"
        val ENTRY = listOf("bash", "/hmvol/hm/bin/cloudjob_entry.sh")

        /** Parses and checks the fixed parts of the contract; anything off is refused (no free-form pods). */
        fun parse(text: String): Deploy {
            val o = try { JSONObject(text) } catch (e: Exception) { throw DeployError("not JSON") }
            if (o.optString("schema") != SCHEMA) throw DeployError("schema '${o.optString("schema")}' is not $SCHEMA")
            val entry = o.optJSONArray("entry")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
            if (entry != ENTRY) throw DeployError("entry must be ${ENTRY.joinToString(" ")}")
            if (o.optString("mount") != Volume.MOUNT) throw DeployError("mount must be ${Volume.MOUNT}")
            if (o.optString("data_center") != Volume.DATA_CENTER) throw DeployError("data_center must be ${Volume.DATA_CENTER}")
            if (o.optString("volume_id") != Volume.VOLUME_ID) throw DeployError("volume_id must be ${Volume.VOLUME_ID}")
            val image = o.optString("image")
            if (image.isBlank() || image.any { it.isWhitespace() }) throw DeployError("bad image")
            val gl = o.optJSONArray("gpu_allowlist") ?: JSONArray()
            val gpus = List(gl.length()) { gl.getJSONObject(it) }.mapNotNull { g ->
                val id = g.optString("id")
                if (id !in GpuAllowlist.IDS) null   // unknown ids are refused
                else Gpu(id, g.optString("label", id), g.optDouble("speed", 1.0).takeIf { it > 0 && !it.isNaN() } ?: 1.0,
                    g.optInt("max_count", 1).coerceIn(1, GpuAllowlist.MAX_GPUS), g.optInt("vram_gb", 0))
            }
            if (gpus.isEmpty()) throw DeployError("no known GPU in gpu_allowlist")
            val e = o.optJSONObject("estimate") ?: JSONObject()
            val l = o.optJSONObject("limits") ?: JSONObject()
            fun fin(obj: JSONObject, k: String, def: Double): Double = obj.optDouble(k, def).takeIf { it.isFinite() } ?: def
            return Deploy(
                deployId = o.optString("deploy_id").ifEmpty { throw DeployError("no deploy_id") },
                created = o.optLong("created"),
                codeKey = o.optString("code_key").ifEmpty { throw DeployError("no code_key") },
                image = image, entry = entry, mount = Volume.MOUNT, dataCenter = Volume.DATA_CENTER, volumeId = Volume.VOLUME_ID,
                diskGb = o.optInt("disk_gb", 80).coerceIn(20, 200), minCuda = o.optString("min_cuda").ifEmpty { null },
                gpus = gpus,
                estimate = Estimate(fin(e, "fixed_min", 30.0).coerceAtLeast(0.0), fin(e, "gpu_min_per_video_s", 1.3).coerceAtLeast(0.0),
                    fin(e, "chunk_s", 26.0).takeIf { it > 0 } ?: 26.0, fin(e, "splat_min", 45.0).coerceAtLeast(0.0),
                    fin(e, "avatars_min", 12.0).coerceAtLeast(0.0)),
                limits = Limits(l.optInt("max_gpus", 4).coerceIn(1, GpuAllowlist.MAX_GPUS),
                    fin(l, "max_hours", 6.0).coerceIn(0.1, 6.0), fin(l, "max_usd_per_job", 15.0).coerceIn(0.1, 15.0)),
                raw = o,
            )
        }
    }
}

/** spec.json inputs (§9.3). */
data class JobInput(val key: String, val name: String, val bytes: Long, val sha256: String) {
    fun toJson(): JSONObject = JSONObject().put("key", key).put("name", name).put("bytes", bytes).put("sha256", sha256)
}

data class Dancer(val name: String, val statureM: Double)

/** Everything the owner chose for a job, before the GPU is picked. */
data class JobRequest(
    val take: String, val title: String, val subtitle: String?, val input: JobInput,
    val lead: Dancer, val follow: Dancer, val level: String, val category: String,
    val avatars: Boolean = true, val splats: Boolean = true, val headset: String = "quest3", val tier: String = "quest_10k",
)

object SpecRules {
    val TAKE_RE = Regex("^[a-z0-9][a-z0-9_-]{2,40}$")
    val LEVELS = listOf("professional", "intermediate", "novice")
    val CATEGORIES = listOf("demo", "lesson", "jack_and_jill")
    val INPUT_NAME_RE = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")

    /** Field -> problem, for the §9.3 fields (matches dancecap/cloudjob/schema.py). */
    fun validate(r: JobRequest): List<Pair<String, String>> = buildList {
        if (!TAKE_RE.matches(r.take)) add("take" to "3-41 chars: a-z 0-9 _ -, starting with a letter or digit")
        if (r.title.isBlank() || r.title.trim().length > 120) add("title" to "1-120 characters")
        if (r.subtitle != null && r.subtitle.length > 200) add("subtitle" to "at most 200 characters")
        if (r.lead.name.isBlank() || r.lead.name.trim().length > 60) add("dancers.lead.name" to "1-60 characters")
        if (r.follow.name.isBlank() || r.follow.name.trim().length > 60) add("dancers.follow.name" to "1-60 characters")
        if (r.lead.statureM !in 1.2..2.2) add("dancers.lead.stature_m" to "1.2-2.2 m")
        if (r.follow.statureM !in 1.2..2.2) add("dancers.follow.stature_m" to "1.2-2.2 m")
        if (r.level !in LEVELS) add("dance.level" to LEVELS.joinToString("|"))
        if (r.category !in CATEGORIES) add("dance.category" to CATEGORIES.joinToString("|"))
        if (!INPUT_NAME_RE.matches(r.input.name) || ".." in r.input.name) add("inputs.name" to "bad file name")
    }

    /** A volume-safe input file name (starts with alphanumeric, no '..'). */
    fun safeName(display: String): String {
        var s = display.replace(Regex("[^A-Za-z0-9._-]"), "_")
        while (".." in s) s = s.replace("..", "_")
        s = s.trimStart('.', '_', '-').trimEnd('.', '_').take(120)
        return s.ifEmpty { "input.mov" }
    }

    /** A spec-valid take id from a form take (the PC form allows up to 48 chars, the cloud 41). */
    fun takeFor(formTake: String): String {
        var t = formTake.lowercase().replace(Regex("[^a-z0-9_-]"), "_").take(41)
        if (t.isEmpty() || !t[0].isLetterOrDigit()) t = "c$t".take(41)
        while (t.length < 3) t += "_"
        return t
    }
}

object JobIds {
    /** `j` + UTC `YYYYMMDD-HHMMSS` + `-` + 4 hex. */
    fun newId(nowMs: Long, rnd: java.util.Random = java.security.SecureRandom()): String {
        val f = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", java.util.Locale.US).apply { timeZone = java.util.TimeZone.getTimeZone("UTC") }
        return "j" + f.format(java.util.Date(nowMs)) + "-" + "%04x".format(rnd.nextInt(0x10000))
    }
    fun podName(jobId: String) = RunpodClient.JOB_PREFIX + jobId
}

/** spec.json (schema dancecap.cloudjob/1, §9.3). */
object SpecJson {
    const val SCHEMA = "dancecap.cloudjob/1"

    fun build(
        jobId: String, createdS: Long, createdBy: String, deploy: Deploy, req: JobRequest,
        gpuId: String, gpuCount: Int, maxMinutes: Int, maxUsd: Double, priceHr: Double, hardCeil: Long,
    ): JSONObject {
        val o = JSONObject()
            .put("schema", SCHEMA).put("job_id", jobId).put("created", createdS).put("created_by", createdBy)
            .put("deploy_id", deploy.deployId).put("code_key", deploy.codeKey).put("route", "mono")
            .put("take", req.take).put("title", req.title)
        req.subtitle?.takeIf { it.isNotBlank() }?.let { o.put("subtitle", it) }
        o.put("inputs", JSONArray().put(req.input.toJson()))
            .put("dancers", JSONObject()
                .put("lead", JSONObject().put("name", req.lead.name).put("stature_m", req.lead.statureM))
                .put("follow", JSONObject().put("name", req.follow.name).put("stature_m", req.follow.statureM)))
            .put("dance", JSONObject().put("level", req.level).put("category", req.category))
            .put("options", JSONObject().put("avatars", req.avatars).put("splats", req.splats))
            .put("publish", JSONObject().put("headset", req.headset).put("tier", req.tier))
            .put("gpu", JSONObject().put("id", gpuId).put("count", gpuCount))
            .put("limits", JSONObject().put("max_minutes", maxMinutes).put("max_usd", round2(maxUsd))
                .put("price_hr", round3(priceHr)).put("hard_ceil", hardCeil))
        return o
    }

    /** A retry: the same spec under a new job id, inputs keep their old keys (readable under hm/jobs/). */
    fun forRetry(old: JSONObject, jobId: String, createdS: Long): JSONObject =
        JSONObject(old.toString()).put("job_id", jobId).put("created", createdS)

    fun round2(d: Double) = Math.round(d * 100) / 100.0
    fun round3(d: Double) = Math.round(d * 1000) / 1000.0
}

/** The §9.4 create body, and nothing else. */
object PodBody {
    fun build(deploy: Deploy, jobId: String, gpuId: String, count: Int, hardCeil: Long): JSONObject {
        require(gpuId in GpuAllowlist.IDS) { "GPU $gpuId is not allowlisted" }
        require(count in 1..minOf(GpuAllowlist.MAX_GPUS, deploy.limits.maxGpus)) { "GPU count $count over the limit" }
        require(Volume.JOB_ID_RE.matches(jobId))
        return JSONObject()
            .put("name", JobIds.podName(jobId))
            .put("image", deploy.image)
            .put("cloud", "SECURE")
            .put("dataCenterIds", JSONArray().put(Volume.DATA_CENTER))
            .put("gpu", JSONObject().put("id", gpuId).put("count", count))
            .put("disk", deploy.diskGb)
            .put("startSsh", false)
            .put("ports", JSONArray())
            .put("mounts", JSONObject().put("network", JSONArray().put(JSONObject().put("volumeId", Volume.VOLUME_ID).put("path", Volume.MOUNT))))
            .put("cmd", JSONArray(Deploy.ENTRY))
            .put("env", JSONObject()
                .put("HM_ROOT", "/hmvol/hm").put("HM_WS", "/workspace/HeadMovement").put("HM_JOB", jobId)
                .put("HM_HARD_CEIL", hardCeil.toString()).put("DANCECAP_INPOD", "1"))
    }

    /** Colab-first CPU orchestrator pod (CREDENTIALS_AND_COLAB_FIRST.md): uses Runpod secret refs only, never plaintext secrets. */
    fun buildOrchestrator(
        deploy: Deploy, jobId: String, hardCeil: Long,
        secretVaultNames: Collection<String> = listOf("colab_oauth", "hf_token", "rclone_drive"),
    ): JSONObject {
        require(Volume.JOB_ID_RE.matches(jobId))
        val env = JSONObject()
            .put("HM_ROOT", "/hmvol/hm").put("HM_WS", "/workspace/HeadMovement").put("HM_JOB", jobId)
            .put("HM_HARD_CEIL", hardCeil.toString()).put("HM_EXEC", "router")
        for (vn in secretVaultNames) {
            env.put("HM_CRED_" + vn.uppercase(), dev.hm.intake.secrets.PodSecretRefs.envRef(dev.hm.intake.secrets.PodSecretRefs.podSecretName(vn)))
        }
        return JSONObject()
            .put("name", JobIds.podName(jobId))
            .put("image", deploy.image)
            .put("computeType", "CPU")
            .put("cloud", "SECURE")
            .put("cpuFlavorIds", JSONArray().put("cpu3c").put("cpu5c"))
            .put("vcpuCount", 4)
            .put("dataCenterIds", JSONArray().put(Volume.DATA_CENTER))
            .put("disk", deploy.diskGb)
            .put("startSsh", false)
            .put("ports", JSONArray())
            .put("mounts", JSONObject().put("network", JSONArray().put(JSONObject().put("volumeId", Volume.VOLUME_ID).put("path", Volume.MOUNT))))
            .put("cmd", JSONArray(listOf("bash", "/hmvol/hm/bin/orch_entry.sh")))
            .put("env", env)
    }

    fun podJson(pod: Pod, gpuId: String, count: Int, createdS: Long, hardCeil: Long): JSONObject = JSONObject()
        .put("pod_id", pod.id).put("gpu_id", gpuId).put("gpu_count", count).put("price_hr", pod.costPerHr)
        .put("created", createdS).put("hard_ceil", hardCeil)
}

/** status.json (schema dancecap.cloudjob.status/1, §9.5). */
data class JobStatus(
    val state: String, val reason: String?, val message: String?, val step: String?, val steps: List<Step>,
    val progress: Double?, val etaS: Long?, val podId: String?, val gpu: String?, val gpuCount: Int?, val priceHr: Double?,
    val started: Long?, val heartbeat: Long?, val hardCeil: Long?, val costUsd: Double?, val logTail: List<String>,
    val result: JSONObject?,
) {
    data class Step(val name: String, val state: String, val started: Long?, val ended: Long?, val progress: Double?, val etaS: Long?)

    val final: Boolean get() = state in FINAL

    companion object {
        const val SCHEMA = "dancecap.cloudjob.status/1"
        val FINAL = setOf("done", "failed", "cancelled")
        val STEP_NAMES = listOf("intake", "beats", "camera", "people", "world", "sam3d_body", "fits", "post", "analyses",
            "avatars", "export", "splats", "publish")

        private fun JSONObject.l(k: String) = if (has(k) && !isNull(k)) optDouble(k).takeIf { !it.isNaN() }?.toLong() else null
        private fun JSONObject.d(k: String) = if (has(k) && !isNull(k)) optDouble(k).takeIf { !it.isNaN() } else null
        private fun JSONObject.s(k: String) = if (has(k) && !isNull(k)) optString(k) else null

        fun parse(text: String): JobStatus {
            val o = JSONObject(text)
            val sa = o.optJSONArray("steps") ?: JSONArray()
            val steps = List(sa.length()) { i ->
                val s = sa.getJSONObject(i)
                Step(s.optString("name"), s.optString("state"), s.l("started"), s.l("ended"), s.d("progress"), s.l("eta_s"))
            }
            val lt = o.optJSONArray("log_tail") ?: JSONArray()
            return JobStatus(
                o.optString("state"), o.s("reason"), o.s("message"), o.s("step"), steps, o.d("progress"), o.l("eta_s"),
                o.s("pod_id"), o.s("gpu"), if (o.has("gpu_count") && !o.isNull("gpu_count")) o.optInt("gpu_count") else null,
                o.d("price_hr"), o.l("started"), o.l("heartbeat"), o.l("hard_ceil"), o.d("cost_usd"),
                List(minOf(lt.length(), 60)) { Redact.scrub(lt.optString(it)) }, o.optJSONObject("result"),
            )
        }
    }
}

/** result.json (schema dancecap.cloudjob.result/1, §9.6). */
data class JobResult(
    val classId: String, val version: String, val tier: String, val manifestKey: String, val manifestSha256: String,
    val bytes: Long, val title: String, val subtitle: String, val capture: String, val warnings: List<String>,
) {
    companion object {
        fun parse(text: String): JobResult {
            val o = JSONObject(text)
            val w = o.optJSONArray("warnings") ?: JSONArray()
            return JobResult(o.getString("class_id"), o.getString("version"), o.optString("tier", "quest_10k"),
                o.getString("manifest_key"), o.optString("manifest_sha256"), o.optLong("bytes"), o.optString("title"),
                o.optString("subtitle"), o.optString("capture"), List(w.length()) { w.optString(it) })
        }
    }
}
