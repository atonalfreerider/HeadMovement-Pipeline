package dev.hm.intake.cloud

import dev.hm.intake.net.ByteSource
import org.json.JSONArray
import org.json.JSONObject
import java.time.Instant
import java.time.ZoneId

/**
 * The phone's side of a cloud job (PHONE_CLOUD_JOBS.md §4, §6, §9): plan, upload, spec, gates, create, poll,
 * watchdog, cancel, retry, orphan sweep, actual cost. Pure JVM: Android glue lives in work/ and ui/.
 */
class JobEngine(
    private val s3: S3Client,
    private val runpod: RunpodClient,
    val repo: JobRepo,
    private val limits: () -> CloudLimits,
    private val keysChecked: () -> Boolean,
    private val createdBy: String,
    private val nowMs: () -> Long = System::currentTimeMillis,
    private val zone: ZoneId = ZoneId.systemDefault(),
    private val partSize: Long = S3Client.PART_SIZE,
    private val submitLock: Any = Any(),
    private val colabFirst: () -> Boolean = { false },
    private val orchestratorSecrets: () -> List<String> = { listOf("colab_oauth", "hf_token", "rclone_drive") },
) {
    private fun nowS() = nowMs() / 1000

    class Blocked(msg: String) : CloudException(msg)

    // ------------------------------------------------------------------------------------------ reading the volume

    fun readDeploy(): Deploy = Deploy.parse(s3.getText(CURRENT_KEY) ?: throw Blocked("no hm/cloudjob/CURRENT.json: deploy from the PC first"))

    /** A plan with live stock and prices (GET /catalog/gpus). */
    fun plan(deploy: Deploy, durationS: Double, avatars: Boolean = true, splats: Boolean = true): Planner.Plan =
        Planner.plan(deploy, durationS, runpod.gpuCatalog(), limits(), avatars, splats)

    // ------------------------------------------------------------------------------------------ spend

    private fun dayOf(ms: Long) = Instant.ofEpochMilli(ms).atZone(zone).toLocalDate()

    /** Today's spend (jobs created today: actual cost, else cost so far) and the max $ still committed by live jobs. */
    fun spendToday(excluding: String? = null): Pair<Double, Double> {
        val today = dayOf(nowMs())
        var spent = 0.0
        var committed = 0.0
        for (j in repo.value.values) {
            if (j.jobId == excluding) continue
            if (j.podId == null && j.state in setOf("uploading", "failed", "cancelled") && j.podCreatedS == null) continue
            val live = !j.final && (j.podId != null || j.state == "submitting")
            if (live) committed += j.maxUsd
            else if (dayOf(j.createdMs) == today || (j.podCreatedS != null && dayOf(j.podCreatedS * 1000) == today)) spent += j.spendUsd
        }
        return spent to committed
    }

    fun gateProblems(maxUsd: Double, jobId: String?): List<String> {
        val (spent, committed) = spendToday(jobId)
        val bal = runCatching { runpod.balance() }.getOrNull()?.takeIf { !it.isNaN() }
        return Gates.problems(Gates.Input(maxUsd, bal, spent, committed, limits().dailyCapUsd, keysChecked()))
    }

    // ------------------------------------------------------------------------------------------ create a job

    /** Registers a new job (state uploading) from a confirmed plan; nothing is spent yet. */
    fun newJob(deploy: Deploy, plan: Planner.Plan, req: JobRequest, batchId: String?, clipId: String?): CloudJob {
        val best = plan.best ?: throw Blocked("no GPU available: " + plan.skipped.joinToString("; "))
        val problems = SpecRules.validate(req)
        if (problems.isNotEmpty()) throw Blocked(problems.joinToString("; ") { "${it.first}: ${it.second}" })
        val now = nowMs()
        var id: String
        do { id = JobIds.newId(now) } while (repo[id] != null)
        val input = req.input.copy(key = Volume.jobPrefix(id) + "in/" + req.input.name)
        val r = req.copy(input = input)
        val spec = SpecJson.build(id, now / 1000, createdBy, deploy, r, best.gpu.id, best.count, best.maxMinutes, best.maxUsd, best.priceHr, 0)
        val job = CloudJob(
            jobId = id, createdMs = now, title = r.title, take = r.take, state = "uploading", batchId = batchId, clipId = clipId,
            input = input, specJson = spec.toString(), deployJson = deploy.raw.toString(),
            candidatesJson = candidatesJson(plan.candidates).toString(), maxUsd = best.maxUsd,
            estMinutes = best.estMinutes, estUsd = best.estUsd, maxMinutes = best.maxMinutes,
        )
        repo.put(job)
        return job
    }

    fun candidatesJson(cs: List<Planner.Candidate>) = JSONArray(cs.map {
        JSONObject().put("id", it.gpu.id).put("label", it.gpu.label).put("count", it.count).put("price_hr", it.priceHr)
            .put("max_minutes", it.maxMinutes).put("est_min", it.estMinutes).put("est_usd", it.estUsd)
    })

    /**
     * Upload (resumable), then the gates, then spec.json + POST /pods per candidate until one has stock, then pod.json.
     * Safe to call again after a crash: an upload resumes, and a pod already created under the job's name is adopted.
     */
    fun submit(jobId: String, source: ByteSource?, isCancelled: () -> Boolean = { false }, onUpload: (Long, Long) -> Unit = { _, _ -> }) {
        var job = repo[jobId] ?: throw Blocked("unknown job $jobId")
        if (job.final || job.podId != null) return
        // 1) input
        if (job.needsUpload) {
            val src = source ?: throw Blocked("the video is no longer on the phone")
            if (src.size != job.input.bytes) throw Blocked("the video changed size since it was hashed")
            var last = 0L
            s3.uploadResumable(job.input.key, src, job.upload, { st -> repo.update(jobId) { it.copy(upload = st) } }, partSize, isCancelled) { d, t ->
                onUpload(d, t)
                val n = nowMs()
                if (n - last > 2000 || d == t) { last = n; repo.update(jobId) { it.copy(uploadedBytes = d) } }
            }
            job = repo.update(jobId) { it.copy(needsUpload = false, upload = null, uploadedBytes = it.input.bytes, state = "submitting") }!!
        } else {
            val h = s3.headObject(job.input.key) ?: throw Blocked("input ${job.input.name} is not on the volume")
            if (h.size != job.input.bytes) throw Blocked("input on the volume has the wrong size")
            job = repo.update(jobId) { it.copy(state = "submitting") }!!
        }
        if (isCancelled()) throw S3Client.Cancelled()
        if (repo[jobId]?.final == true) return   // cancelled meanwhile
        // 2-4) serialize gate check + pod create + adopt so concurrent workers cannot bypass daily/balance caps
        synchronized(submitLock) {
            if (repo[jobId]?.final == true || repo[jobId]?.podId != null) return
            // 2) a pod from an earlier attempt whose answer was lost
            runpod.findByName(job.podName)?.let { pod -> adopt(jobId, pod, job.gpuId ?: pod.gpuId ?: "", pod.gpuCount, job.hardCeil ?: 0); return }
            // 3) gates
            val problems = gateProblems(job.maxUsd, jobId)
            if (problems.isNotEmpty()) { finish(jobId, "failed", "not started: " + problems.joinToString("; ")); return }
            // 4) create: Colab-first CPU orchestrator pod when enabled (falls back to direct GPU pod on NoStock)
            val deploy = job.deploy
            val cands = JSONArray(job.candidatesJson)
            val tried = ArrayList<String>()
            if (colabFirst()) {
                val start = nowS()
                val firstGpu = if (cands.length() > 0) cands.getJSONObject(0) else null
                val gpuId = firstGpu?.optString("id")?.takeIf { it in GpuAllowlist.IDS } ?: deploy.gpus.first().id
                val count = (firstGpu?.optInt("count", 1) ?: 1).coerceIn(1, minOf(GpuAllowlist.MAX_GPUS, deploy.limits.maxGpus))
                val maxMin = job.maxMinutes.coerceIn(1, (deploy.limits.maxHours * 60).toInt())
                val orchPrice = 0.07
                val ceil = Planner.hardCeil(start, maxMin, job.maxUsd, orchPrice)
                val spec = JSONObject(job.specJson)
                spec.put("created", start)
                spec.put("gpu", JSONObject().put("id", gpuId).put("count", count))
                spec.put("limits", JSONObject().put("max_minutes", maxMin).put("max_usd", SpecJson.round2(job.maxUsd))
                    .put("price_hr", SpecJson.round3(orchPrice)).put("hard_ceil", ceil))
                s3.putJson(Volume.jobPrefix(jobId) + "spec.json", spec.toString())
                repo.update(jobId) { it.copy(specJson = spec.toString(), gpuId = gpuId, gpuLabel = "Colab-first (CPU orch)",
                    gpuCount = count, priceHr = orchPrice, maxMinutes = maxMin, hardCeil = ceil) }
                try {
                    val pod = runpod.createPod(PodBody.buildOrchestrator(deploy, jobId, ceil, orchestratorSecrets()))
                    adopt(jobId, pod, gpuId, count, ceil, start)
                    return
                } catch (e: RunpodError.NoStock) {
                    tried += "CPU orchestrator"
                } catch (e: RunpodError.Balance) {
                    finish(jobId, "failed", "not started: Runpod balance too low (402)"); return
                }
            }
            for (i in 0 until cands.length()) {
                val c = cands.getJSONObject(i)
                val gpuId = c.getString("id")
                if (gpuId !in GpuAllowlist.IDS || deploy.gpus.none { it.id == gpuId }) continue
                val count = c.getInt("count").coerceIn(1, minOf(GpuAllowlist.MAX_GPUS, deploy.limits.maxGpus))
                val priceHr = c.getDouble("price_hr")
                val maxMin = c.getInt("max_minutes")
                if (c.optDouble("est_usd", 0.0) > job.maxUsd) continue
                val start = nowS()
                val ceil = Planner.hardCeil(start, maxMin, job.maxUsd, priceHr)
                val spec = JSONObject(job.specJson)
                spec.put("created", start)
                spec.put("gpu", JSONObject().put("id", gpuId).put("count", count))
                spec.put("limits", JSONObject().put("max_minutes", maxMin).put("max_usd", SpecJson.round2(job.maxUsd))
                    .put("price_hr", SpecJson.round3(priceHr)).put("hard_ceil", ceil))
                s3.putJson(Volume.jobPrefix(jobId) + "spec.json", spec.toString())
                repo.update(jobId) { it.copy(specJson = spec.toString(), gpuId = gpuId, gpuLabel = c.optString("label"), gpuCount = count,
                    priceHr = priceHr, maxMinutes = maxMin, hardCeil = ceil) }
                try {
                    val pod = runpod.createPod(PodBody.build(deploy, jobId, gpuId, count, ceil))
                    adopt(jobId, pod, gpuId, count, ceil, start)
                    return
                } catch (e: RunpodError.NoStock) {
                    tried += c.optString("label", gpuId)
                } catch (e: RunpodError.Balance) {
                    finish(jobId, "failed", "not started: Runpod balance too low (402)"); return
                }
            }
            finish(jobId, "failed", "no stock in ${Volume.DATA_CENTER} for " + tried.joinToString(", ").ifEmpty { "any allowlisted GPU" } + ". Retry later.")
        }
    }

    private fun adopt(jobId: String, pod: Pod, gpuId: String, count: Int, hardCeil: Long, startS: Long = nowS()) {
        val j = repo[jobId]!!
        val price = if (pod.costPerHr > 0) pod.costPerHr else j.priceHr
        val created = j.podCreatedS ?: startS
        val ceil = if (hardCeil > 0) hardCeil else Planner.hardCeil(created, j.maxMinutes, j.maxUsd, price)
        repo.update(jobId) { it.copy(podId = pod.id, gpuId = gpuId, gpuCount = count, priceHr = price, podCreatedS = created, hardCeil = ceil, state = "starting", message = null) }
        runCatching { s3.putJson(Volume.jobPrefix(jobId) + "pod.json", PodBody.podJson(pod.copy(costPerHr = price), gpuId, count, created, ceil).toString()) }
    }

    private fun finish(jobId: String, state: String, msg: String?) {
        repo.update(jobId) { it.copy(state = state, message = msg?.let(Redact::scrub), finishedMs = it.finishedMs ?: nowMs()) }
    }

    // ------------------------------------------------------------------------------------------ live

    data class PollOutcome(val job: CloudJob, val trigger: Watchdog.Trigger?, val deleted: Boolean, val becameDone: Boolean)

    /** One watchdog round for a job with a pod: status.json + GET pod, then delete the pod if any trigger fires. */
    fun poll(jobId: String): PollOutcome? {
        val j0 = repo[jobId] ?: return null
        val podId = j0.podId ?: return null
        val now = nowS()
        var statusOk = true
        var stText: String? = null
        val st: JobStatus? = try {
            stText = s3.getText(Volume.jobPrefix(jobId) + "status.json")
            stText?.let { runCatching { JobStatus.parse(it) }.getOrNull() }
        } catch (e: Exception) {
            statusOk = false; null
        }
        var podKnown = true
        val pod: Pod? = try { runpod.getPod(podId) } catch (e: Exception) { podKnown = false; null }
        val podMissing = podKnown && (pod == null || pod.gone)
        val created = j0.podCreatedS ?: now
        val price = (pod?.costPerHr?.takeIf { it > 0 }) ?: j0.priceHr
        val effStatus = st ?: if (statusOk) null else j0.status
        var trigger = if (j0.podDeleted) null else Watchdog.check(Watchdog.Input(now, created, j0.hardCeil ?: Long.MAX_VALUE, j0.maxUsd, price,
            effStatus, podMissing))
        // without a fresh status (S3 unreachable) only the clock and budget triggers may fire
        if (!statusOk && trigger == Watchdog.Trigger.STALE) trigger = null
        var deleted = j0.podDeleted
        if (trigger != null && !deleted) {
            deleted = if (podMissing) true else runCatching { runpod.deletePod(podId, j0.podName) }.getOrDefault(false)
        }
        val wasDone = j0.state == "done"
        var resultText: String? = j0.resultJson
        if (st?.state == "done" && resultText == null) {
            resultText = runCatching { s3.getText(Volume.jobPrefix(jobId) + "result.json") }.getOrNull() ?: st.result?.toString()
        }
        val soFar = st?.costUsd ?: Watchdog.costSoFar(if (deleted && j0.finishedMs != null) j0.finishedMs / 1000 else now, created, price)
        val j = repo.update(jobId) { j ->
            var n = j.copy(lastPollMs = nowMs(), priceHr = price, podDeleted = deleted, resultJson = resultText,
                statusJson = if (st != null) stText else j.statusJson, costSoFar = if (j.final) j.costSoFar else soFar)
            if (!j.final) {
                n = when {
                    st != null && st.final -> n.copy(state = st.state, message = listOfNotNull(st.reason, st.message).joinToString(": ").ifEmpty { null }, finishedMs = nowMs())
                    trigger != null && trigger != Watchdog.Trigger.FINAL -> n.copy(state = "failed", finishedMs = nowMs(),
                        message = when (trigger) {
                            Watchdog.Trigger.HARD_CEIL -> "timeout: past the hard ceiling, pod deleted by the phone"
                            Watchdog.Trigger.BUDGET -> "budget: cost reached max $%.2f, pod deleted by the phone".format(j.maxUsd)
                            Watchdog.Trigger.STALE -> "heartbeat stale (no status for over 5 min), pod deleted by the phone"
                            Watchdog.Trigger.POD_GONE -> "the pod is gone before a final status"
                            else -> null
                        })
                    st != null && st.state in setOf("preparing", "running", "publishing") -> n.copy(state = st.state)
                    else -> n
                }
            }
            n
        }!!
        // actual cost once the pod is gone (billing may lag: a few tries)
        if (j.final && j.podDeleted && j.costActual == null && j.costChecks < 12) {
            val c = runCatching { runpod.podCost(podId) }.getOrNull()
            repo.update(jobId) { it.copy(costActual = c?.takeIf { v -> v > 0 }, costChecks = it.costChecks + 1) }
        }
        return PollOutcome(repo[jobId]!!, trigger, deleted && !j0.podDeleted, !wasDone && j.state == "done")
    }

    /** Cancel: write `cancel`, then delete the pod at once. */
    fun cancel(jobId: String) {
        val j = repo[jobId] ?: return
        if (j.final && j.podDeleted) return
        runCatching { s3.putObject(Volume.jobPrefix(jobId) + "cancel", "cancel ${nowS()}".toByteArray()) }
        var deleted = j.podDeleted
        val pid = j.podId ?: runCatching { runpod.findByName(j.podName)?.id }.getOrNull()
        if (pid != null && !deleted) deleted = runCatching { runpod.deletePod(pid, j.podName) }.getOrDefault(false)
        repo.update(jobId) {
            it.copy(podId = pid ?: it.podId, podDeleted = deleted || pid == null,
                state = if (it.final) it.state else "cancelled", message = if (it.final) it.message else "cancelled on the phone",
                finishedMs = it.finishedMs ?: nowMs())
        }
    }

    /** Retry: a new job id with a copy of the spec; the inputs keep their old keys (no upload). */
    fun retry(jobId: String): CloudJob {
        val old = repo[jobId] ?: throw Blocked("unknown job")
        if (!old.final) throw Blocked("job still running")
        val now = nowMs()
        var id: String
        do { id = JobIds.newId(now) } while (repo[id] != null)
        val deploy = runCatching { readDeploy() }.getOrNull() ?: old.deploy
        val spec = SpecJson.forRetry(JSONObject(old.specJson), id, now / 1000)
        spec.put("deploy_id", deploy.deployId).put("code_key", deploy.codeKey)
        val curLimits = limits()
        val maxUsdCap = minOf(deploy.limits.maxUsdPerJob, curLimits.maxUsdPerJob ?: CloudLimits.CEIL_USD_PER_JOB, CloudLimits.CEIL_USD_PER_JOB)
        val maxMinCap = (minOf(deploy.limits.maxHours, curLimits.maxHoursPerJob ?: CloudLimits.CEIL_HOURS, CloudLimits.CEIL_HOURS) * 60.0).toInt()
        val effMaxUsd = minOf(old.maxUsd, maxUsdCap)
        val effMaxMin = minOf(old.maxMinutes, maxMinCap)
        val job = old.copy(
            jobId = id, createdMs = now, state = "submitting", message = null, specJson = spec.toString(),
            deployJson = deploy.raw.toString(), upload = null, needsUpload = false,
            uploadedBytes = old.input.bytes, podName = JobIds.podName(id), podId = null, podCreatedS = null, hardCeil = null,
            podDeleted = false, statusJson = null, lastPollMs = 0, costSoFar = 0.0, costActual = null, costChecks = 0,
            resultJson = null, shelf = "", retryOf = old.jobId, finishedMs = null,
            maxUsd = effMaxUsd, maxMinutes = effMaxMin,
        )
        repo.put(job)
        return job
    }

    /**
     * Orphan sweep (§6.5): deletes every `hmjob-*` pod whose job is final or unknown to this phone, and duplicates of a
     * live job (a second pod after a lost create answer). Other pods are returned for display, never touched.
     */
    fun sweep(): SweepResult {
        val pods = runpod.listPods()
        val deleted = ArrayList<Pod>()
        for (p in pods) {
            if (!p.isJobPod || p.gone) continue
            val jid = p.jobId
            val j = jid?.let { repo[it] }
            val orphan = j == null || j.final || (j.podId != null && j.podId != p.id)
            if (orphan && runCatching { runpod.deletePod(p.id, p.name) }.getOrDefault(false)) {
                deleted += p
                if (j != null && j.podId == p.id) repo.update(j.jobId) { it.copy(podDeleted = true) }
            }
        }
        return SweepResult(pods, deleted)
    }

    data class SweepResult(val pods: List<Pod>, val deleted: List<Pod>)

    companion object {
        const val CURRENT_KEY = "hm/cloudjob/CURRENT.json"
    }
}
