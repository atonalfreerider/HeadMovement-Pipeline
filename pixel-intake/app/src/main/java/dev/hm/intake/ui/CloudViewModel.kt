package dev.hm.intake.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.hm.intake.cloud.CloudHub
import dev.hm.intake.cloud.CloudLimits
import dev.hm.intake.cloud.Dancer
import dev.hm.intake.cloud.Deploy
import dev.hm.intake.cloud.JobInput
import dev.hm.intake.cloud.JobRequest
import dev.hm.intake.cloud.Planner
import dev.hm.intake.cloud.Redact
import dev.hm.intake.cloud.SpecRules
import dev.hm.intake.cloud.Volume
import dev.hm.intake.data.Store
import dev.hm.intake.headset.HeadsetHub
import dev.hm.intake.media.Hasher
import dev.hm.intake.media.Probe
import dev.hm.intake.shelf.ShelfEntry
import dev.hm.intake.shelf.ShelfMirror
import dev.hm.intake.work.CloudWork
import dev.hm.intake.work.ShelfEvents
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

/** Cloud jobs, keys, limits, shelf and headsets for the UI. Every secret stays in [CloudHub.secrets]. */
class CloudViewModel(app: Application) : AndroidViewModel(app) {
    init { CloudHub.init(app) }

    private val store = Store.get(app)
    val jobs = CloudHub.repo.jobs
    val settings = CloudHub.settings
    val pods = CloudHub.pods
    val podsError = CloudHub.podsError
    val message = MutableStateFlow<String?>(null)
    private fun say(m: String) { message.value = m }

    // ---------------------------------------------------------------- keys & provisioned credentials
    data class KeysUi(val runpod: String, val s3Access: String, val s3Secret: String, val complete: Boolean, val checked: Boolean)
    data class VaultCredUi(val name: String, val kind: String, val fingerprint: String, val status: String, val note: String? = null)
    val keys = MutableStateFlow(keysUi())
    val vaultedCreds = MutableStateFlow(vaultUi())
    val colabFirstEnabled = MutableStateFlow(CloudHub.useColabFirst)

    private fun keysUi(): KeysUi {
        val k = CloudHub.effectiveKeys()
        return KeysUi(dev.hm.intake.cloud.CloudKeys.last4(k.runpodApiKey), dev.hm.intake.cloud.CloudKeys.last4(k.s3AccessKey),
            dev.hm.intake.cloud.CloudKeys.last4(k.s3Secret), k.complete, CloudHub.keysChecked)
    }

    private fun vaultUi(): List<VaultCredUi> {
        val v = CloudHub.vault
        return v.list().map { info ->
            val st = v.status(info.name).toString()
            val note = if (info.kind == "colab_oauth") {
                v.get(info.name)?.let { dev.hm.intake.secrets.ColabCredential.parse(it) }?.let { c ->
                    (c.account ?: "Google AI Pro") + if (c.isComplete) " (ready)" else " (incomplete)"
                }
            } else null
            VaultCredUi(info.name, info.kind, info.fingerprint, st, note)
        }
    }

    fun refreshVault() {
        vaultedCreds.value = vaultUi()
        keys.value = keysUi()
        colabFirstEnabled.value = CloudHub.useColabFirst
    }

    fun importProvisionedCredentials(explicit: Boolean = false) = viewModelScope.launch(Dispatchers.IO) {
        val res = runCatching { dev.hm.intake.secrets.BundleImporter.forApp(getApplication()).importIfPresent() }
            .getOrElse { dev.hm.intake.secrets.ImportResult(emptyList(), listOf(Redact.describe(it))) }
        if (res == null) {
            if (explicit) {
                refreshVault()
                say("no pending bundle found (run `python -m dancecap.credentials provision-phone` on the PC)")
            }
            return@launch
        }
        refreshVault()
        val msg = buildString {
            if (res.imported.isNotEmpty()) append("imported ${res.imported.size} credential(s): ${res.imported.joinToString { it.name }}")
            if (res.errors.isNotEmpty()) {
                if (isNotEmpty()) append("; ")
                append("errors: ${res.errors.joinToString("; ")}")
            }
        }
        if (msg.isNotEmpty()) say(msg)
    }

    fun forgetVaultedCredentials() = viewModelScope.launch(Dispatchers.IO) {
        CloudHub.vault.forgetAll()
        refreshVault()
        say("vaulted credentials wiped from this phone")
    }

    fun setColabFirst(on: Boolean) {
        CloudHub.updateSettings { it.copy(colabFirst = on) }
        colabFirstEnabled.value = CloudHub.useColabFirst
        say(if (on) "Colab-first (CPU orchestrator) enabled" else "Direct Runpod GPU pod mode enabled")
    }

    /** Only non-blank fields change. The values go straight to the Keystore-encrypted store, never to a log. */
    fun saveKeys(runpod: String, access: String, secret: String) = viewModelScope.launch(Dispatchers.IO) {
        CloudHub.secrets.save(runpod.ifBlank { null }, access.ifBlank { null }, secret.ifBlank { null })
        keys.value = keysUi()
        say("keys saved: run Check")
    }

    fun forgetKeys() = viewModelScope.launch(Dispatchers.IO) {
        CloudHub.secrets.forget()
        CloudHub.updateSettings { it.copy(checkedFingerprint = null) }
        keys.value = keysUi()
        say("keys forgotten on this phone (revoke them in the Runpod console too if they leaked)")
    }

    data class CheckLine(val label: String, val ok: Boolean, val detail: String)
    val check = MutableStateFlow<List<CheckLine>?>(null)
    val checking = MutableStateFlow(false)

    /** Settings -> Cloud -> Check: list hm/cloudjob/, read CURRENT.json, balance, pods. All four green = keys checked. */
    fun runCheck() = viewModelScope.launch(Dispatchers.IO) {
        checking.value = true
        val out = ArrayList<CheckLine>()
        val k = CloudHub.effectiveKeys()
        if (!k.complete) {
            out += CheckLine("keys", false, "enter all three keys first")
        } else {
            val s3 = CloudHub.s3(); val rp = CloudHub.runpod()
            out += runCatching { s3.list("hm/cloudjob/").objects.size }.fold({ CheckLine("S3: list hm/cloudjob/", true, "$it object(s)") },
                { CheckLine("S3: list hm/cloudjob/", false, Redact.describe(it)) })
            out += runCatching { Deploy.parse(s3.getText("hm/cloudjob/CURRENT.json") ?: error("no CURRENT.json: deploy from the PC first")) }
                .fold({ CheckLine("CURRENT.json", true, "${it.deployId}, ${it.gpus.size} GPU type(s)") }, { CheckLine("CURRENT.json", false, Redact.describe(it)) })
            out += runCatching { rp.balance() }.fold({ CheckLine("Runpod balance", true, "$%.2f".format(it)) }, { CheckLine("Runpod balance", false, Redact.describe(it)) })
            out += runCatching { rp.listPods() }.fold({ p -> CloudHub.pods.value = p; CheckLine("Runpod pods", true, "${p.size} pod(s), ${p.count { it.isJobPod }} hmjob-*") },
                { CheckLine("Runpod pods", false, Redact.describe(it)) })
        }
        val green = out.size == 4 && out.all { it.ok }
        CloudHub.updateSettings { it.copy(checkedFingerprint = if (green) k.fingerprint() else null, checkedAtMs = System.currentTimeMillis()) }
        check.value = out
        keys.value = keysUi()
        checking.value = false
    }

    fun setLimits(l: CloudLimits) { CloudHub.updateSettings { it.copy(limits = l) }; say("limits saved") }
    fun setDebugBases(s3: String, runpod: String) { CloudHub.updateSettings { it.copy(s3BaseOverride = s3.trim(), runpodBaseOverride = runpod.trim()) } }
    val debuggable get() = CloudHub.debuggable

    // ---------------------------------------------------------------- run in cloud
    data class PlanUi(
        val batchId: String, val clipId: String, val clipName: String, val durationS: Double, val deploy: Deploy? = null,
        val plan: Planner.Plan? = null, val problems: List<String> = emptyList(), val todaySpent: Double = 0.0,
        val committed: Double = 0.0, val dailyCap: Double = CloudLimits.DEFAULT_DAILY_CAP, val loading: Boolean = true,
        val status: String = "", val error: String? = null, val title: String = "", val mono: Boolean = false,
    )
    val planUi = MutableStateFlow<PlanUi?>(null)

    fun closePlan() { planUi.value = null }

    /** Hash (if needed) and probe the clip, read CURRENT.json and the catalog, plan, check the gates. Spends nothing. */
    fun plan(batchId: String, clipId: String, monoOfMany: Boolean) = viewModelScope.launch(Dispatchers.IO) {
        val ctx = getApplication<Application>()
        val clip = store.value.clips[clipId] ?: return@launch
        val b = store.value.batches[batchId] ?: return@launch
        var ui = PlanUi(batchId, clipId, clip.displayName, clip.durationMs / 1000.0, mono = monoOfMany,
            title = defaultTitle(b.form.category, b.form.date, b.form.songTitle), status = "reading the video")
        planUi.value = ui
        try {
            var c = clip
            if (c.durationMs <= 0) {
                val info = Probe.probe(ctx, Uri.parse(c.localCopy?.let { "file://$it" } ?: c.uri))
                c = Probe.apply(c, info); store.updateClip(c.id) { Probe.apply(it, info) }
            }
            if (c.durationMs <= 0) throw IllegalStateException("could not read the video's duration")
            if (c.sha256 == null) {
                ui = ui.copy(status = "hashing ${c.displayName}"); planUi.value = ui
                val sha = Hasher.sha256(ctx, c) { d, t -> planUi.value = ui.copy(status = "hashing %d%%".format(if (t > 0) d * 100 / t else 0)) }
                store.updateClip(c.id) { it.copy(sha256 = sha) }
            }
            ui = ui.copy(durationS = c.durationMs / 1000.0, status = "reading CURRENT.json and GPU stock"); planUi.value = ui
            val engine = CloudHub.engine()
            val d = engine.readDeploy()
            val p = engine.plan(d, c.durationMs / 1000.0)
            val (spent, committed) = engine.spendToday()
            val problems = p.best?.let { engine.gateProblems(it.maxUsd, null) } ?: listOf("no allowlisted GPU in stock in ${Volume.DATA_CENTER}: " + p.skipped.joinToString("; "))
            planUi.value = ui.copy(deploy = d, plan = p, problems = problems, todaySpent = spent, committed = committed,
                dailyCap = CloudHub.settings.value.limits.dailyCapUsd, loading = false, status = "")
        } catch (e: Exception) {
            planUi.value = ui.copy(loading = false, error = Redact.describe(e), status = "")
        }
    }

    private fun defaultTitle(category: String, date: String?, song: String?) =
        (song?.takeIf { it.isNotBlank() } ?: category.replace('_', ' ').replaceFirstChar { it.uppercase() }) + (date?.let { " $it" } ?: "")

    fun requestFor(batchId: String, clipId: String, title: String): Pair<JobRequest?, List<String>> {
        val s = store.value
        val b = s.batches[batchId] ?: return null to listOf("batch gone")
        val c = s.clips[clipId] ?: return null to listOf("clip gone")
        val f = b.form
        val r = JobRequest(
            take = SpecRules.takeFor(f.take), title = title.trim(),
            subtitle = listOf(f.leadName, f.followName).filter { it.isNotBlank() }.joinToString(" & ").ifEmpty { null },
            input = JobInput("", SpecRules.safeName(c.displayName), c.size, c.sha256 ?: ""),
            lead = Dancer(f.leadName.trim(), f.leadStatureM ?: 0.0), follow = Dancer(f.followName.trim(), f.followStatureM ?: 0.0),
            level = f.level, category = f.category,
        )
        val problems = SpecRules.validate(r).map { "${it.first}: ${it.second}" } + (if (c.sha256 == null) listOf("video not hashed yet") else emptyList())
        return r to problems
    }

    /** Confirmed: register the job, enqueue upload+create, start the 30 s monitor (we are in the foreground here). */
    fun confirmRun(title: String) = viewModelScope.launch(Dispatchers.IO) {
        val ui = planUi.value ?: return@launch
        val p = ui.plan ?: return@launch
        val d = ui.deploy ?: return@launch
        val (req, problems) = requestFor(ui.batchId, ui.clipId, title)
        if (req == null || problems.isNotEmpty()) { say(problems.joinToString("; ")); return@launch }
        try {
            val job = CloudHub.engine().newJob(d, p, req, ui.batchId, ui.clipId)
            val wifi = store.value.batches[ui.batchId]?.form?.wifiOnly ?: true
            CloudWork.enqueueSubmit(getApplication(), job.jobId, wifi)
            CloudWork.startMonitor(getApplication())
            CloudWork.schedulePeriodic(getApplication())
            planUi.value = null
            say("cloud job ${job.jobId} queued: uploading first, nothing is spent until the pod starts")
        } catch (e: Exception) {
            say(Redact.describe(e))
        }
    }

    // ---------------------------------------------------------------- jobs
    fun cancel(jobId: String) = viewModelScope.launch(Dispatchers.IO) {
        CloudWork.cancelSubmit(getApplication(), jobId)
        runCatching { CloudHub.engine().cancel(jobId) }.onFailure { say(Redact.describe(it)) }
        CloudHub.repo[jobId]?.let { dev.hm.intake.work.Notifications.job(getApplication(), it) }
    }

    fun retry(jobId: String) = viewModelScope.launch(Dispatchers.IO) {
        try {
            val old = CloudHub.repo[jobId] ?: return@launch
            val j = if (old.podId == null && old.needsUpload && old.state == "failed") {
                // never got past the upload: run the same job again
                CloudHub.repo.update(jobId) { it.copy(state = "uploading", message = null, finishedMs = null) }!!
            } else CloudHub.engine().retry(jobId)
            CloudWork.enqueueSubmit(getApplication(), j.jobId, false)
            CloudWork.startMonitor(getApplication())
            say("retrying as ${j.jobId}")
        } catch (e: Exception) { say(Redact.describe(e)) }
    }

    fun resumeUpload(jobId: String) {
        CloudHub.repo.update(jobId) { it.copy(message = null) }
        CloudWork.enqueueSubmit(getApplication(), jobId, false)
        CloudWork.startMonitor(getApplication())
    }

    fun pauseUpload(jobId: String) = CloudWork.cancelSubmit(getApplication(), jobId)

    fun forgetJob(jobId: String) { val j = CloudHub.repo[jobId]; if (j != null && !j.active) CloudHub.repo.remove(jobId) }

    val refreshing = MutableStateFlow(false)
    fun refreshJobs(sweep: Boolean = true) = viewModelScope.launch(Dispatchers.IO) {
        refreshing.value = true
        runCatching { CloudWork.round(getApplication(), sweep) }
        refreshing.value = false
    }

    // ---------------------------------------------------------------- shelf
    val localClasses = MutableStateFlow<List<ShelfEntry>>(emptyList())
    val remoteClasses = MutableStateFlow<List<ShelfMirror.Remote>?>(null)
    val remoteError = MutableStateFlow<String?>(null)
    val shelfChanged = ShelfEvents.changed

    fun refreshLocal() = viewModelScope.launch(Dispatchers.IO) {
        localClasses.value = HeadsetHub.shelf.allEntries().groupBy { it.classId to it.tier }
            .map { (_, l) -> l.maxWith(compareBy({ it.created }, { it.version })) }.sortedByDescending { it.created }
    }

    fun refreshRemote() = viewModelScope.launch(Dispatchers.IO) {
        if (!CloudHub.effectiveKeys().complete) { remoteError.value = "no S3 key on this phone (Settings -> Cloud)"; return@launch }
        runCatching { CloudHub.mirror().listRemote() }
            .onSuccess { remoteClasses.value = it; remoteError.value = null }
            .onFailure { remoteError.value = Redact.describe(it) }
    }

    fun download(e: ShelfEntry) {
        CloudWork.enqueueDownload(getApplication(), e.classId, e.tier, e.version, e.manifestSha256.ifEmpty { null }, null)
        say("downloading ${e.title}")
    }

    fun removeLocal(classId: String) = viewModelScope.launch(Dispatchers.IO) {
        HeadsetHub.shelf.remove(classId)
        HeadsetHub.registry.value.keys.forEach { HeadsetHub.registry.setWanted(it, classId, false) }
        refreshLocal()
    }

    fun setWanted(headset: String, classId: String, wanted: Boolean) = viewModelScope.launch(Dispatchers.IO) {
        HeadsetHub.registry.setWanted(headset, classId, wanted)
        if (wanted && !HeadsetHub.state.value.running) HeadsetHub.startService(getApplication())
        say(if (wanted) "$classId queued for $headset: it installs at the headset's next sync" else "$classId will be removed from $headset at its next sync")
    }

    // ---------------------------------------------------------------- headsets
    val headsets = HeadsetHub.registry.all
    val server = HeadsetHub.state
    val pairing = HeadsetHub.pairing.state

    fun setServer(on: Boolean) {
        if (on) HeadsetHub.startService(getApplication()) else HeadsetHub.stopService(getApplication())
    }

    fun pair() = viewModelScope.launch(Dispatchers.IO) {
        if (!HeadsetHub.state.value.running) {
            HeadsetHub.startService(getApplication())
            for (i in 0 until 50) { if (HeadsetHub.state.value.running) break; kotlinx.coroutines.delay(200) }
        }
        if (!HeadsetHub.state.value.running) { say("headset server did not start: ${HeadsetHub.state.value.error ?: "?"}"); return@launch }
        HeadsetHub.openPairing()
        HeadsetHub.refreshAddrs()
    }

    fun cancelPairing() = HeadsetHub.closePairing()
    fun revoke(name: String) = HeadsetHub.registry.revoke(name)
    fun forgetHeadset(name: String) = HeadsetHub.registry.forget(name)
    fun refreshAddrs() = HeadsetHub.refreshAddrs()
}
