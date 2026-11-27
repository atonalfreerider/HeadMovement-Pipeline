package dev.hm.intake.work

import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import dev.hm.intake.R
import dev.hm.intake.cloud.CloudException
import dev.hm.intake.cloud.CloudHub
import dev.hm.intake.cloud.JobEngine
import dev.hm.intake.cloud.Redact
import dev.hm.intake.cloud.RunpodError
import dev.hm.intake.cloud.S3Client
import dev.hm.intake.cloud.S3Error
import dev.hm.intake.data.Store
import dev.hm.intake.media.Hasher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.TimeUnit

private const val TAG = "CloudWork"

/** Scheduling helpers and the shared watchdog round. */
object CloudWork {
    fun submitName(jobId: String) = "cloud-submit-$jobId"

    fun enqueueSubmit(ctx: Context, jobId: String, wifiOnly: Boolean) {
        val req = OneTimeWorkRequestBuilder<CloudSubmitWorker>()
            .setInputData(workDataOf("job_id" to jobId))
            .setConstraints(Constraints.Builder().setRequiredNetworkType(if (wifiOnly) NetworkType.UNMETERED else NetworkType.CONNECTED).build())
            .addTag("cloud").build()
        WorkManager.getInstance(ctx).enqueueUniqueWork(submitName(jobId), ExistingWorkPolicy.KEEP, req)
    }

    fun cancelSubmit(ctx: Context, jobId: String) = WorkManager.getInstance(ctx).cancelUniqueWork(submitName(jobId))

    fun schedulePeriodic(ctx: Context) {
        val req = PeriodicWorkRequestBuilder<CloudWatchWorker>(15, TimeUnit.MINUTES)
            .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build()).build()
        WorkManager.getInstance(ctx).enqueueUniquePeriodicWork("cloud-watch", ExistingPeriodicWorkPolicy.KEEP, req)
    }

    fun enqueueDownload(ctx: Context, classId: String, tier: String, version: String, manifestSha: String?, jobId: String?) {
        val req = OneTimeWorkRequestBuilder<ShelfDownloadWorker>()
            .setInputData(workDataOf("class_id" to classId, "tier" to tier, "version" to version, "manifest_sha256" to manifestSha, "job_id" to jobId))
            .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
            .addTag("shelf").build()
        WorkManager.getInstance(ctx).enqueueUniqueWork("shelf-$classId-$tier-$version", ExistingWorkPolicy.KEEP, req)
    }

    /** Starts the 30 s monitor loop. Allowed from the foreground; from the background it may be refused (the 15 min check covers). */
    fun startMonitor(ctx: Context) {
        runCatching { ctx.startForegroundService(Intent(ctx, JobMonitorService::class.java)) }
            .onFailure { Log.w(TAG, "monitor not started now: ${it.javaClass.simpleName}") }
    }

    /**
     * One watchdog round: poll every job that has a pod, notify, start shelf downloads for finished jobs, and (if
     * [sweep]) list the account's pods and delete orphans. Returns how many jobs still need the phone.
     */
    fun round(ctx: Context, sweep: Boolean): Int {
        CloudHub.init(ctx)
        if (!CloudHub.effectiveKeys().complete) return CloudHub.repo.value.values.count { it.active }
        val engine = CloudHub.engine()
        for (j in CloudHub.repo.value.values.filter { it.active }) {
            if (j.podId != null) {
                val o = runCatching { engine.poll(j.jobId) }.onFailure { Log.w(TAG, "poll ${j.jobId}: ${Redact.describe(it)}") }.getOrNull()
                if (o?.becameDone == true) o.job.result?.let { r -> enqueueDownload(ctx, r.classId, r.tier, r.version, r.manifestSha256, j.jobId) }
            }
            CloudHub.repo[j.jobId]?.let { Notifications.job(ctx, it) }
        }
        // pick up delayed Runpod billing records for recently finished jobs without keeping JobMonitorService alive
        for (j in CloudHub.repo.value.values.filter { it.final && it.podId != null && it.podDeleted && it.costActual == null && it.costChecks < 12 }) {
            runCatching { engine.poll(j.jobId) }
        }
        CloudHub.repo.value.values.filter { it.state == "done" && it.shelf.isEmpty() && it.result != null }.forEach { j ->
            j.result?.let { r -> enqueueDownload(ctx, r.classId, r.tier, r.version, r.manifestSha256, j.jobId) }
        }
        if (sweep) runCatching { engine.sweep() }
            .onSuccess { CloudHub.pods.value = it.pods; CloudHub.podsError.value = null; CloudHub.lastSweepMs.value = System.currentTimeMillis() }
            .onFailure { CloudHub.podsError.value = Redact.describe(it) }
        return CloudHub.repo.value.values.count { it.active }
    }
}

/** Upload + spec + gates + pod create for one job, in the foreground (dataSync). Resumable. */
class CloudSubmitWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    private val jobId get() = inputData.getString("job_id") ?: ""

    private fun info(text: String, done: Long, total: Long): ForegroundInfo {
        Notifications.ensureChannels(applicationContext)
        val pct = if (total > 0) (done * 100 / total).toInt() else 0
        val n = NotificationCompat.Builder(applicationContext, Notifications.CH_JOBS)
            .setSmallIcon(R.drawable.ic_stat_upload).setContentTitle("Cloud job $jobId")
            .setContentText(text).setProgress(100, pct, total <= 0).setOngoing(true).setOnlyAlertOnce(true)
            .setContentIntent(Notifications.openApp(applicationContext))
            .addAction(0, "Pause", WorkManager.getInstance(applicationContext).createCancelPendingIntent(id)).build()
        return ForegroundInfo(Notifications.jobNotifId(jobId) + 20000, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    override suspend fun getForegroundInfo() = info("starting", 0, 0)

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        CloudHub.init(applicationContext)
        val repo = CloudHub.repo
        val job = repo[jobId] ?: return@withContext Result.failure()
        if (job.final || job.podId != null) return@withContext Result.success()
        runCatching { setForeground(info("starting", 0, 0)) }
        val source = if (!job.needsUpload) null else job.clipId?.let { cid ->
            Store.get(applicationContext).value.clips[cid]?.let { Hasher.source(applicationContext, it) }
        }
        var last = 0L
        try {
            CloudHub.engine().submit(jobId, source, isCancelled = { isStopped }) { d, t ->
                val now = System.currentTimeMillis()
                if (now - last > 1000) { last = now; runCatching { setForegroundAsync(info("uploading ${d / 1_000_000} / ${t / 1_000_000} MB", d, t)) } }
            }
            repo[jobId]?.let { Notifications.job(applicationContext, it) }
            CloudWork.startMonitor(applicationContext)
            Result.success()
        } catch (e: S3Client.Cancelled) {
            repo.update(jobId) { it.copy(message = "upload paused") }
            Result.failure()
        } catch (e: JobEngine.Blocked) {
            repo.update(jobId) { it.copy(state = "failed", message = Redact.scrub(e.message), finishedMs = System.currentTimeMillis()) }
            repo[jobId]?.let { Notifications.job(applicationContext, it) }
            Result.failure()
        } catch (e: S3Error) {
            repo.update(jobId) { it.copy(message = Redact.scrub(e.message)) }
            if (e.status == 403) { repo.update(jobId) { it.copy(state = "failed", finishedMs = System.currentTimeMillis()) }; Result.failure() } else Result.retry()
        } catch (e: RunpodError.Unauthorized) {
            repo.update(jobId) { it.copy(state = "failed", message = Redact.scrub(e.message), finishedMs = System.currentTimeMillis()) }
            Result.failure()
        } catch (e: CloudException) {
            repo.update(jobId) { it.copy(message = Redact.scrub(e.message) + " (will retry)") }
            Result.retry()
        } catch (e: Exception) {
            repo.update(jobId) { it.copy(message = Redact.describe(e) + " (will retry)") }
            Result.retry()
        }
    }
}

/** Every 15 min (app closed too): the watchdog round and the orphan sweep. */
class CloudWatchWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        CloudHub.init(applicationContext)
        val recent = CloudHub.repo.value.values.any { it.active || System.currentTimeMillis() - (it.finishedMs ?: it.createdMs) < 24 * 3600_000L }
        val active = CloudWork.round(applicationContext, sweep = recent)
        if (active > 0) CloudWork.startMonitor(applicationContext)
        Result.success()
    }
}

/** Downloads one class from hm/shelf/ into the phone's shelf mirror (foreground, resumable). */
class ShelfDownloadWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    private val classId get() = inputData.getString("class_id") ?: ""

    private fun info(done: Long, total: Long): ForegroundInfo {
        Notifications.ensureChannels(applicationContext)
        val n = NotificationCompat.Builder(applicationContext, Notifications.CH_JOBS)
            .setSmallIcon(R.drawable.ic_stat_upload).setContentTitle("Downloading class $classId")
            .setContentText("${done / 1_000_000} / ${total / 1_000_000} MB")
            .setProgress(100, if (total > 0) (done * 100 / total).toInt() else 0, total <= 0)
            .setOngoing(true).setOnlyAlertOnce(true).setContentIntent(Notifications.openApp(applicationContext)).build()
        return ForegroundInfo(6000 + (classId.hashCode() and 0xfff), n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    override suspend fun getForegroundInfo() = info(0, 0)

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        CloudHub.init(applicationContext)
        val tier = inputData.getString("tier") ?: "quest_10k"
        val ver = inputData.getString("version") ?: return@withContext Result.failure()
        val jobId = inputData.getString("job_id")
        runCatching { setForeground(info(0, 0)) }
        jobId?.let { id -> CloudHub.repo.update(id) { it.copy(shelf = "downloading") } }
        var last = 0L
        try {
            CloudHub.mirror().download(classId, tier, ver, inputData.getString("manifest_sha256")) { d, t ->
                val now = System.currentTimeMillis()
                if (now - last > 1000) { last = now; runCatching { setForegroundAsync(info(d, t)) } }
            }
            jobId?.let { id -> CloudHub.repo.update(id) { it.copy(shelf = "done") } }
            ShelfEvents.changed.value = System.currentTimeMillis()
            Result.success()
        } catch (e: Exception) {
            val msg = Redact.describe(e)
            jobId?.let { id -> CloudHub.repo.update(id) { it.copy(shelf = "failed: $msg") } }
            if (runAttemptCount < 5) Result.retry() else Result.failure()
        }
    }
}

object ShelfEvents { val changed = kotlinx.coroutines.flow.MutableStateFlow(0L) }

/**
 * The 30 s loop while cloud jobs need the phone (foreground, specialUse: no 6 h dataSync cap). It polls status.json +
 * the pod, applies the watchdog, keeps a notification per job, sweeps orphans every 15 min, and stops itself when no
 * job is active.
 */
class JobMonitorService : Service() {
    private var scope: CoroutineScope? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        CloudHub.init(this)
        Notifications.ensureChannels(this)
        val n = NotificationCompat.Builder(this, Notifications.CH_JOBS)
            .setSmallIcon(R.drawable.ic_stat_upload).setContentTitle("Watching cloud jobs")
            .setContentText("Checks every 30 s; deletes a pod that misbehaves").setOngoing(true)
            .setContentIntent(Notifications.openApp(this)).build()
        startForeground(Notifications.ID_MONITOR, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        if (scope == null) {
            val sc = CoroutineScope(SupervisorJob() + Dispatchers.IO)
            scope = sc
            sc.launch {
                var lastSweep = 0L
                while (isActive) {
                    val now = System.currentTimeMillis()
                    val sweep = now - lastSweep > 15 * 60_000L
                    if (sweep) lastSweep = now
                    val active = runCatching { CloudWork.round(this@JobMonitorService, sweep) }.getOrDefault(1)
                    if (active == 0) break
                    delay(30_000)
                }
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        scope?.cancel(); scope = null
        super.onDestroy()
    }
}
