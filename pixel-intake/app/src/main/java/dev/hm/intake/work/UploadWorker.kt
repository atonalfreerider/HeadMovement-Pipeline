package dev.hm.intake.work

import android.content.Context
import android.content.pm.ServiceInfo
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import dev.hm.intake.R
import dev.hm.intake.data.Store
import dev.hm.intake.model.BatchState
import dev.hm.intake.net.IntakeError
import dev.hm.intake.net.Uploader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Uploads one batch in the foreground (dataSync). Unique work "upload-<batchId>"; resumable across reboots. */
class UploadWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {

    private val batchId: String get() = inputData.getString(KEY_BATCH) ?: ""
    private val notifId: Int get() = 1000 + (batchId.hashCode() and 0xffff)

    private fun info(text: String, done: Long, total: Long): ForegroundInfo {
        Notifications.ensureChannels(applicationContext)
        val pct = if (total > 0) (done * 100 / total).toInt() else 0
        val n = NotificationCompat.Builder(applicationContext, Notifications.CH_UPLOAD)
            .setSmallIcon(R.drawable.ic_stat_upload)
            .setContentTitle("ClassCap upload")
            .setContentText("$text  ${done / 1_000_000} / ${total / 1_000_000} MB")
            .setProgress(100, pct, total <= 0)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(Notifications.openApp(applicationContext))
            .addAction(0, "Pause", WorkManager.getInstance(applicationContext).createCancelPendingIntent(id))
            .build()
        return ForegroundInfo(notifId, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    override suspend fun getForegroundInfo(): ForegroundInfo = info("starting", 0, 0)

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        val store = Store.get(applicationContext)
        runCatching { setForeground(info("starting", 0, 0)) }
        var lastPush = 0L
        try {
            BatchRunner(applicationContext, store).run(batchId, isCancelled = { isStopped }) { done, total, label ->
                val now = System.currentTimeMillis()
                if (now - lastPush > 1000) {
                    lastPush = now
                    setProgressAsync(workDataOf("done" to done, "total" to total))
                    runCatching { setForegroundAsync(info(label, done, total)) }
                }
            }
            Result.success()
        } catch (e: Uploader.Cancelled) {
            Result.failure()   // paused by the user; state kept, re-enqueue resumes
        } catch (e: IntakeError.Offline) {
            store.updateBatch(batchId) { it.copy(lastError = "PC offline - uploads queued") }
            Result.retry()
        } catch (e: Uploader.GaveUp) {
            store.updateBatch(batchId) { it.copy(lastError = e.message) }
            Result.retry()
        } catch (e: Exception) {
            store.updateBatch(batchId) {
                it.copy(lastError = e.message ?: e.javaClass.simpleName,
                    state = if (it.state == BatchState.UPLOADING) BatchState.UPLOADING else it.state)
            }
            Result.failure()
        }
    }

    companion object {
        const val KEY_BATCH = "batch_id"
        fun uniqueName(batchId: String) = "upload-$batchId"

        fun enqueue(ctx: Context, batchId: String, wifiOnly: Boolean) {
            val req = OneTimeWorkRequestBuilder<UploadWorker>()
                .setInputData(workDataOf(KEY_BATCH to batchId))
                .setConstraints(Constraints.Builder()
                    .setRequiredNetworkType(if (wifiOnly) NetworkType.UNMETERED else NetworkType.CONNECTED)
                    .build())
                .addTag("upload")
                .build()
            WorkManager.getInstance(ctx).enqueueUniqueWork(uniqueName(batchId), ExistingWorkPolicy.KEEP, req)
        }

        fun pause(ctx: Context, batchId: String) {
            WorkManager.getInstance(ctx).cancelUniqueWork(uniqueName(batchId))
        }
    }
}

/** Posts the "renew Quick Share visibility" reminder. */
class ReceiveReminderWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    override suspend fun doWork(): Result {
        Notifications.receiveReminder(applicationContext)
        return Result.success()
    }

    companion object {
        fun schedule(ctx: Context, delayMs: Long) {
            val req = OneTimeWorkRequestBuilder<ReceiveReminderWorker>()
                .setInitialDelay(delayMs, java.util.concurrent.TimeUnit.MILLISECONDS).build()
            WorkManager.getInstance(ctx).enqueueUniqueWork("receive-reminder", ExistingWorkPolicy.REPLACE, req)
        }
    }
}
