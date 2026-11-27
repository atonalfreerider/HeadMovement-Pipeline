package dev.hm.intake.work

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import dev.hm.intake.MainActivity
import dev.hm.intake.R

object Notifications {
    const val CH_UPLOAD = "uploads"
    const val CH_RECEIVE = "receive"
    const val ID_RECEIVE = 4242
    const val CH_JOBS = "cloud_jobs"
    const val CH_JOB_END = "cloud_job_end"
    const val CH_HEADSET = "headset_server"
    const val ID_HEADSET = 4300
    const val ID_MONITOR = 4301
    fun jobNotifId(jobId: String) = 5000 + (jobId.hashCode() and 0x3fff)

    fun ensureChannels(ctx: Context) {
        val nm = ctx.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH_UPLOAD, "Uploads", NotificationManager.IMPORTANCE_LOW))
        nm.createNotificationChannel(NotificationChannel(CH_RECEIVE, "Receive mode", NotificationManager.IMPORTANCE_DEFAULT))
        nm.createNotificationChannel(NotificationChannel(CH_JOBS, "Cloud jobs (running)", NotificationManager.IMPORTANCE_LOW))
        nm.createNotificationChannel(NotificationChannel(CH_JOB_END, "Cloud jobs (finished)", NotificationManager.IMPORTANCE_DEFAULT))
        nm.createNotificationChannel(NotificationChannel(CH_HEADSET, "Headset server", NotificationManager.IMPORTANCE_LOW))
    }

    fun openApp(ctx: Context): PendingIntent = PendingIntent.getActivity(
        ctx, 0, Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )

    fun canPost(ctx: Context) = android.os.Build.VERSION.SDK_INT < 33 ||
        ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED

    fun receiveReminder(ctx: Context) {
        ensureChannels(ctx)
        if (!canPost(ctx)) return
        val n = NotificationCompat.Builder(ctx, CH_RECEIVE)
            .setSmallIcon(R.drawable.ic_stat_upload)
            .setContentTitle("Quick Share visibility ends soon")
            .setContentText("Tap to renew \"Everyone\" visibility for another 10 minutes.")
            .setContentIntent(openApp(ctx))
            .setAutoCancel(true)
            .build()
        try { NotificationManagerCompat.from(ctx).notify(ID_RECEIVE, n) } catch (_: SecurityException) { }
    }

    /** One line per job for its notification: state, step, progress, cost. */
    fun jobLine(j: dev.hm.intake.cloud.CloudJob): String {
        val st = j.status
        return buildString {
            append(j.state)
            if (j.state == "uploading" && j.input.bytes > 0) append(" %d%%".format(j.uploadedBytes * 100 / j.input.bytes))
            st?.step?.takeIf { !j.final }?.let { append(" · ").append(it) }
            st?.progress?.takeIf { !j.final }?.let { append(" %d%%".format((it * 100).toInt())) }
            if (j.podId != null) append(" · $%.2f / $%.2f".format(j.costActual ?: j.costSoFar, j.maxUsd))
        }
    }

    /** Ongoing notification while a job runs; a normal one once it ends. */
    fun job(ctx: Context, j: dev.hm.intake.cloud.CloudJob) {
        ensureChannels(ctx)
        if (!canPost(ctx)) return
        val n = NotificationCompat.Builder(ctx, if (j.final) CH_JOB_END else CH_JOBS)
            .setSmallIcon(R.drawable.ic_stat_upload)
            .setContentTitle((if (j.final) "Cloud job ${j.state}: " else "Cloud job: ") + j.title)
            .setContentText(if (j.final) (j.message ?: jobLine(j)) else jobLine(j))
            .setSubText(j.jobId)
            .setOngoing(!j.final)
            .setOnlyAlertOnce(true)
            .setContentIntent(openApp(ctx))
            .apply {
                val p = j.status?.progress
                if (!j.final && p != null) setProgress(100, (p * 100).toInt(), false)
                else if (j.state == "uploading" && j.input.bytes > 0) setProgress(100, (j.uploadedBytes * 100 / j.input.bytes).toInt(), false)
            }
            .build()
        try { NotificationManagerCompat.from(ctx).notify(jobNotifId(j.jobId), n) } catch (_: SecurityException) { }
    }
}
