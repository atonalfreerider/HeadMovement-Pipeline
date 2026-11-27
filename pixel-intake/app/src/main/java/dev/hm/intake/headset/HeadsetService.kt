package dev.hm.intake.headset

import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import androidx.core.app.NotificationCompat
import dev.hm.intake.R
import dev.hm.intake.work.Notifications

/** Foreground service (connectedDevice) that keeps the headset HTTPS server and discovery responder running. */
class HeadsetService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            Thread { HeadsetHub.stop() }.start()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        HeadsetHub.init(this)
        Notifications.ensureChannels(this)
        val n = NotificationCompat.Builder(this, Notifications.CH_HEADSET)
            .setSmallIcon(R.drawable.ic_stat_upload)
            .setContentTitle("Headset server on")
            .setContentText("Serving classes to paired headsets on port ${HeadsetHub.PORT}")
            .setOngoing(true)
            .setContentIntent(Notifications.openApp(this))
            .build()
        startForeground(Notifications.ID_HEADSET, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
        Thread { HeadsetHub.start() }.start()
        return START_STICKY
    }

    override fun onDestroy() {
        Thread { HeadsetHub.stop() }.start()
        super.onDestroy()
    }

    companion object {
        const val ACTION_STOP = "dev.hm.intake.headset.STOP"
    }
}
