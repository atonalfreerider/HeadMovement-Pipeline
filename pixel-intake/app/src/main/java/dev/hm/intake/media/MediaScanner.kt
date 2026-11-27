package dev.hm.intake.media

import android.Manifest
import android.content.ContentUris
import android.content.Context
import android.content.pm.PackageManager
import android.database.ContentObserver
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import androidx.core.content.ContextCompat
import dev.hm.intake.data.Store
import dev.hm.intake.model.Clip
import dev.hm.intake.model.ReceivedVia

/** Finds videos that Quick Share saved under Download/Quick Share and keeps the Store in sync. */
class MediaScanner(private val ctx: Context, private val store: Store) {

    enum class Access { FULL, PARTIAL, NONE }

    fun access(): Access {
        fun granted(p: String) = ContextCompat.checkSelfPermission(ctx, p) == PackageManager.PERMISSION_GRANTED
        return when {
            Build.VERSION.SDK_INT >= 33 && granted(Manifest.permission.READ_MEDIA_VIDEO) -> Access.FULL
            Build.VERSION.SDK_INT >= 34 && granted(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) -> Access.PARTIAL
            Build.VERSION.SDK_INT < 33 && granted(Manifest.permission.READ_EXTERNAL_STORAGE) -> Access.FULL
            else -> Access.NONE
        }
    }

    /** Query and add new clips (probed). Returns the number of new clips. */
    fun scan(): Int {
        if (access() == Access.NONE) return 0
        val uri = MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        val proj = arrayOf(
            MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME, MediaStore.Video.Media.SIZE,
            MediaStore.Video.Media.DATE_ADDED, MediaStore.Video.Media.DURATION,
            MediaStore.Video.Media.WIDTH, MediaStore.Video.Media.HEIGHT,
        )
        val found = mutableListOf<Clip>()
        ctx.contentResolver.query(
            uri, proj, "${MediaStore.Video.Media.RELATIVE_PATH} LIKE ?", arrayOf("Download/Quick Share%"),
            "${MediaStore.Video.Media.DATE_ADDED} ASC",
        )?.use { c ->
            val iId = c.getColumnIndexOrThrow(proj[0]); val iName = c.getColumnIndexOrThrow(proj[1])
            val iSize = c.getColumnIndexOrThrow(proj[2]); val iAdded = c.getColumnIndexOrThrow(proj[3])
            val iDur = c.getColumnIndexOrThrow(proj[4]); val iW = c.getColumnIndexOrThrow(proj[5]); val iH = c.getColumnIndexOrThrow(proj[6])
            while (c.moveToNext()) {
                val itemUri = ContentUris.withAppendedId(uri, c.getLong(iId)).toString()
                val size = c.getLong(iSize)
                if (size <= 0) continue  // still being written
                found += Clip(
                    id = Clip.idFor(itemUri, size), uri = itemUri, displayName = c.getString(iName) ?: "video",
                    size = size, dateAddedMs = c.getLong(iAdded) * 1000, durationMs = c.getLong(iDur),
                    width = c.getInt(iW), height = c.getInt(iH), receivedVia = ReceivedVia.QUICKSHARE,
                )
            }
        }
        val known = store.value.clips
        val fresh = found.filter { it.id !in known }
        if (fresh.isEmpty()) return 0
        store.upsertClips(fresh.map { Probe.apply(it, Probe.probe(ctx, android.net.Uri.parse(it.uri))) })
        return fresh.size
    }

    private var observer: ContentObserver? = null

    fun register(onChange: () -> Unit) {
        if (observer != null) return
        observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) = onChange()
        }.also {
            ctx.contentResolver.registerContentObserver(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, it)
        }
    }

    fun unregister() {
        observer?.let { ctx.contentResolver.unregisterContentObserver(it) }
        observer = null
    }

    companion object {
        /** Permissions to request; on 34+ include USER_SELECTED so the system shows the partial-access choice. */
        fun permissions(): Array<String> = when {
            Build.VERSION.SDK_INT >= 34 -> arrayOf(Manifest.permission.READ_MEDIA_VIDEO, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
            Build.VERSION.SDK_INT >= 33 -> arrayOf(Manifest.permission.READ_MEDIA_VIDEO)
            else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }
    }
}
