package dev.hm.intake.media

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import dev.hm.intake.model.Clip
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/** Reads container metadata with MediaMetadataRetriever and track formats with MediaExtractor. */
object Probe {
    data class Info(
        val durationMs: Long = 0, val width: Int = 0, val height: Int = 0, val rotation: Int = 0,
        val creationTimeMs: Long? = null, val fps: Double? = null, val hasAudio: Boolean? = null,
        val codec: String? = null, val bitrateBps: Long? = null,
    )

    fun probe(ctx: Context, uri: Uri): Info {
        var info = Info()
        val mmr = MediaMetadataRetriever()
        try {
            mmr.setDataSource(ctx, uri)
            fun i(k: Int) = mmr.extractMetadata(k)
            val dur = i(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0
            val frames = i(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toLongOrNull()
            val capFps = i(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)?.toDoubleOrNull()
            val fps = capFps?.takeIf { it > 0 } ?: if (frames != null && dur > 0) frames * 1000.0 / dur else null
            info = info.copy(
                durationMs = dur,
                width = i(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0,
                height = i(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0,
                rotation = i(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0,
                creationTimeMs = parseDate(i(MediaMetadataRetriever.METADATA_KEY_DATE)),
                fps = fps?.let { Math.round(it * 1000) / 1000.0 },
                hasAudio = i(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO) == "yes",
                bitrateBps = i(MediaMetadataRetriever.METADATA_KEY_BITRATE)?.toLongOrNull(),
            )
        } catch (_: Exception) {
        } finally {
            runCatching { mmr.release() }
        }
        val ex = MediaExtractor()
        try {
            ex.setDataSource(ctx, uri, null)
            for (t in 0 until ex.trackCount) {
                val f = ex.getTrackFormat(t)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && info.codec == null) {
                    val br = if (f.containsKey(MediaFormat.KEY_BIT_RATE)) f.getInteger(MediaFormat.KEY_BIT_RATE).toLong() else null
                    info = info.copy(codec = mime, bitrateBps = br ?: info.bitrateBps)
                }
                if (mime.startsWith("audio/") && info.hasAudio != true) info = info.copy(hasAudio = true)
            }
        } catch (_: Exception) {
        } finally {
            runCatching { ex.release() }
        }
        return info
    }

    fun apply(c: Clip, i: Info) = c.copy(
        durationMs = i.durationMs.takeIf { it > 0 } ?: c.durationMs, width = i.width.takeIf { it > 0 } ?: c.width,
        height = i.height.takeIf { it > 0 } ?: c.height, rotation = i.rotation, creationTimeMs = i.creationTimeMs,
        fps = i.fps, hasAudio = i.hasAudio, codec = i.codec, bitrateBps = i.bitrateBps,
    )

    /** METADATA_KEY_DATE looks like "20261126T183012.000Z"; 1904/1970 placeholders are treated as unknown. */
    fun parseDate(s: String?): Long? {
        if (s.isNullOrBlank()) return null
        for (p in listOf("yyyyMMdd'T'HHmmss.SSS'Z'", "yyyyMMdd'T'HHmmss'Z'", "yyyyMMdd'T'HHmmss")) {
            try {
                val f = SimpleDateFormat(p, Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC"); isLenient = false }
                val t = f.parse(s)?.time ?: continue
                return if (t < 946_684_800_000L) null else t   // before 2000 = placeholder
            } catch (_: Exception) {
            }
        }
        return null
    }
}
