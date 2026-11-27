package dev.hm.intake.ui

import android.content.Context
import android.graphics.Bitmap
import android.media.ThumbnailUtils
import android.net.Uri
import android.util.Size
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import dev.hm.intake.model.Clip
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.DateFormat
import java.util.Date

fun loadThumb(ctx: Context, c: Clip): Bitmap? = try {
    val sz = Size(320, 180)
    val local = c.localCopy?.let(::File)?.takeIf { it.exists() }
    when {
        local != null -> ThumbnailUtils.createVideoThumbnail(local, sz, null)
        c.uri.startsWith("content://") -> ctx.contentResolver.loadThumbnail(Uri.parse(c.uri), sz, null)
        else -> null
    }
} catch (_: Exception) { null }

@Composable
fun Thumb(c: Clip, modifier: Modifier = Modifier.size(112.dp, 63.dp)) {
    val ctx = LocalContext.current
    val bmp by produceState<Bitmap?>(null, c.id, c.localCopy) {
        value = withContext(Dispatchers.IO) { loadThumb(ctx, c) }
    }
    Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant), contentAlignment = Alignment.Center) {
        val b = bmp
        if (b != null) Image(b.asImageBitmap(), null, Modifier.matchParentSize(), contentScale = ContentScale.Crop)
        else Text("video", style = MaterialTheme.typography.labelSmall)
    }
}

fun fmtBytes(b: Long): String = when {
    b >= 1L shl 30 -> "%.2f GB".format(b / 1073741824.0)
    b >= 1L shl 20 -> "%.1f MB".format(b / 1048576.0)
    b >= 1024 -> "%.0f kB".format(b / 1024.0)
    else -> "$b B"
}

fun fmtDur(ms: Long): String { val s = ms / 1000; return "%d:%02d".format(s / 60, s % 60) }

fun fmtTime(ms: Long?): String = if (ms == null || ms <= 0) "-" else
    DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.MEDIUM).format(Date(ms))

fun clipSummary(c: Clip): String = buildString {
    append(fmtDur(c.durationMs)); append("  "); append(fmtBytes(c.size))
    if (c.width > 0) append("  ${c.width}x${c.height}")
    c.fps?.let { append("  %.2f fps".format(it)) }
    if (c.rotation != 0) append("  rot ${c.rotation}")
    c.codec?.let { append("  " + it.removePrefix("video/")) }
}

/** Small chip naming the active route to the PC: "USB", "Tailscale" or "offline". */
@Composable
fun RouteChip(state: dev.hm.intake.net.RouteState, prefix: String = "PC", modifier: Modifier = Modifier) {
    val (bg, fg) = when (state) {
        is dev.hm.intake.net.RouteState.Up -> MaterialTheme.colorScheme.secondaryContainer to MaterialTheme.colorScheme.onSecondaryContainer
        is dev.hm.intake.net.RouteState.Down -> MaterialTheme.colorScheme.errorContainer to MaterialTheme.colorScheme.onErrorContainer
        else -> MaterialTheme.colorScheme.surfaceVariant to MaterialTheme.colorScheme.onSurfaceVariant
    }
    Box(modifier.background(bg, androidx.compose.foundation.shape.RoundedCornerShape(50))
        .padding(horizontal = 10.dp, vertical = 3.dp)) {
        Text("$prefix: ${state.chip}", color = fg, style = MaterialTheme.typography.labelMedium)
    }
}
