package dev.hm.intake.media

import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import androidx.core.content.IntentCompat
import dev.hm.intake.data.Store
import dev.hm.intake.model.Clip
import dev.hm.intake.model.ReceivedVia
import java.io.File

/**
 * Takes videos from the share sheet (SEND / SEND_MULTIPLE) and the photo picker. URI grants from those are
 * temporary, so each video is copied into getExternalFilesDir("inbox") right away.
 */
class ShareIntake(private val ctx: Context, private val store: Store) {

    data class Result(val added: Int, val errors: List<String>)

    fun urisFrom(intent: Intent): List<Uri> = when (intent.action) {
        Intent.ACTION_SEND -> listOfNotNull(IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java))
        Intent.ACTION_SEND_MULTIPLE ->
            IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java).orEmpty()
        else -> emptyList()
    }.ifEmpty {
        val cd = intent.clipData ?: return@ifEmpty emptyList()
        List(cd.itemCount) { cd.getItemAt(it).uri }.filterNotNull()
    }.filter(::isContentUri)

    /**
     * Only content:// URIs are imported. A file:// URI would be opened with this app's own permissions, so another
     * app could share file:///data/data/dev.hm.intake/... and have ClassCap copy (and later upload) its private files.
     */
    private fun isContentUri(u: Uri): Boolean = u.scheme.equals(ContentResolver.SCHEME_CONTENT, ignoreCase = true)

    fun import(uris: List<Uri>, via: ReceivedVia, progress: (String) -> Unit = {}): Result {
        val dir = ctx.getExternalFilesDir("inbox") ?: File(ctx.filesDir, "inbox")
        dir.mkdirs()
        var added = 0
        val errors = mutableListOf<String>()
        for (u in uris) {
            if (!isContentUri(u)) { errors += "${u.lastPathSegment}: only shared content:// videos are accepted"; continue }
            try {
                val (name, size) = nameAndSize(u)
                val id = Clip.idFor(u.toString(), size)
                if (store.value.clips[id]?.localCopy?.let { File(it).exists() } == true) continue
                val free = StatFs(dir.path).availableBytes
                if (size > 0 && free < (size * 1.1).toLong()) {
                    errors += "$name: not enough space (${size / 1_000_000} MB needed, ${free / 1_000_000} MB free)"
                    continue
                }
                progress("copying $name")
                val safe = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
                val dest = File(dir, "${id.take(8)}_$safe")
                val tmp = File(dir, dest.name + ".part")
                ctx.contentResolver.openInputStream(u)?.use { input ->
                    tmp.outputStream().use { out -> input.copyTo(out, 1 shl 20) }
                } ?: throw java.io.FileNotFoundException(u.toString())
                if (!tmp.renameTo(dest)) throw java.io.IOException("rename failed")
                val localUri = Uri.fromFile(dest)
                val base = Clip(
                    id = id, uri = localUri.toString(), displayName = name, size = dest.length(),
                    dateAddedMs = System.currentTimeMillis(), receivedVia = via, localCopy = dest.absolutePath,
                )
                store.upsertClips(listOf(Probe.apply(base, Probe.probe(ctx, localUri))))
                added++
            } catch (e: Exception) {
                errors += "${u.lastPathSegment}: ${e.message}"
            }
        }
        return Result(added, errors)
    }

    private fun nameAndSize(u: Uri): Pair<String, Long> {
        var name = u.lastPathSegment ?: "video.mp4"
        var size = -1L
        ctx.contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                c.getString(0)?.let { name = it }
                if (!c.isNull(1)) size = c.getLong(1)
            }
        }
        return name to size
    }
}
