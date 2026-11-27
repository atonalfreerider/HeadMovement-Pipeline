package dev.hm.intake.media

import android.content.Context
import android.net.Uri
import dev.hm.intake.model.Clip
import dev.hm.intake.net.ByteSource
import dev.hm.intake.net.FileByteSource
import dev.hm.intake.net.Hashing
import dev.hm.intake.net.skipFully
import java.io.File
import java.io.FileInputStream
import java.io.InputStream

/** ByteSource over a content:// URI; seeks with a FileChannel when possible, else skip(). */
class ContentUriSource(private val ctx: Context, private val uri: Uri, override val size: Long) : ByteSource {
    override fun open(offset: Long): InputStream {
        val pfd = ctx.contentResolver.openFileDescriptor(uri, "r")
        if (pfd != null) {
            val s = FileInputStream(pfd.fileDescriptor)
            try {
                s.channel.position(offset)
                return object : java.io.FilterInputStream(s) {
                    override fun close() { super.close(); pfd.close() }
                }
            } catch (e: Exception) {
                s.close(); pfd.close()
            }
        }
        val s = ctx.contentResolver.openInputStream(uri) ?: throw java.io.FileNotFoundException(uri.toString())
        s.skipFully(offset)
        return s
    }
}

object Hasher {
    fun source(ctx: Context, c: Clip): ByteSource {
        c.localCopy?.let { val f = File(it); if (f.exists()) return FileByteSource(f) }
        return ContentUriSource(ctx, Uri.parse(c.uri), c.size)
    }

    fun sha256(ctx: Context, c: Clip, progress: (Long, Long) -> Unit = { _, _ -> }): String =
        Hashing.sha256(source(ctx, c), progress)
}
