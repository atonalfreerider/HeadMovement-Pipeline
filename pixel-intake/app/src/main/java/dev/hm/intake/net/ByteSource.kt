package dev.hm.intake.net

import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.security.MessageDigest

/** A file to upload, without Android types so the uploader can be unit tested. */
interface ByteSource {
    val size: Long
    /** Open a stream positioned at [offset]. */
    fun open(offset: Long): InputStream
}

class FileByteSource(private val file: File) : ByteSource {
    override val size: Long get() = file.length()
    override fun open(offset: Long): InputStream {
        val s = FileInputStream(file)
        s.channel.position(offset)
        return s
    }
}

class ByteArraySource(val bytes: ByteArray) : ByteSource {
    override val size: Long get() = bytes.size.toLong()
    override fun open(offset: Long): InputStream =
        java.io.ByteArrayInputStream(bytes, offset.toInt(), bytes.size - offset.toInt())
}

/** Skip exactly [n] bytes (InputStream.skip may skip less). */
fun InputStream.skipFully(n: Long) {
    var left = n
    val buf = ByteArray(64 * 1024)
    while (left > 0) {
        val s = skip(left)
        if (s > 0) { left -= s; continue }
        val r = read(buf, 0, minOf(buf.size.toLong(), left).toInt())
        if (r < 0) throw java.io.EOFException("eof while skipping, $left left")
        left -= r
    }
}

/** Streaming SHA-256 with a 1 MiB buffer. */
object Hashing {
    const val BUF = 1 shl 20

    fun sha256(src: ByteSource, progress: (done: Long, total: Long) -> Unit = { _, _ -> }): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(BUF)
        var done = 0L
        src.open(0).use { input ->
            while (true) {
                val r = input.read(buf)
                if (r < 0) break
                md.update(buf, 0, r)
                done += r
                progress(done, src.size)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
