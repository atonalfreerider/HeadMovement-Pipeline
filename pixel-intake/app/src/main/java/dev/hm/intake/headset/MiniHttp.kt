package dev.hm.intake.headset

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.io.RandomAccessFile
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

class HttpReq(
    val method: String, val path: String, val query: String?, val headers: Map<String, String>, val body: ByteArray,
    val remote: String,
) {
    fun header(n: String) = headers[n.lowercase()]
}

class HttpResp(
    val status: Int, val headers: Map<String, String> = emptyMap(), val body: ByteArray = ByteArray(0),
    /** Streams [length] bytes of [file] from [offset] instead of [body]. */
    val file: File? = null, val offset: Long = 0, val length: Long = 0, val headOnly: Boolean = false,
) {
    val contentLength: Long get() = if (file != null) length else body.size.toLong()
}

/**
 * A small HTTP/1.1 server for the headset routes: one thread per connection (bounded), keep-alive, socket timeouts,
 * Content-Length or chunked request bodies up to [maxBody], files streamed through a FileChannel. Works on any
 * [ServerSocket], so tests use a plain one and the phone an SSLServerSocket.
 */
class MiniHttpServer(
    private val server: ServerSocket,
    private val handler: (HttpReq) -> HttpResp,
    private val maxConnections: Int = 32,
    private val soTimeoutMs: Int = 30_000,
    private val maxBody: Int = 1 shl 20,
    private val onError: (String) -> Unit = {},
) {
    private val pool = Executors.newCachedThreadPool { r -> Thread(r, "hm-http").apply { isDaemon = true } }
    private val live = AtomicInteger()
    @Volatile private var running = false
    private var acceptThread: Thread? = null
    val port: Int get() = server.localPort

    fun start(): MiniHttpServer {
        running = true
        acceptThread = Thread({
            while (running) {
                val s = try { server.accept() } catch (e: IOException) { if (running) onError("accept: ${e.message}"); break }
                if (live.incrementAndGet() > maxConnections) { live.decrementAndGet(); runCatching { s.close() }; continue }
                pool.execute { try { serve(s) } finally { live.decrementAndGet() } }
            }
        }, "hm-http-accept").apply { isDaemon = true; start() }
        return this
    }

    fun stop() {
        running = false
        runCatching { server.close() }
        pool.shutdownNow()
    }

    private fun serve(s: Socket) {
        try {
            s.soTimeout = soTimeoutMs
            s.tcpNoDelay = true
            val inp = BufferedInputStream(s.getInputStream(), 16 * 1024)
            val out = s.getOutputStream()
            var n = 0
            while (n++ < 1000) {
                val req = try { read(inp, s) } catch (e: BadRequest) {
                    write(out, HttpResp(e.status, mapOf("Content-Type" to "application/json"), err(e.code, e.message ?: "")), false); return
                } ?: return
                val resp = try { handler(req) } catch (e: Exception) {
                    onError("handler: ${e.javaClass.simpleName}")
                    HttpResp(500, mapOf("Content-Type" to "application/json"), err("internal", "internal error"))
                }
                val keep = !"close".equals(req.header("connection"), true) && req.header("x-http10") == null
                write(out, if (req.method == "HEAD") HttpResp(resp.status, resp.headers, resp.body, resp.file, resp.offset, resp.length, headOnly = true) else resp, keep)
                if (!keep) return
            }
        } catch (_: SocketException) {
        } catch (_: IOException) {
        } finally {
            runCatching { s.close() }
        }
    }

    private class BadRequest(val status: Int, val code: String, msg: String) : Exception(msg)

    private fun readLine(inp: InputStream, limit: Int = 8192): String? {
        val b = ByteArrayOutputStream()
        var seen = 0
        while (true) {
            val c = inp.read()
            if (c < 0) return if (seen == 0) null else throw BadRequest(400, "bad_request", "eof in line")
            seen++
            if (seen > limit) throw BadRequest(431, "too_large", "line too long")
            if (c == '\n'.code) break
            if (c != '\r'.code) b.write(c)
        }
        return b.toString("ISO-8859-1")
    }

    private fun read(inp: InputStream, s: Socket): HttpReq? {
        var line = readLine(inp) ?: return null
        var blank = 0
        while (line.isEmpty()) {
            if (++blank > 16) throw BadRequest(400, "bad_request", "too many leading empty lines")
            line = readLine(inp) ?: return null
        }
        val parts = line.split(' ')
        if (parts.size != 3 || !parts[2].startsWith("HTTP/1.")) throw BadRequest(400, "bad_request", "bad request line")
        val headers = HashMap<String, String>()
        var count = 0
        while (true) {
            val h = readLine(inp) ?: throw BadRequest(400, "bad_request", "eof in headers")
            if (h.isEmpty()) break
            if (++count > 100) throw BadRequest(431, "too_large", "too many headers")
            val i = h.indexOf(':')
            if (i <= 0) throw BadRequest(400, "bad_request", "bad header")
            headers[h.substring(0, i).trim().lowercase()] = h.substring(i + 1).trim()
        }
        if (parts[2] == "HTTP/1.0" && !"keep-alive".equals(headers["connection"], true)) headers["x-http10"] = "1"
        val body: ByteArray = when {
            headers["transfer-encoding"]?.lowercase()?.contains("chunked") == true -> readChunked(inp)
            headers["content-length"] != null -> {
                val n = headers["content-length"]!!.toLongOrNull() ?: throw BadRequest(400, "bad_request", "bad content-length")
                if (n < 0 || n > maxBody) throw BadRequest(413, "too_large", "body too large")
                val b = ByteArray(n.toInt()); var off = 0
                while (off < b.size) { val r = inp.read(b, off, b.size - off); if (r < 0) throw BadRequest(400, "bad_request", "short body"); off += r }
                b
            }
            else -> ByteArray(0)
        }
        val target = parts[1]
        val q = target.indexOf('?')
        return HttpReq(parts[0].uppercase(), if (q >= 0) target.substring(0, q) else target, if (q >= 0) target.substring(q + 1) else null,
            headers, body, s.inetAddress?.hostAddress ?: "?")
    }

    private fun readChunked(inp: InputStream): ByteArray {
        val out = ByteArrayOutputStream()
        while (true) {
            val raw = (readLine(inp) ?: throw BadRequest(400, "bad_request", "eof")).substringBefore(';').trim()
            if (raw.isEmpty() || !raw.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' })
                throw BadRequest(400, "bad_request", "bad chunk")
            val szLong = raw.toLongOrNull(16) ?: throw BadRequest(413, "too_large", "body too large")
            if (szLong == 0L) {
                var trailers = 0
                while (!readLine(inp).isNullOrEmpty()) {
                    if (++trailers > 32) throw BadRequest(431, "too_large", "too many trailers")
                }
                break
            }
            if (szLong > (maxBody - out.size()).toLong()) throw BadRequest(413, "too_large", "body too large")
            val sz = szLong.toInt()
            val b = ByteArray(sz); var off = 0
            while (off < sz) { val r = inp.read(b, off, sz - off); if (r < 0) throw BadRequest(400, "bad_request", "short chunk"); off += r }
            out.write(b)
            if ((readLine(inp) ?: throw BadRequest(400, "bad_request", "eof")).isNotEmpty())
                throw BadRequest(400, "bad_request", "bad chunk terminator")
        }
        return out.toByteArray()
    }

    private fun write(out: OutputStream, r: HttpResp, keep: Boolean) {
        val sb = StringBuilder()
        sb.append("HTTP/1.1 ").append(r.status).append(' ').append(reason(r.status)).append("\r\n")
        r.headers.forEach { (k, v) -> if (!k.equals("content-length", true) && !k.equals("connection", true)) sb.append(k).append(": ").append(v).append("\r\n") }
        sb.append("Content-Length: ").append(r.contentLength).append("\r\n")
        sb.append("Connection: ").append(if (keep) "keep-alive" else "close").append("\r\n\r\n")
        out.write(sb.toString().toByteArray(Charsets.ISO_8859_1))
        if (!r.headOnly) {
            if (r.file != null) {
                RandomAccessFile(r.file, "r").use { raf ->
                    val ch = raf.channel
                    ch.position(r.offset)
                    val buf = ByteBuffer.allocate(256 * 1024)
                    var left = r.length
                    while (left > 0) {
                        buf.clear(); if (left < buf.capacity()) buf.limit(left.toInt())
                        val n = ch.read(buf)
                        if (n < 0) throw IOException("file truncated while streaming")
                        out.write(buf.array(), 0, n); left -= n
                    }
                }
            } else out.write(r.body)
        }
        out.flush()
    }

    companion object {
        fun err(code: String, message: String): ByteArray =
            org.json.JSONObject().put("error", org.json.JSONObject().put("code", code).put("message", message)).toString().toByteArray()

        fun reason(s: Int) = when (s) {
            200 -> "OK"; 204 -> "No Content"; 206 -> "Partial Content"; 400 -> "Bad Request"; 401 -> "Unauthorized"
            403 -> "Forbidden"; 404 -> "Not Found"; 405 -> "Method Not Allowed"; 410 -> "Gone"; 413 -> "Payload Too Large"
            416 -> "Range Not Satisfiable"; 422 -> "Unprocessable Entity"; 429 -> "Too Many Requests"; 431 -> "Request Header Fields Too Large"
            else -> if (s >= 500) "Server Error" else "Status"
        }
    }
}
