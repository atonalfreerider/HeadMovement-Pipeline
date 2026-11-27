package dev.hm.intake.net

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.net.HttpURLConnection
import java.net.InetSocketAddress
import java.net.URL

/**
 * A forwarding HTTP proxy standing in for one route (e.g. the USB/adb-reverse path) to [target]. After
 * [forwardPutsThenUnplug] chunk PUTs it forwards the next PUT, then "unplugs": that PUT's response is dropped
 * (connection closed without a response) and every later request is dropped too.
 */
class UnpluggableProxy(private val target: String, @Volatile var forwardPutsThenUnplug: Int = Int.MAX_VALUE) : AutoCloseable {
    @Volatile var unplugged = false
        private set
    private var puts = 0
    private val server: HttpServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    val baseUrl: String get() = "http://127.0.0.1:${server.address.port}"

    init {
        server.createContext("/") { ex -> synchronized(this) { handle(ex) } }
        server.start()
    }

    private fun handle(ex: HttpExchange) {
        if (unplugged) throw IllegalStateException("unplugged")   // the JDK server closes the connection
        val body = ex.requestBody.readBytes()
        val c = URL(target + ex.requestURI.toString()).openConnection() as HttpURLConnection
        c.requestMethod = ex.requestMethod
        listOf("Authorization", "Content-Range", "Content-Type", "Accept").forEach { h ->
            ex.requestHeaders.getFirst(h)?.let { c.setRequestProperty(h, it) }
        }
        if (body.isNotEmpty()) { c.doOutput = true; c.setFixedLengthStreamingMode(body.size); c.outputStream.use { it.write(body) } }
        val st = c.responseCode
        val resp = (if (st >= 400) c.errorStream else c.inputStream)?.use { it.readBytes() } ?: ByteArray(0)
        c.disconnect()
        if (ex.requestMethod == "PUT" && ++puts > forwardPutsThenUnplug) {
            unplugged = true
            throw IllegalStateException("unplugged after forwarding")   // response lost
        }
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(st, if (resp.isEmpty()) -1 else resp.size.toLong())
        if (resp.isNotEmpty()) ex.responseBody.use { it.write(resp) } else ex.close()
    }

    override fun close() = server.stop(0)
}
