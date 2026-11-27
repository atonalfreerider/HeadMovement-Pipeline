package dev.hm.intake.cloud

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.net.InetSocketAddress
import java.net.URLDecoder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * In-process S3 (path-style, one bucket) that re-derives every SigV4 signature from the raw request it received and
 * checks the payload SHA-256 against the bytes. Supports Put/Get(Range)/Head/Delete, ListObjectsV2 (paged),
 * multipart Create/UploadPart/ListParts/Complete/Abort.
 */
class FakeS3(
    val accessKey: String = "user_testaccess",
    val secretKey: String = "rps_testsecretvalue123",
    val bucket: String = Volume.BUCKET,
    val pageSize: Int = 1000,
) : AutoCloseable {
    val objects = ConcurrentHashMap<String, ByteArray>()
    class Upload(val key: String) { val parts = ConcurrentHashMap<Int, ByteArray>() }
    val uploads = ConcurrentHashMap<String, Upload>()
    val log = java.util.Collections.synchronizedList(ArrayList<String>())
    val badSignatures = AtomicInteger()
    @Volatile var fail503 = 0
    @Volatile var dropAfterPart: Int? = null       // process this part number, then answer 503 once
    @Volatile var failPartAlways: Int? = null       // simulate a dying connection on this part (answer 500 every time)
    @Volatile var lastAuthorization: String? = null
    private val ids = AtomicInteger()

    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/") { ex -> try { handle(ex) } catch (e: Exception) { e.printStackTrace(); send(ex, 500, "<Error><Code>Internal</Code></Error>") } finally { ex.close() } }
        executor = java.util.concurrent.Executors.newFixedThreadPool(4)
        start()
    }
    val baseUrl = "http://127.0.0.1:${server.address.port}"

    override fun close() { server.stop(0) }

    private fun send(ex: HttpExchange, status: Int, body: String = "", headers: Map<String, String> = emptyMap()) =
        sendBytes(ex, status, body.toByteArray(), headers)

    private fun sendBytes(ex: HttpExchange, status: Int, body: ByteArray, headers: Map<String, String> = emptyMap()) {
        headers.forEach { (k, v) -> ex.responseHeaders.add(k, v) }
        if (ex.requestMethod == "HEAD" || body.isEmpty()) {
            if (ex.requestMethod == "HEAD" && headers.containsKey("Content-Length")) ex.sendResponseHeaders(status, -1)
            else ex.sendResponseHeaders(status, -1)
        } else {
            ex.sendResponseHeaders(status, body.size.toLong())
            ex.responseBody.write(body)
        }
    }

    private fun etag(b: ByteArray) = "\"" + SigV4.sha256Hex(b).take(32) + "\""

    private fun params(raw: String?): List<Pair<String, String>> = raw?.split('&')?.filter { it.isNotEmpty() }?.map {
        val i = it.indexOf('=')
        if (i < 0) URLDecoder.decode(it, "UTF-8") to "" else URLDecoder.decode(it.substring(0, i), "UTF-8") to URLDecoder.decode(it.substring(i + 1), "UTF-8")
    } ?: emptyList()

    private fun verify(ex: HttpExchange, body: ByteArray): String? {
        val auth = ex.requestHeaders.getFirst("Authorization") ?: return "no auth"
        lastAuthorization = auth
        val m = Regex("AWS4-HMAC-SHA256 Credential=([^/]+)/(\\d{8})/([^/]+)/s3/aws4_request, SignedHeaders=([^,]+), Signature=([0-9a-f]{64})").matchEntire(auth)
            ?: return "bad auth header"
        if (m.groupValues[1] != accessKey) return "InvalidAccessKeyId"
        val signed = m.groupValues[4].split(';')
        if ("host" !in signed || "x-amz-date" !in signed || "x-amz-content-sha256" !in signed) return "missing signed headers"
        val payload = ex.requestHeaders.getFirst("x-amz-content-sha256") ?: return "no payload hash"
        if (payload != SigV4.sha256Hex(body)) return "payload hash mismatch"
        val hdrs = signed.associateWith { (ex.requestHeaders.getFirst(it) ?: return "signed header $it missing") }
        val amz = ex.requestHeaders.getFirst("x-amz-date")!!
        val s = SigV4.sign(ex.requestMethod, ex.requestURI.rawPath, params(ex.requestURI.rawQuery), hdrs, payload, accessKey, secretKey,
            m.groupValues[3], "s3", amz)
        return if (s.signature == m.groupValues[5]) null else "SignatureDoesNotMatch"
    }

    private fun handle(ex: HttpExchange) {
        val body = ex.requestBody.readBytes()
        val method = ex.requestMethod
        val q = params(ex.requestURI.rawQuery).toMap()
        log += "$method ${ex.requestURI.rawPath}${ex.requestURI.rawQuery?.let { "?$it" } ?: ""}"
        verify(ex, body)?.let { why ->
            badSignatures.incrementAndGet()
            val code = if (why == "InvalidAccessKeyId") "InvalidAccessKeyId" else "SignatureDoesNotMatch"
            return send(ex, 403, "<Error><Code>$code</Code><Message>$why</Message></Error>")
        }
        if (fail503 > 0) { fail503--; return send(ex, 503, "<Error><Code>SlowDown</Code><Message>slow</Message></Error>") }
        val path = URLDecoder.decode(ex.requestURI.rawPath.replace("+", "%2B"), "UTF-8")
        val prefix = "/$bucket"
        if (!path.startsWith(prefix)) return send(ex, 404, "<Error><Code>NoSuchBucket</Code></Error>")
        val key = path.removePrefix(prefix).removePrefix("/")
        when {
            key.isEmpty() && method == "GET" && q["list-type"] == "2" -> list(ex, q)
            method == "POST" && q.containsKey("uploads") -> {
                val id = "up" + ids.incrementAndGet()
                uploads[id] = Upload(key)
                send(ex, 200, "<InitiateMultipartUploadResult><Bucket>$bucket</Bucket><Key>$key</Key><UploadId>$id</UploadId></InitiateMultipartUploadResult>")
            }
            method == "PUT" && q.containsKey("partNumber") -> {
                val u = uploads[q["uploadId"]] ?: return send(ex, 404, "<Error><Code>NoSuchUpload</Code></Error>")
                val n = q["partNumber"]!!.toInt()
                if (failPartAlways == n) return send(ex, 500, "<Error><Code>InternalError</Code></Error>")
                u.parts[n] = body
                if (dropAfterPart == n) { dropAfterPart = null; return send(ex, 503, "<Error><Code>SlowDown</Code></Error>") }
                send(ex, 200, "", mapOf("ETag" to etag(body)))
            }
            method == "GET" && q.containsKey("uploadId") -> {
                val u = uploads[q["uploadId"]] ?: return send(ex, 404, "<Error><Code>NoSuchUpload</Code></Error>")
                val sb = StringBuilder("<ListPartsResult><IsTruncated>false</IsTruncated>")
                u.parts.toSortedMap().forEach { (n, b) -> sb.append("<Part><PartNumber>$n</PartNumber><ETag>${etag(b)}</ETag><Size>${b.size}</Size></Part>") }
                send(ex, 200, sb.append("</ListPartsResult>").toString())
            }
            method == "POST" && q.containsKey("uploadId") -> {
                val u = uploads.remove(q["uploadId"]) ?: return send(ex, 404, "<Error><Code>NoSuchUpload</Code></Error>")
                val doc = S3Client.xml(body)
                val parts = doc.getElementsByTagName("Part")
                val out = java.io.ByteArrayOutputStream()
                for (i in 0 until parts.length) {
                    val e = parts.item(i) as org.w3c.dom.Element
                    val n = e.getElementsByTagName("PartNumber").item(0).textContent.toInt()
                    val et = e.getElementsByTagName("ETag").item(0).textContent
                    val b = u.parts[n] ?: return send(ex, 400, "<Error><Code>InvalidPart</Code></Error>")
                    if (et != etag(b)) return send(ex, 400, "<Error><Code>InvalidPart</Code></Error>")
                    out.write(b)
                }
                objects[u.key] = out.toByteArray()
                send(ex, 200, "<CompleteMultipartUploadResult><Key>${u.key}</Key></CompleteMultipartUploadResult>")
            }
            method == "DELETE" && q.containsKey("uploadId") -> { uploads.remove(q["uploadId"]); send(ex, 204) }
            method == "PUT" -> { objects[key] = body; send(ex, 200, "", mapOf("ETag" to etag(body))) }
            method == "DELETE" -> { objects.remove(key); send(ex, 204) }
            method == "HEAD" -> {
                val b = objects[key] ?: return send(ex, 404)
                ex.responseHeaders.add("ETag", etag(b))
                ex.responseHeaders.add("Content-Length", b.size.toString())
                ex.sendResponseHeaders(200, -1)
            }
            method == "GET" -> {
                val b = objects[key] ?: return send(ex, 404, "<Error><Code>NoSuchKey</Code><Message>gone</Message></Error>")
                val r = ex.requestHeaders.getFirst("Range")
                if (r != null) {
                    val m = Regex("bytes=(\\d+)-(\\d*)").matchEntire(r)!!
                    val a = m.groupValues[1].toLong()
                    val e = m.groupValues[2].toLongOrNull()?.coerceAtMost(b.size - 1L) ?: (b.size - 1L)
                    if (a >= b.size) return send(ex, 416, "<Error><Code>InvalidRange</Code></Error>", mapOf("Content-Range" to "bytes */${b.size}"))
                    sendBytes(ex, 206, b.copyOfRange(a.toInt(), e.toInt() + 1), mapOf("Content-Range" to "bytes $a-$e/${b.size}"))
                } else sendBytes(ex, 200, b, mapOf("ETag" to etag(b)))
            }
            else -> send(ex, 400, "<Error><Code>Unsupported</Code></Error>")
        }
    }

    private fun list(ex: HttpExchange, q: Map<String, String>) {
        val prefix = q["prefix"] ?: ""
        val start = q["continuation-token"]?.toInt() ?: 0
        val max = minOf(pageSize, q["max-keys"]?.toInt() ?: 1000)
        val keys = objects.keys.filter { it.startsWith(prefix) }.sorted()
        val page = keys.drop(start).take(max)
        val more = start + page.size < keys.size
        val sb = StringBuilder("<ListBucketResult><Name>$bucket</Name><Prefix>$prefix</Prefix><IsTruncated>$more</IsTruncated>")
        if (more) sb.append("<NextContinuationToken>${start + page.size}</NextContinuationToken>")
        page.forEach { sb.append("<Contents><Key>$it</Key><Size>${objects[it]!!.size}</Size></Contents>") }
        send(ex, 200, sb.append("</ListBucketResult>").toString())
    }
}
