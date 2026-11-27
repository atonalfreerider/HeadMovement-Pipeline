package dev.hm.intake.cloud

import dev.hm.intake.net.ByteSource
import org.w3c.dom.Element
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.security.MessageDigest
import javax.xml.parsers.DocumentBuilderFactory

/** PHONE_CLOUD_JOBS.md §9.1: the hm-farm volume over the Runpod S3 API. */
object Volume {
    const val ENDPOINT = "https://s3api-eu-ro-1.runpod.io"
    const val BUCKET = "8ncxy247rb"
    const val VOLUME_ID = "8ncxy247rb"
    const val REGION = "EU-RO-1"
    const val DATA_CENTER = "EU-RO-1"
    const val SERVICE = "s3"
    const val MOUNT = "/hmvol"
    val JOB_ID_RE = Regex("^j\\d{8}-\\d{6}-[0-9a-f]{4}$")

    fun jobPrefix(jobId: String): String {
        require(JOB_ID_RE.matches(jobId)) { "bad job id" }
        return "hm/jobs/$jobId/"
    }
}

data class S3Creds(val accessKey: String, val secretKey: String) {
    override fun toString() = "S3Creds(${CloudKeys.last4(accessKey)})"
}

/**
 * The phone's S3 prefix guard (§9.1, §6.7). Writes and deletes only under `hm/jobs/<job_id>/`; reads (GET, HEAD, LIST)
 * only under `hm/cloudjob/`, `hm/jobs/` and `hm/shelf/`. Anything else throws before a byte leaves the phone.
 */
object S3Guard {
    val READ_PREFIXES = listOf("hm/cloudjob/", "hm/jobs/", "hm/shelf/")
    private val WRITE_RE = Regex("^hm/jobs/(j\\d{8}-\\d{6}-[0-9a-f]{4})/[^/].*$")

    class Denied(what: String) : CloudException("S3 guard: $what")

    private fun clean(key: String) {
        if (key.isEmpty() || key.startsWith("/") || key.contains("//") || key.contains('\\') ||
            key.split('/').any { it == "." || it == ".." } || key.any { it < ' ' }) throw Denied("bad key '$key'")
    }

    fun checkRead(key: String) {
        clean(key)
        if (READ_PREFIXES.none { key.startsWith(it) }) throw Denied("read outside hm/cloudjob, hm/jobs, hm/shelf: '$key'")
    }

    fun checkWrite(key: String) {
        clean(key)
        if (!WRITE_RE.matches(key)) throw Denied("write outside hm/jobs/<job_id>/: '$key'")
    }

    fun checkDelete(key: String) {
        clean(key)
        if (!WRITE_RE.matches(key)) throw Denied("delete outside hm/jobs/<job_id>/: '$key'")
    }
}

class S3Error(val status: Int, val code: String, msg: String) : CloudException("S3 $status $code: $msg") {
    val retryable: Boolean get() = status == 500 || status == 502 || status == 503 || status == 504 || code == "SlowDown"
}

data class S3Object(val key: String, val size: Long, val etag: String?, val lastModified: String?)
data class S3Listing(val objects: List<S3Object>, val prefixes: List<String>)
data class S3Part(val number: Int, val etag: String, val size: Long)

/** Persisted between runs so a multipart upload resumes (the job record keeps it). */
data class MultipartState(val key: String, val uploadId: String, val partSize: Long, val size: Long, val etags: Map<Int, String> = emptyMap())

/**
 * S3 client on HttpURLConnection with SigV4 header auth, path-style (`<base>/<bucket>/<key>`), real per-part payload
 * SHA-256, ~10 retries with backoff on 5xx/timeouts, and [S3Guard] on every call.
 */
class S3Client(
    private val creds: () -> S3Creds,
    baseUrl: String = Volume.ENDPOINT,
    private val bucket: String = Volume.BUCKET,
    private val region: String = Volume.REGION,
    private val clock: () -> Long = System::currentTimeMillis,
    private val sleeper: (Long) -> Unit = { Thread.sleep(it) },
    private val maxTries: Int = 10,
    private val connectTimeoutMs: Int = 15_000,
    private val readTimeoutMs: Int = 120_000,
) {
    val base: String = baseUrl.trimEnd('/')

    class Resp(val status: Int, val headers: Map<String, String>, val body: ByteArray) {
        fun header(n: String) = headers[n.lowercase()]
        fun text() = String(body, Charsets.UTF_8)
    }

    /** A request body: [len] bytes from [open] whose SHA-256 is [sha256]. */
    class Body(val len: Long, val sha256: String, val contentType: String? = null, val open: () -> InputStream) {
        companion object {
            fun of(b: ByteArray, contentType: String? = null) = Body(b.size.toLong(), SigV4.sha256Hex(b), contentType) { ByteArrayInputStream(b) }
        }
    }

    private fun encodeKey(key: String) = "/" + SigV4.uriEncode(bucket, false) + if (key.isEmpty()) "" else "/" + SigV4.uriEncode(key, true)

    /** One signed HTTP exchange; no retry. [sink] receives a 2xx body stream instead of buffering it. */
    private fun exchange(
        method: String, key: String, query: List<Pair<String, String>>, body: Body?, extra: Map<String, String>,
        sink: ((InputStream, Resp) -> Unit)? = null,
    ): Resp {
        val path = encodeKey(key)
        val qs = SigV4.canonicalQuery(query)
        val url = URL(base + path + if (qs.isEmpty()) "" else "?$qs")
        val hostHeader = if (url.port == -1 || url.port == url.defaultPort) url.host else "${url.host}:${url.port}"
        val payload = body?.sha256 ?: SigV4.EMPTY_SHA256
        val amz = SigV4.amzDate(clock())
        val toSign = LinkedHashMap<String, String>()
        toSign["host"] = hostHeader
        toSign["x-amz-content-sha256"] = payload
        toSign["x-amz-date"] = amz
        body?.contentType?.let { toSign["content-type"] = it }
        extra.forEach { (k, v) -> toSign[k.lowercase()] = v }
        val c = creds()
        val signed = SigV4.sign(method, path, query, toSign, payload, c.accessKey, c.secretKey, region, Volume.SERVICE, amz)
        val conn = url.openConnection() as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.instanceFollowRedirects = false
            conn.useCaches = false
            toSign.forEach { (k, v) -> if (k != "host") conn.setRequestProperty(k, v) }
            conn.setRequestProperty("Authorization", signed.authorization)
            conn.setRequestProperty("User-Agent", "classcap")
            if (body != null || method == "POST" || method == "PUT") {
                conn.doOutput = true
                conn.setFixedLengthStreamingMode(body?.len ?: 0L)
                conn.outputStream.use { out ->
                    body?.open?.invoke()?.use { inp ->
                        val buf = ByteArray(256 * 1024)
                        var left = body.len
                        while (left > 0) {
                            val r = inp.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
                            if (r < 0) throw IOException("source ended early")
                            out.write(buf, 0, r); left -= r
                        }
                    }
                }
            }
            val status = conn.responseCode
            val hdrs = conn.headerFields.filterKeys { it != null }.mapKeys { it.key.lowercase() }.mapValues { it.value.firstOrNull() ?: "" }
            if (status in 200..299 && sink != null) {
                val r = Resp(status, hdrs, ByteArray(0))
                conn.inputStream.use { sink(it, r) }
                return r
            }
            val stream = if (status >= 400) conn.errorStream else if (method == "HEAD") null else conn.inputStream
            val bytes = stream?.use { it.readBytes() } ?: ByteArray(0)
            return Resp(status, hdrs, bytes)
        } finally {
            conn.disconnect()
        }
    }

    private fun backoff(attempt: Int): Long = minOf(30_000L, 500L shl minOf(attempt, 6))

    /** [exchange] with retries on IOExceptions and retryable statuses; non-2xx (except [okStatuses]) becomes [S3Error]. */
    private fun call(
        method: String, key: String, query: List<Pair<String, String>> = emptyList(), body: Body? = null,
        extra: Map<String, String> = emptyMap(), okStatuses: Set<Int> = emptySet(), sink: ((InputStream, Resp) -> Unit)? = null,
    ): Resp {
        var last: Exception? = null
        for (attempt in 0 until maxTries) {
            try {
                val r = exchange(method, key, query, body, extra, sink)
                if (r.status in 200..299 || r.status in okStatuses) return r
                val err = errorOf(r)
                if (!err.retryable) throw err
                last = err
            } catch (e: S3Error) {
                throw e
            } catch (e: S3Guard.Denied) {
                throw e
            } catch (e: IOException) {
                last = e
            }
            if (attempt < maxTries - 1) sleeper(backoff(attempt))
        }
        throw when (val l = last) {
            is S3Error -> l
            is SocketTimeoutException -> CloudException("S3 timeout after $maxTries tries")
            else -> CloudException("S3 unreachable after $maxTries tries: ${l?.let { Redact.describe(it) }}")
        }
    }

    private fun errorOf(r: Resp): S3Error {
        var code = "http_${r.status}"
        var msg = ""
        if (r.body.isNotEmpty()) runCatching {
            val d = xml(r.body)
            code = text(d, "Code") ?: code
            msg = text(d, "Message") ?: ""
        }
        if (r.status == 404 && code.startsWith("http_")) code = "NoSuchKey"
        if (msg.isEmpty()) msg = when (code) {
            "SignatureDoesNotMatch" -> "signature rejected: re-enter the S3 secret"
            "InvalidAccessKeyId" -> "access key unknown: re-enter the S3 access key"
            "RequestTimeTooSkewed" -> "the phone's clock is off"
            else -> "request failed"
        }
        return S3Error(r.status, code, msg)
    }

    // --------------------------------------------------------------------------------------------- simple objects

    fun putObject(key: String, data: ByteArray, contentType: String = "application/octet-stream"): String? {
        S3Guard.checkWrite(key)
        return call("PUT", key, body = Body.of(data, contentType)).header("etag")
    }

    fun putObject(key: String, src: ByteSource, onProgress: (Long, Long) -> Unit = { _, _ -> }): String? {
        S3Guard.checkWrite(key)
        val sha = hashRange(src, 0, src.size)
        return call("PUT", key, body = Body(src.size, sha) { counting(src.open(0), 0, src.size, onProgress) }).header("etag")
    }

    fun putJson(key: String, json: String) = putObject(key, json.toByteArray(Charsets.UTF_8), "application/json")

    /** null when the object does not exist. */
    fun headObject(key: String): S3Object? {
        S3Guard.checkRead(key)
        val r = call("HEAD", key, okStatuses = setOf(404))
        if (r.status == 404) return null
        return S3Object(key, r.header("content-length")?.toLongOrNull() ?: -1, r.header("etag"), r.header("last-modified"))
    }

    /** Whole object in memory (small JSON files); null on 404. */
    fun getObject(key: String, range: LongRange? = null): ByteArray? {
        S3Guard.checkRead(key)
        val extra = if (range != null) mapOf("range" to "bytes=${range.first}-${range.last}") else emptyMap()
        val r = call("GET", key, extra = extra, okStatuses = setOf(404))
        return if (r.status == 404) null else r.body
    }

    fun getText(key: String): String? = getObject(key)?.toString(Charsets.UTF_8)

    /**
     * Downloads [key] into [dest], resuming from dest's current length with `Range: bytes=<len>-`. Returns the final
     * size. A 416 at a complete length counts as done.
     */
    fun getToFile(key: String, dest: File, expectedSize: Long? = null, onProgress: (Long, Long) -> Unit = { _, _ -> }): Long {
        S3Guard.checkRead(key)
        var lastErr: Exception? = null
        for (attempt in 0 until maxTries) {
            val have = if (dest.exists()) dest.length() else 0L
            if (expectedSize != null && have == expectedSize && have > 0) return have
            if (expectedSize != null && have > expectedSize) { dest.delete(); continue }
            try {
                val extra = if (have > 0) mapOf("range" to "bytes=$have-") else emptyMap()
                val r = exchange("GET", key, emptyList(), null, extra) { inp, resp ->
                    val append = resp.status == 206
                    val total = expectedSize ?: resp.header("content-range")?.substringAfter('/')?.toLongOrNull()
                        ?: ((resp.header("content-length")?.toLongOrNull() ?: 0L) + if (append) have else 0L)
                    RandomAccessFile(dest, "rw").use { raf ->
                        if (!append) raf.setLength(0)
                        raf.seek(if (append) have else 0L)
                        var pos = if (append) have else 0L
                        val buf = ByteArray(256 * 1024)
                        while (true) {
                            val n = inp.read(buf)
                            if (n < 0) break
                            raf.write(buf, 0, n); pos += n
                            onProgress(pos, total)
                        }
                    }
                }
                when {
                    r.status in 200..299 -> {
                        val len = dest.length()
                        if (expectedSize == null || len == expectedSize) return len
                        lastErr = IOException("short read $len of $expectedSize")
                    }
                    r.status == 416 -> {
                        val size = r.header("content-range")?.substringAfter('/')?.toLongOrNull()
                        if (size != null && size == have) return have
                        dest.delete()
                        lastErr = errorOf(r)
                    }
                    else -> {
                        val e = errorOf(r)
                        if (!e.retryable) throw e
                        lastErr = e
                    }
                }
            } catch (e: S3Error) {
                throw e
            } catch (e: IOException) {
                lastErr = e
            }
            if (attempt < maxTries - 1) sleeper(backoff(attempt))
        }
        throw CloudException("S3 download of $key failed: ${lastErr?.let { Redact.describe(it) }}")
    }

    fun deleteObject(key: String) {
        S3Guard.checkDelete(key)
        call("DELETE", key, okStatuses = setOf(404))
    }

    /** ListObjectsV2, following continuation tokens. */
    fun list(prefix: String, delimiter: String? = null, maxKeys: Int = 1000): S3Listing {
        S3Guard.checkRead(prefix)
        val objs = ArrayList<S3Object>()
        val prefixes = ArrayList<String>()
        var token: String? = null
        var pages = 0
        do {
            val q = arrayListOf("list-type" to "2", "prefix" to prefix, "max-keys" to maxKeys.toString())
            delimiter?.let { q += "delimiter" to it }
            token?.let { q += "continuation-token" to it }
            val d = xml(call("GET", "", q).body)
            for (c in children(d, "Contents")) {
                val k = text(c, "Key") ?: continue
                objs += S3Object(k, text(c, "Size")?.toLongOrNull() ?: 0, text(c, "ETag"), text(c, "LastModified"))
            }
            for (p in children(d, "CommonPrefixes")) text(p, "Prefix")?.let { prefixes += it }
            token = if (text(d, "IsTruncated") == "true") text(d, "NextContinuationToken") else null
            pages++
        } while (token != null && pages < 1000)
        return S3Listing(objs, prefixes)
    }

    // --------------------------------------------------------------------------------------------- multipart

    fun createMultipart(key: String, contentType: String = "application/octet-stream"): String {
        S3Guard.checkWrite(key)
        val d = xml(call("POST", key, listOf("uploads" to ""), extra = mapOf("content-type" to contentType)).body)
        return text(d, "UploadId") ?: throw CloudException("S3 create multipart: no UploadId")
    }

    fun uploadPart(key: String, uploadId: String, n: Int, src: ByteSource, offset: Long, len: Long, sha256: String,
                   onBytes: (Long) -> Unit = {}): String {
        S3Guard.checkWrite(key)
        val r = call("PUT", key, listOf("partNumber" to n.toString(), "uploadId" to uploadId),
            body = Body(len, sha256) { counting(src.open(offset), 0, len) { d, _ -> onBytes(d) } })
        return r.header("etag") ?: throw CloudException("S3 upload part $n: no ETag")
    }

    /** null when the upload id is gone (completed or aborted). */
    fun listParts(key: String, uploadId: String): List<S3Part>? {
        S3Guard.checkWrite(key)
        val out = ArrayList<S3Part>()
        var marker: String? = null
        var pages = 0
        do {
            val q = arrayListOf("uploadId" to uploadId)
            marker?.let { q += "part-number-marker" to it }
            val r = call("GET", key, q, okStatuses = setOf(404))
            if (r.status == 404) return null
            val d = xml(r.body)
            for (p in children(d, "Part")) {
                val n = text(p, "PartNumber")?.toIntOrNull() ?: continue
                out += S3Part(n, text(p, "ETag") ?: "", text(p, "Size")?.toLongOrNull() ?: -1)
            }
            marker = if (text(d, "IsTruncated") == "true") text(d, "NextPartNumberMarker") else null
            pages++
        } while (marker != null && pages < 100)
        return out.sortedBy { it.number }
    }

    fun completeMultipart(key: String, uploadId: String, parts: List<Pair<Int, String>>) {
        S3Guard.checkWrite(key)
        val body = buildString {
            append("<CompleteMultipartUpload>")
            parts.sortedBy { it.first }.forEach { (n, e) ->
                val q = if (e.startsWith("\"")) e else "\"$e\""
                append("<Part><PartNumber>$n</PartNumber><ETag>").append(q.replace("&", "&amp;").replace("<", "&lt;")).append("</ETag></Part>")
            }
            append("</CompleteMultipartUpload>")
        }.toByteArray(Charsets.UTF_8)
        val r = call("POST", key, listOf("uploadId" to uploadId), body = Body.of(body, "application/xml"))
        // S3 may answer 200 with an <Error> body
        if (r.body.isNotEmpty() && runCatching { xml(r.body).documentElement.tagName == "Error" }.getOrDefault(false)) throw errorOf(Resp(500, r.headers, r.body))
    }

    fun abortMultipart(key: String, uploadId: String) {
        S3Guard.checkDelete(key)
        call("DELETE", key, listOf("uploadId" to uploadId), okStatuses = setOf(404))
    }

    /**
     * Uploads [src] to [key], resumable. Up to [partSize] bytes: one PutObject. Larger: multipart with [partSize]
     * parts; the upload id and ETags go to [persist] after every part, and a later call with that [state] resumes from
     * ListParts (the server's list wins). An object already there with the right size counts as done.
     */
    fun uploadResumable(
        key: String, src: ByteSource, state: MultipartState?, persist: (MultipartState?) -> Unit,
        partSize: Long = PART_SIZE, isCancelled: () -> Boolean = { false }, onProgress: (Long, Long) -> Unit = { _, _ -> },
    ) {
        S3Guard.checkWrite(key)
        val size = src.size
        headObject(key)?.let { if (it.size == size) { persist(null); onProgress(size, size); return } }
        if (size <= partSize) {
            putObject(key, src, onProgress)
            persist(null)
            return
        }
        var st = state?.takeIf { it.key == key && it.size == size && it.partSize == partSize }
        var server: Map<Int, S3Part> = emptyMap()
        if (st != null) {
            val listed = listParts(key, st.uploadId)
            if (listed == null) {
                // completed by an earlier run whose answer was lost, or aborted
                headObject(key)?.let { if (it.size == size) { persist(null); return } }
                st = null
            } else server = listed.associateBy { it.number }
        }
        if (st == null) {
            st = MultipartState(key, createMultipart(key), partSize, size)
            persist(st)
        }
        val count = ((size + partSize - 1) / partSize).toInt()
        val etags = HashMap<Int, String>()
        var done = 0L
        for (n in 1..count) {
            val off = (n - 1) * partSize
            val len = minOf(partSize, size - off)
            val have = server[n]
            if (have != null && have.size == len && have.etag.isNotEmpty()) {
                etags[n] = have.etag; done += len; onProgress(done, size); continue
            }
            if (isCancelled()) throw Cancelled()
            val sha = hashRange(src, off, len)
            val base = done
            val e = uploadPart(key, st!!.uploadId, n, src, off, len, sha) { b -> onProgress(base + b, size) }
            etags[n] = e
            done += len
            st = st.copy(etags = st.etags + (n to e))
            persist(st)
        }
        try {
            completeMultipart(key, st!!.uploadId, etags.toList())
        } catch (e: S3Error) {
            // a retried Complete after a lost answer sees NoSuchUpload: the object is there
            val h = headObject(key)
            if (h == null || h.size != size) throw e
        }
        persist(null)
        onProgress(size, size)
    }

    class Cancelled : CloudException("upload paused")

    companion object {
        const val PART_SIZE = 64L * 1024 * 1024

        fun hashRange(src: ByteSource, offset: Long, len: Long): String {
            val md = MessageDigest.getInstance("SHA-256")
            val buf = ByteArray(1 shl 20)
            src.open(offset).use { inp ->
                var left = len
                while (left > 0) {
                    val r = inp.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
                    if (r < 0) throw IOException("source ended early")
                    md.update(buf, 0, r); left -= r
                }
            }
            return SigV4.hex(md.digest())
        }

        private fun counting(inp: InputStream, start: Long, total: Long, cb: (Long, Long) -> Unit): InputStream =
            object : java.io.FilterInputStream(inp) {
                var n = start
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    val r = super.read(b, off, len)
                    if (r > 0) { n += r; cb(n, total) }
                    return r
                }
            }

        fun xml(b: ByteArray): org.w3c.dom.Document {
            val f = DocumentBuilderFactory.newInstance()
            f.isNamespaceAware = false
            runCatching { f.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            runCatching { f.isExpandEntityReferences = false }
            return f.newDocumentBuilder().parse(ByteArrayInputStream(b))
        }

        private fun children(n: org.w3c.dom.Node, tag: String): List<Element> {
            val root = (n as? org.w3c.dom.Document)?.documentElement ?: n as Element
            val out = ArrayList<Element>()
            val l = root.childNodes
            for (i in 0 until l.length) (l.item(i) as? Element)?.takeIf { it.tagName == tag }?.let { out += it }
            return out
        }

        private fun text(n: org.w3c.dom.Node, tag: String): String? {
            val root = (n as? org.w3c.dom.Document)?.documentElement ?: n as Element
            if (root.tagName == tag) return root.textContent
            val l = root.childNodes
            for (i in 0 until l.length) (l.item(i) as? Element)?.takeIf { it.tagName == tag }?.let { return it.textContent }
            return null
        }
    }
}
