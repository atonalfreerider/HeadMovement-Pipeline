package dev.hm.intake.net

import org.json.JSONObject
import java.io.InputStream
import kotlin.random.Random

/**
 * Resumable chunked upload of one batch, then complete + submit. No Android types: the worker supplies
 * [ByteSource]s and a [Listener] that persists progress.
 *
 * - The server is the source of truth for each file's offset (`GET .../files/<f>` before each file).
 * - 409 offset_mismatch: jump to the server's `received` and continue.
 * - 422 sha256_mismatch: re-hash locally once, restart the file from 0; the second mismatch fails the file.
 * - Transient errors (offline, 429, 5xx except 507): exponential backoff 2 s .. 5 min with jitter; after
 *   [maxConsecutiveFailures] in a row, throw [GaveUp] (state stays resumable).
 * - 401 / 507 / other 4xx are surfaced immediately.
 * - Route switch ([reroute], e.g. USB cable pulled -> Tailscale): on an offline error the uploader asks [reroute] for a
 *   client on another route. If it gets one, an interrupted chunk PUT is not blindly resent: the file's offset is re-read
 *   from the server (GET status) on the new route and the upload resumes there.
 */
class Uploader(
    client: IntakeClient,
    private val listener: Listener = Listener.NONE,
    private val sleeper: (Long) -> Unit = { Thread.sleep(it) },
    private val random: Random = Random.Default,
    private val maxConsecutiveFailures: Int = 8,
    private val hasher: (ByteSource) -> String = { Hashing.sha256(it) },
    private val isCancelled: () -> Boolean = { false },
    private val reroute: ((IntakeClient) -> IntakeClient?)? = null,
) {
    /** The client in use; replaced when [reroute] finds another route. */
    var client: IntakeClient = client
        private set

    class UploadFile(val spec: IntakeClient.FileSpec, val source: ByteSource)

    interface Listener {
        fun onCreated(batch: IntakeClient.CreatedBatch) {}
        fun onProgress(fileId: String, received: Long, size: Long, done: Boolean, verified: Boolean) {}
        fun onFileFailed(fileId: String, reason: String) {}
        fun onRetry(attempt: Int, delayMs: Long, error: Throwable) {}
        fun onCompleted(c: IntakeClient.Completed) {}
        fun onSubmitted(s: IntakeClient.Submitted) {}
        fun onRouteChanged(baseUrl: String) {}

        companion object { val NONE = object : Listener {} }
    }

    class GaveUp(cause: Throwable) : Exception("gave up after repeated failures: ${cause.message}", cause)
    class FileFailed(val fileId: String, reason: String) : Exception("file $fileId failed: $reason")
    class Cancelled : Exception("cancelled")
    /** Internal: the route changed during an operation that must not be blindly repeated (a chunk PUT). */
    private class RouteSwitched : Exception("route switched")

    data class Result(val completed: IntakeClient.Completed, val submitted: IntakeClient.Submitted?)

    private var failures = 0

    fun backoffMs(attempt: Int): Long {
        val base = (2_000.0 * Math.pow(2.0, (attempt - 1).coerceAtLeast(0).toDouble())).coerceAtMost(300_000.0)
        val jitter = 0.75 + random.nextDouble() * 0.5
        return (base * jitter).toLong().coerceIn(1_000L, 300_000L)
    }

    /**
     * Run [op] with retry for transient failures. When the PC is unreachable and [reroute] finds another route, the
     * client is swapped and [op] runs again at once, unless [throwOnSwitch] (then [RouteSwitched] is thrown).
     */
    fun <T> retrying(op: () -> T): T = retrying(false, op)

    private fun <T> retrying(throwOnSwitch: Boolean, op: () -> T): T {
        while (true) {
            if (isCancelled()) throw Cancelled()
            try {
                val r = op()
                failures = 0
                return r
            } catch (e: Throwable) {
                if (e is RouteSwitched) throw e
                if (!isTransient(e)) throw e
                failures++
                if (failures >= maxConsecutiveFailures) throw GaveUp(e)
                if (isUnreachable(e) && switchRoute()) {
                    if (throwOnSwitch) throw RouteSwitched()
                    continue
                }
                val d = backoffMs(failures)
                listener.onRetry(failures, d, e)
                sleeper(d)
            }
        }
    }

    private fun isUnreachable(e: Throwable) = e is IntakeError.Offline || e is java.io.IOException

    /** True when [reroute] gave a client on a different base URL. */
    private fun switchRoute(): Boolean {
        val r = reroute ?: return false
        val next = runCatching { r(client) }.getOrNull() ?: return false
        if (next.base == client.base) return false
        client = next
        listener.onRouteChanged(next.base)
        return true
    }

    private fun isTransient(e: Throwable) =
        e is IntakeError.Offline || (e is IntakeError.ServerError && e.retryable) || e is java.io.IOException

    fun run(
        batchId: String, label: String, device: String, files: List<UploadFile>, submitBody: JSONObject?,
    ): Result {
        val created = retrying { client.createBatch(batchId, label, device, files.map { it.spec }) }
        listener.onCreated(created)
        val chunk = created.chunkBytes.takeIf { it > 0 } ?: IntakeClient.DEFAULT_CHUNK
        for (f in files) uploadFile(batchId, f, chunk)
        val completed = retrying { client.complete(batchId) }
        listener.onCompleted(completed)
        val submitted = submitBody?.let { b -> retrying { client.submit(batchId, b) } }
        submitted?.let { listener.onSubmitted(it) }
        return Result(completed, submitted)
    }

    fun uploadFile(batchId: String, f: UploadFile, chunkBytes: Int) {
        val fileId = f.spec.fileId
        val size = f.spec.size
        var mismatches = 0
        var st = retrying { client.fileStatus(batchId, fileId) }
        listener.onProgress(fileId, st.received, size, st.done, st.verified)
        if (st.done && st.verified) return
        var offset = st.received
        val buf = ByteArray(chunkBytes)
        var stream: InputStream? = null
        var streamPos = -1L
        try {
            while (true) {
                if (isCancelled()) throw Cancelled()
                if (offset >= size) {
                    // Everything sent but not verified: ask the server again.
                    st = retrying { client.fileStatus(batchId, fileId) }
                    if (st.done && st.verified) return
                    if (st.received >= size) throw FileFailed(fileId, "server has all bytes but did not verify")
                    offset = st.received
                    continue
                }
                if (stream == null || streamPos != offset) {
                    stream?.close()
                    stream = f.source.open(offset)
                    streamPos = offset
                }
                val want = minOf(chunkBytes.toLong(), size - offset).toInt()
                val got = readFully(stream, buf, want)
                if (got != want) throw FileFailed(fileId, "local file shorter than declared size")
                streamPos += got
                try {
                    val r = retrying(throwOnSwitch = true) { client.putChunk(batchId, fileId, offset, size, buf, got) }
                    offset = r.received
                    listener.onProgress(fileId, r.received, size, r.done, r.verified)
                    if (r.done && r.verified) return
                } catch (e: RouteSwitched) {
                    // The PUT may or may not have landed: ask the server (on the new route) where to continue.
                    val now = retrying { client.fileStatus(batchId, fileId) }
                    listener.onProgress(fileId, now.received, size, now.done, now.verified)
                    if (now.done && now.verified) return
                    offset = now.received
                } catch (e: IntakeError.Conflict) {
                    val rec = e.received ?: retrying { client.fileStatus(batchId, fileId) }.received
                    offset = rec
                    listener.onProgress(fileId, rec, size, false, false)
                } catch (e: IntakeError.RangeError) {
                    offset = retrying { client.fileStatus(batchId, fileId) }.received
                } catch (e: IntakeError.ShaMismatch) {
                    mismatches++
                    if (mismatches >= 2) {
                        listener.onFileFailed(fileId, "sha256 mismatch twice")
                        throw FileFailed(fileId, "sha256 mismatch twice")
                    }
                    val local = hasher(f.source)
                    if (!local.equals(f.spec.sha256, ignoreCase = true)) {
                        listener.onFileFailed(fileId, "local file changed since the batch was created")
                        throw FileFailed(fileId, "local file changed since the batch was created")
                    }
                    offset = 0
                    listener.onProgress(fileId, 0, size, false, false)
                }
            }
        } finally {
            stream?.close()
        }
    }

    private fun readFully(s: InputStream, buf: ByteArray, n: Int): Int {
        var off = 0
        while (off < n) {
            val r = s.read(buf, off, n - off)
            if (r < 0) break
            off += r
        }
        return off
    }
}
