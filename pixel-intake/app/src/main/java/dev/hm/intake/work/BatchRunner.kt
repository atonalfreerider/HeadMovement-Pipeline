package dev.hm.intake.work

import android.content.Context
import dev.hm.intake.auth.TokenStore
import dev.hm.intake.data.Store
import dev.hm.intake.media.Hasher
import dev.hm.intake.model.BatchState
import dev.hm.intake.model.FileUpload
import dev.hm.intake.net.IntakeClient
import dev.hm.intake.net.Uploader
import dev.hm.intake.net.Wire

/** Glue between the Store and the pure [Uploader]: hashes, builds the request, persists progress. */
class BatchRunner(private val ctx: Context, private val store: Store = Store.get(ctx)) {

    fun client(): IntakeClient {
        val ts = TokenStore(ctx)
        return IntakeClient(store.value.settings.intakeUrl, { ts.load() })
    }

    fun run(batchId: String, isCancelled: () -> Boolean, onProgress: (done: Long, total: Long, label: String) -> Unit) {
        val batch = store.value.batches[batchId] ?: error("unknown batch $batchId")
        val clips = batch.clipIds.mapNotNull { store.value.clips[it] }
        require(clips.size == batch.clipIds.size) { "a clip of this batch is gone from the inbox" }
        store.updateBatch(batchId) { it.copy(state = if (it.state == BatchState.DRAFT) BatchState.UPLOADING else it.state, lastError = null) }

        // 1) hash anything not hashed yet (resumable: hashes persist per clip)
        val total = clips.sumOf { it.size }
        var hashedBefore = 0L
        for (c in clips) {
            if (isCancelled()) throw Uploader.Cancelled()
            if (store.value.clips[c.id]?.sha256 == null) {
                val sha = Hasher.sha256(ctx, c) { d, _ -> onProgress(hashedBefore + d, total, "hashing ${c.displayName}") }
                store.updateClip(c.id) { it.copy(sha256 = sha) }
            }
            hashedBefore += c.size
        }
        val fresh = batch.clipIds.map { store.value.clips.getValue(it) }
        val files = fresh.map { Uploader.UploadFile(Wire.fileSpec(it, it.sha256!!), Hasher.source(ctx, it)) }
        val sizes = fresh.associate { it.id to it.size }
        val sent = HashMap<String, Long>()

        val listener = object : Uploader.Listener {
            override fun onProgress(fileId: String, received: Long, size: Long, done: Boolean, verified: Boolean) {
                sent[fileId] = received
                store.putUpload(batchId, FileUpload(fileId, received, size, done, verified))
                onProgress(sent.values.sum(), total, "uploading")
            }
            override fun onFileFailed(fileId: String, reason: String) {
                val u = store.value.upload(batchId, fileId) ?: FileUpload(fileId, size = sizes[fileId] ?: 0)
                store.putUpload(batchId, u.copy(failed = reason))
            }
            override fun onCompleted(c: IntakeClient.Completed) {
                store.updateBatch(batchId) { it.copy(state = BatchState.COMPLETE, serverWarnings = c.warnings) }
            }
            override fun onSubmitted(s: IntakeClient.Submitted) {
                store.updateBatch(batchId) {
                    it.copy(state = BatchState.SUBMITTED, take = s.take, jobId = s.jobId, serverWarnings = it.serverWarnings + s.warnings)
                }
            }
        }
        val form = store.value.batches.getValue(batchId).form
        Uploader(client(), listener, isCancelled = isCancelled)
            .run(batchId, batch.label, store.value.settings.deviceName, files, Wire.submitBody(form))
    }
}
