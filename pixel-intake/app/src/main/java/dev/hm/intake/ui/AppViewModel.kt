package dev.hm.intake.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.hm.intake.auth.Pairing
import dev.hm.intake.auth.TokenStore
import dev.hm.intake.data.Store
import dev.hm.intake.logic.FormRules
import dev.hm.intake.logic.Grouping
import dev.hm.intake.media.MediaScanner
import dev.hm.intake.media.ShareIntake
import dev.hm.intake.model.Batch
import dev.hm.intake.model.BatchState
import dev.hm.intake.model.Clip
import dev.hm.intake.model.ReceivedVia
import dev.hm.intake.model.TakeForm
import dev.hm.intake.net.IntakeClient
import dev.hm.intake.net.IntakeError
import dev.hm.intake.work.ReceiveReminderWorker
import dev.hm.intake.work.UploadWorker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.time.LocalDate
import java.util.UUID

class AppViewModel(app: Application) : AndroidViewModel(app) {
    val store = Store.get(app)
    val state = store.state
    private val tokens = TokenStore(app)
    val scanner = MediaScanner(app, store)
    private val share = ShareIntake(app, store)

    /** null = unknown, true = reachable, false = PC offline. */
    val online = MutableStateFlow<Boolean?>(null)
    val pairStatus = MutableStateFlow(if (tokens.isPaired) "paired (not checked)" else "not paired")
    val message = MutableStateFlow<String?>(null)
    val busy = MutableStateFlow<String?>(null)
    val access = MutableStateFlow(MediaScanner.Access.NONE)
    val receiveUntilMs = MutableStateFlow(0L)
    val selectedBatch = MutableStateFlow<String?>(null)
    /** A pairing that arrived by deep link and waits for the user to confirm it (null = none). */
    val pendingPair = MutableStateFlow<PendingPair?>(null)

    data class PendingPair(val link: String, val host: String, val device: String, val replaces: String?)

    private val _groups = MutableStateFlow<List<List<String>>>(emptyList())
    val groups: StateFlow<List<List<String>>> = _groups

    fun client() = IntakeClient(state.value.settings.intakeUrl, { tokens.load() })

    fun say(m: String) { message.value = m }

    // inbox -------------------------------------------------------------------------------------

    fun rescan() = viewModelScope.launch(Dispatchers.IO) {
        access.value = scanner.access()
        val n = runCatching { scanner.scan() }.getOrElse { say("scan failed: ${it.message}"); 0 }
        if (n > 0) say("$n new video(s)")
    }

    fun importUris(uris: List<Uri>, via: ReceivedVia) {
        if (uris.isEmpty()) return
        viewModelScope.launch(Dispatchers.IO) {
            busy.value = "copying ${uris.size} video(s)"
            val r = share.import(uris, via) { busy.value = it }
            busy.value = null
            say(buildString {
                append("${r.added} added")
                if (r.errors.isNotEmpty()) append("; " + r.errors.joinToString("; "))
            })
        }
    }

    fun startReceiveMode() {
        receiveUntilMs.value = System.currentTimeMillis() + 10 * 60_000
        ReceiveReminderWorker.schedule(getApplication(), 9 * 60_000L)
    }

    fun removeClip(id: String) = viewModelScope.launch(Dispatchers.IO) {
        val c = store.value.clips[id] ?: return@launch
        if (store.value.batches.values.any { id in it.clipIds && it.state != BatchState.DRAFT }) {
            say("clip is part of a sent batch"); return@launch
        }
        c.localCopy?.let { File(it).delete() }
        store.update { s -> s.copy(clips = s.clips - id, excluded = s.excluded - id) }
    }

    // takes -------------------------------------------------------------------------------------

    fun inboxClips(): List<Clip> {
        val s = store.value
        val used = s.batches.values.filter { it.state != BatchState.DRAFT }.flatMap { it.clipIds }.toSet()
        return s.clips.values.filter { it.id !in used && it.id !in s.excluded }
    }

    fun regroup() {
        _groups.value = Grouping.group(inboxClips(), state.value.settings.gapMin).map { g -> g.map { it.id } }
    }

    fun merge(i: Int, j: Int) { _groups.value = Grouping.merge(_groups.value, i, j) }
    fun split(g: Int, at: Int) { _groups.value = Grouping.split(_groups.value, g, at) }
    fun reorder(g: Int, from: Int, to: Int) {
        if (to !in _groups.value[g].indices) return
        _groups.value = Grouping.reorder(_groups.value, g, from, to)
    }
    fun moveToNext(g: Int, idx: Int) {
        val gs = _groups.value
        _groups.value = if (g + 1 < gs.size) Grouping.move(gs, g, idx, g + 1, 0)
        else Grouping.move(gs + listOf(emptyList()), g, idx, gs.size, 0)
    }
    fun exclude(g: Int, idx: Int) {
        val id = _groups.value[g][idx]
        _groups.value = Grouping.exclude(_groups.value, g, idx)
        store.update { it.copy(excluded = it.excluded + id) }
    }
    fun restoreExcluded() { store.update { it.copy(excluded = emptySet()) }; regroup() }

    // batches -----------------------------------------------------------------------------------

    fun newBatch(clipIds: List<String>): String {
        val s = store.value
        val ordered = clipIds.mapNotNull { s.clips[it] }.let { Grouping.sortWithin(it) }.map { it.id }
        val takes = s.batches.values.mapNotNull { it.take ?: it.form.take.ifBlank { null } }
        val today = LocalDate.now()
        val form = TakeForm(take = FormRules.defaultTake(today, takes), date = today.toString(), wifiOnly = s.settings.wifiOnlyDefault)
        val b = Batch(UUID.randomUUID().toString(), "class ${form.take}", ordered, BatchState.DRAFT, form, createdMs = System.currentTimeMillis())
        store.putBatch(b)
        selectedBatch.value = b.batchId
        return b.batchId
    }

    fun updateForm(batchId: String, fn: (TakeForm) -> TakeForm) =
        store.updateBatch(batchId) { b -> if (b.state == BatchState.DRAFT) b.copy(form = fn(b.form), label = "class ${fn(b.form).take}") else b }

    fun moveClipInBatch(batchId: String, idx: Int, delta: Int) = store.updateBatch(batchId) { b ->
        val to = idx + delta
        if (b.state != BatchState.DRAFT || to !in b.clipIds.indices) b
        else b.copy(clipIds = b.clipIds.toMutableList().apply { add(to, removeAt(idx)) })
    }

    fun discardDraft(batchId: String) = store.update { s ->
        val b = s.batches[batchId]
        if (b == null || b.state != BatchState.DRAFT) s else s.copy(batches = s.batches - batchId)
    }

    fun send(batchId: String) {
        val b = store.value.batches[batchId] ?: return
        val clips = b.clipIds.mapNotNull { store.value.clips[it] }
        val problems = FormRules.validate(b.form, clips.size, clips.sumOf { it.size })
        if (problems.isNotEmpty() || FormRules.sendBlockedByConsent(b.form)) {
            say(problems.joinToString("; ") { "${it.field}: ${it.message}" }.ifEmpty { FormRules.consentWarning(b.form)!! })
            return
        }
        store.updateBatch(batchId) {
            it.copy(state = BatchState.UPLOADING, take = it.form.take,
                form = it.form.copy(confirmedAtMs = it.form.confirmedAtMs ?: System.currentTimeMillis()))
        }
        UploadWorker.enqueue(getApplication(), batchId, b.form.wifiOnly)
        say("queued ${clips.size} file(s)")
    }

    fun pause(batchId: String) = UploadWorker.pause(getApplication(), batchId)

    fun retry(batchId: String) {
        val b = store.value.batches[batchId] ?: return
        store.updateBatch(batchId) { it.copy(lastError = null) }
        store.update { s -> s.copy(uploads = s.uploads.mapValues { (k, v) -> if (k.startsWith("$batchId/")) v.copy(failed = null) else v }) }
        UploadWorker.enqueue(getApplication(), batchId, b.form.wifiOnly)
    }

    /** Pulls batch + job state from the PC. */
    suspend fun poll(batchId: String) = withContext(Dispatchers.IO) {
        try {
            val o = client().getBatch(batchId)
            online.value = true
            val job = o.optJSONObject("job")
            val line = job?.let {
                listOfNotNull(it.optString("state").ifEmpty { null }, it.optString("phase").ifEmpty { null },
                    it.optString("last_line").ifEmpty { null }).joinToString(" | ")
            }
            store.updateBatch(batchId) { b ->
                val st = BatchState.parse(o.optString("state"))
                b.copy(
                    state = if (st == BatchState.DRAFT) b.state else st,
                    jobId = if (o.isNull("job_id")) b.jobId else o.optString("job_id", b.jobId ?: ""),
                    jobLine = line ?: b.jobLine,
                )
            }
        } catch (e: IntakeError.Offline) {
            online.value = false
        } catch (e: IntakeError) {
            say(e.message ?: "error")
        }
    }

    /** Paths to delete locally and MediaStore uris that need a system confirmation. Null if not all verified. */
    fun localCopiesFor(batchId: String): Pair<List<File>, List<Uri>>? {
        val s = store.value
        val b = s.batches[batchId] ?: return null
        if (b.clipIds.any { s.upload(batchId, it)?.verified != true }) return null
        val clips = b.clipIds.mapNotNull { s.clips[it] }
        val files = clips.mapNotNull { it.localCopy?.let(::File) }
        val media = clips.filter { it.localCopy == null && it.uri.startsWith("content://media") }.map { Uri.parse(it.uri) }
        return files to media
    }

    fun deleteAppCopies(batchId: String) = viewModelScope.launch(Dispatchers.IO) {
        val (files, _) = localCopiesFor(batchId) ?: return@launch
        files.forEach { it.delete() }
        store.update { s ->
            val ids = s.batches[batchId]?.clipIds.orEmpty().toSet()
            s.copy(clips = s.clips.mapValues { (id, c) -> if (id in ids && c.localCopy != null) c.copy(localCopy = null, uri = "deleted:${c.id}") else c })
        }
        say("deleted ${files.size} local copies")
    }

    // settings / pairing ------------------------------------------------------------------------

    fun pair(text: String) {
        try {
            val p = Pairing.parse(text)
            tokens.save(p.token)
            store.settings { it.copy(intakeUrl = p.baseUrl, deviceName = p.device) }
            pairStatus.value = "paired as ${p.device}"
            testConnection()
        } catch (e: Exception) {
            say("pairing failed: ${e.message}")
        }
    }

    /**
     * Deep-link pairing (hmintake://pair from `adb shell am start`). Any app on the phone can fire that intent, so it
     * never pairs silently: only loopback targets (adb reverse) are accepted, and the user must confirm in a dialog
     * that names the host. A tailnet / https URL must be pasted in Settings.
     */
    fun requestPair(text: String) {
        val p = try { Pairing.parse(text) } catch (e: Exception) { say("pairing failed: ${e.message}"); return }
        if (!Pairing.isLoopback(p.baseUrl)) {
            say("pairing link for ${Pairing.hostOf(p.baseUrl)} ignored: paste non-local links in Settings")
            return
        }
        val current = state.value.settings.intakeUrl.takeIf { tokens.isPaired }
        pendingPair.value = PendingPair(text, Pairing.hostOf(p.baseUrl), p.device, current?.let { Pairing.hostOf(it) })
    }

    fun confirmPair(ok: Boolean) {
        val p = pendingPair.value ?: return
        pendingPair.value = null
        if (ok) pair(p.link) else say("pairing cancelled")
    }

    fun unpair() { tokens.clear(); pairStatus.value = "not paired" }

    fun testConnection() = viewModelScope.launch(Dispatchers.IO) {
        val c = client()
        try {
            val h = c.health()
            online.value = h.ok
            pairStatus.value = try {
                val w = c.whoami(); "paired as ${w.device} (${w.scopes.joinToString()})"
            } catch (e: IntakeError.Unauthorized) { "server reachable, token rejected - pair again" }
            say("PC online, chunk ${h.chunkBytes / 1048576} MiB")
        } catch (e: IntakeError.Offline) {
            online.value = false
            say("PC offline - uploads queued")
        } catch (e: Exception) {
            say(e.message ?: "error")
        }
    }

    fun healthPing() = viewModelScope.launch(Dispatchers.IO) {
        online.value = runCatching { client().health().ok }.getOrDefault(false)
    }
}
