package dev.hm.intake.data

import android.content.Context
import dev.hm.intake.model.Batch
import dev.hm.intake.model.Clip
import dev.hm.intake.model.FileUpload
import dev.hm.intake.model.Settings
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class AppState(
    val clips: Map<String, Clip> = emptyMap(),
    val batches: Map<String, Batch> = emptyMap(),
    /** key = "<batchId>/<fileId>" */
    val uploads: Map<String, FileUpload> = emptyMap(),
    val settings: Settings = Settings(),
    /** clip ids the user excluded from suggestions */
    val excluded: Set<String> = emptySet(),
) {
    fun upload(batchId: String, fileId: String) = uploads["$batchId/$fileId"]

    fun toJson(): JSONObject = JSONObject()
        .put("version", 1)
        .put("clips", JSONArray(clips.values.map { it.toJson() }))
        .put("batches", JSONArray(batches.values.map { it.toJson() }))
        .put("uploads", JSONObject().apply { uploads.forEach { (k, v) -> put(k, v.toJson()) } })
        .put("settings", settings.toJson())
        .put("excluded", JSONArray(excluded.toList()))

    companion object {
        fun fromJson(o: JSONObject): AppState {
            val clips = o.optJSONArray("clips")?.let { a -> List(a.length()) { Clip.fromJson(a.getJSONObject(it)) } }.orEmpty()
            val batches = o.optJSONArray("batches")?.let { a -> List(a.length()) { Batch.fromJson(a.getJSONObject(it)) } }.orEmpty()
            val up = o.optJSONObject("uploads")
            val uploads = up?.keys()?.asSequence()?.associateWith { FileUpload.fromJson(up.getJSONObject(it)) }.orEmpty()
            val ex = o.optJSONArray("excluded")
            return AppState(
                clips.associateBy { it.id }, batches.associateBy { it.batchId }, uploads,
                Settings.fromJson(o.optJSONObject("settings")),
                if (ex == null) emptySet() else List(ex.length()) { ex.getString(it) }.toSet(),
            )
        }
    }
}

/**
 * JSON-file repository at filesDir/state.json. All mutations go through [update], which is serialized and
 * persists atomically (write tmp, then rename).
 */
class Store private constructor(private val file: File) {
    private val lock = Any()
    private val _state = MutableStateFlow(load())
    val state: StateFlow<AppState> = _state.asStateFlow()
    val value: AppState get() = _state.value

    private fun load(): AppState = try {
        if (file.exists()) AppState.fromJson(JSONObject(file.readText())) else AppState()
    } catch (e: Exception) {
        file.renameTo(File(file.parentFile, "state.corrupt.${System.currentTimeMillis()}.json"))
        AppState()
    }

    fun update(fn: (AppState) -> AppState): AppState = synchronized(lock) {
        val next = fn(_state.value)
        if (next != _state.value) {
            persist(next)
            _state.value = next
        }
        next
    }

    private fun persist(s: AppState) {
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(s.toJson().toString())
        if (!tmp.renameTo(file)) {
            file.delete()
            if (!tmp.renameTo(file)) throw java.io.IOException("could not replace ${file.name}")
        }
    }

    // convenience mutators ----------------------------------------------------------------------

    fun upsertClips(cs: Collection<Clip>) = update { s ->
        s.copy(clips = s.clips + cs.associateBy { it.id }.mapValues { (id, c) ->
            val old = s.clips[id]
            // keep hashes / probe data we already computed
            if (old != null) c.copy(sha256 = c.sha256 ?: old.sha256, localCopy = c.localCopy ?: old.localCopy) else c
        })
    }

    fun updateClip(id: String, fn: (Clip) -> Clip) = update { s ->
        val c = s.clips[id] ?: return@update s
        s.copy(clips = s.clips + (id to fn(c)))
    }

    fun putBatch(b: Batch) = update { it.copy(batches = it.batches + (b.batchId to b)) }

    fun updateBatch(id: String, fn: (Batch) -> Batch) = update { s ->
        val b = s.batches[id] ?: return@update s
        s.copy(batches = s.batches + (id to fn(b)))
    }

    fun putUpload(batchId: String, u: FileUpload) = update { it.copy(uploads = it.uploads + ("$batchId/${u.fileId}" to u)) }

    fun settings(fn: (Settings) -> Settings) = update { it.copy(settings = fn(it.settings)) }

    companion object {
        @Volatile private var inst: Store? = null
        fun get(ctx: Context): Store = inst ?: synchronized(this) {
            inst ?: Store(File(ctx.applicationContext.filesDir, "state.json")).also { inst = it }
        }
    }
}
