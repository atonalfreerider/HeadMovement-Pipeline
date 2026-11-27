package dev.hm.intake.headset

import dev.hm.intake.cloud.SigV4
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.Base64

data class Installed(val classId: String, val version: String)

/** A headset paired to this phone. Only the SHA-256 of its hmq_ token is stored. */
data class PairedHeadset(
    val name: String, val tier: String, val tokenSha256: String, val created: Long, val revoked: Boolean = false,
    val lastSeen: Long? = null, val installed: List<Installed> = emptyList(), val freeBytes: Long? = null,
    val appVersion: String? = null, val wanted: Set<String> = emptySet(),
) {
    fun toJson(): JSONObject = JSONObject().put("name", name).put("tier", tier).put("token_sha256", tokenSha256)
        .put("created", created).put("revoked", revoked).putOpt("last_seen", lastSeen)
        .put("installed", JSONArray(installed.map { JSONObject().put("class_id", it.classId).put("version", it.version) }))
        .putOpt("free_bytes", freeBytes).putOpt("app_version", appVersion).put("wanted", JSONArray(wanted.sorted()))

    companion object {
        fun parse(o: JSONObject): PairedHeadset {
            val ia = o.optJSONArray("installed") ?: JSONArray()
            val wa = o.optJSONArray("wanted") ?: JSONArray()
            return PairedHeadset(
                o.getString("name"), o.optString("tier", "quest_10k"), o.getString("token_sha256"), o.optLong("created"),
                o.optBoolean("revoked"), if (o.has("last_seen") && !o.isNull("last_seen")) o.optLong("last_seen") else null,
                List(ia.length()) { ia.getJSONObject(it) }.map { Installed(it.optString("class_id"), it.optString("version")) },
                if (o.has("free_bytes") && !o.isNull("free_bytes")) o.optLong("free_bytes") else null,
                o.optString("app_version").ifEmpty { null }, List(wa.length()) { wa.getString(it) }.toSet(),
            )
        }
    }
}

/** Paired headsets + their wanted classes, in filesDir/headsets.json (atomic writes). Pure JVM. */
class HeadsetRegistry(private val file: File, private val nowS: () -> Long = { System.currentTimeMillis() / 1000 }) {
    private val lock = Any()
    private val _all = MutableStateFlow(load())
    val all: StateFlow<Map<String, PairedHeadset>> = _all.asStateFlow()
    val value get() = _all.value
    val active: List<PairedHeadset> get() = _all.value.values.filter { !it.revoked }

    private fun load(): Map<String, PairedHeadset> = runCatching {
        val a = JSONObject(file.readText()).optJSONArray("headsets") ?: JSONArray()
        List(a.length()) { PairedHeadset.parse(a.getJSONObject(it)) }.associateBy { it.name }
    }.getOrDefault(emptyMap())

    private fun write(m: Map<String, PairedHeadset>) {
        file.parentFile?.mkdirs()
        val t = File(file.parentFile, file.name + ".tmp")
        t.writeText(JSONObject().put("schema", 1).put("headsets", JSONArray(m.values.map { it.toJson() })).toString())
        if (!t.renameTo(file)) { file.delete(); t.renameTo(file) }
        _all.value = m
    }

    private fun mutate(name: String, fn: (PairedHeadset) -> PairedHeadset) = synchronized(lock) {
        val h = _all.value[name] ?: return@synchronized null
        val n = fn(h)
        if (n != h) write(_all.value + (name to n))
        n
    }

    /** New (or replaced) pairing for [name]: returns the token (shown once, to the headset only). Wanted classes are kept. */
    fun pair(name: String, tier: String = DEFAULT_TIER): String = synchronized(lock) {
        val token = newToken()
        val old = _all.value[name]
        val h = PairedHeadset(name, old?.tier ?: tier, sha(token), nowS(), false, old?.lastSeen, old?.installed ?: emptyList(),
            old?.freeBytes, old?.appVersion, old?.wanted ?: emptySet())
        write(_all.value + (name to h))
        token
    }

    fun byToken(token: String?): PairedHeadset? {
        if (token == null || !token.startsWith("hmq_")) return null
        val h = sha(token)
        return _all.value.values.firstOrNull { !it.revoked && MessageDigest.isEqual(it.tokenSha256.toByteArray(), h.toByteArray()) }
    }

    fun revoke(name: String) = mutate(name) { it.copy(revoked = true, tokenSha256 = "revoked") }
    fun forget(name: String) = synchronized(lock) { write(_all.value - name) }

    fun setWanted(name: String, classId: String, wanted: Boolean) =
        mutate(name) { it.copy(wanted = if (wanted) it.wanted + classId else it.wanted - classId) }

    /** Updates last_seen at most once a minute unless [force]. */
    fun touch(name: String, force: Boolean = false) {
        val h = _all.value[name] ?: return
        val now = nowS()
        if (force || h.lastSeen == null || now - h.lastSeen >= 60) mutate(name) { it.copy(lastSeen = now) }
    }

    fun report(name: String, installed: List<Installed>, freeBytes: Long?, appVersion: String?) =
        mutate(name) { it.copy(installed = installed, freeBytes = freeBytes, appVersion = appVersion ?: it.appVersion, lastSeen = nowS()) }

    companion object {
        const val DEFAULT_TIER = "quest_10k"
        val NAME_RE = Regex("^[a-z0-9][a-z0-9_-]{0,31}$")
        private val rnd = SecureRandom()

        fun newToken(): String {
            val b = ByteArray(32); rnd.nextBytes(b)
            return "hmq_" + Base64.getUrlEncoder().withoutPadding().encodeToString(b)
        }
        fun sha(token: String) = SigV4.sha256Hex(token)
    }
}

/** §9.7 pairing window: a 6-digit code, 120 s, single use, 5 wrong tries end it. */
class PairingWindow(private val nowMs: () -> Long = System::currentTimeMillis, private val rnd: java.util.Random = SecureRandom()) {
    enum class Result { OK, BAD_CODE, EXPIRED, TOO_MANY }

    data class State(val code: String, val expiresMs: Long, val tries: Int, val closed: Boolean, val tooMany: Boolean)

    private val _state = MutableStateFlow<State?>(null)
    val state: StateFlow<State?> = _state.asStateFlow()

    val isOpen: Boolean get() = _state.value?.let { !it.closed && nowMs() < it.expiresMs } ?: false

    @Synchronized fun open(): State {
        val s = State(String.format(java.util.Locale.US, "%06d", rnd.nextInt(1_000_000)), nowMs() + WINDOW_MS, 0, closed = false, tooMany = false)
        _state.value = s
        return s
    }

    @Synchronized fun close() { _state.value = _state.value?.copy(closed = true) }

    @Synchronized fun attempt(code: String?): Result {
        val s = _state.value ?: return Result.EXPIRED
        if (s.tooMany) return Result.TOO_MANY
        if (s.closed || nowMs() >= s.expiresMs) return Result.EXPIRED
        if (code != null && MessageDigest.isEqual(code.toByteArray(), s.code.toByteArray())) {
            _state.value = s.copy(closed = true)
            return Result.OK
        }
        val tries = s.tries + 1
        return if (tries >= MAX_TRIES) {
            _state.value = s.copy(tries = tries, closed = true, tooMany = true); Result.TOO_MANY
        } else {
            _state.value = s.copy(tries = tries); Result.BAD_CODE
        }
    }

    companion object {
        const val WINDOW_MS = 120_000L
        const val MAX_TRIES = 5
    }
}
