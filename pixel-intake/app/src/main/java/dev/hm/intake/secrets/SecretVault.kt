package dev.hm.intake.secrets

import android.content.Context
import dev.hm.intake.cloud.Redact
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.GeneralSecurityException
import java.security.MessageDigest
import java.time.Instant

/** The single coupling point to [dev.hm.intake.cloud.Redact]; everything in this package scrubs through it. */
internal object SecretsRedact {
    fun register(value: String?) = Redact.register(value)
    fun forget(value: String?) = Redact.forget(value)

    /** [Redact.scrub] plus an exact mask of [extra] values (also those shorter than Redact's 8-char minimum). */
    fun scrub(s: String?, extra: Collection<String> = emptyList()): String {
        var out = s ?: ""
        for (v in extra.flatMap(::forms).distinct().sortedByDescending { it.length }) if (v.length >= 4) out = out.replace(v, Redact.MASK)
        return Redact.scrub(out)
    }

    /**
     * Every form of [value] that may surface on its own: the value, its JSON-escaped form (a server echoing the request
     * body escapes the rclone section's newlines and quotes), the string leaves of a JSON value (refresh_token, the PEM
     * inside ssh_key), and each long line of a multi-line value (one line of a PEM key or of an rclone section).
     */
    fun forms(value: String): List<String> {
        val out = LinkedHashSet<String>()
        fun add(v: String) {
            if (v.isEmpty()) return
            out += v
            val esc = JSONObject.quote(v).let { it.substring(1, it.length - 1) }
            out += esc
            out += esc.replace("\\/", "/")   // org.json escapes '/', most servers do not
            if ('\n' in v) for (line in v.lines()) {
                val t = line.trim()
                if (t.length >= 16 && !t.startsWith("-----")) out += t
            }
        }
        add(value)
        val t = value.trimStart()
        if (t.startsWith("{")) try {
            val o = JSONObject(value)
            for (k in o.keys()) (o.opt(k) as? String)?.takeIf { it.length >= 8 && k != "type" && k != "token_uri" && k != "universe_domain" }?.let(::add)
        } catch (e: org.json.JSONException) { /* not JSON: whole value only */ }
        return out.toList()
    }

    /** Registers [value] and all of its [forms] with Redact. */
    fun registerAll(value: String?) { if (value != null) forms(value).forEach(Redact::register) }
}

/** `sha256(utf8(value))` as hex, first 8 chars — the same fingerprint the PC exporter writes into the bundle. */
fun secretFingerprint(value: String): String =
    MessageDigest.getInstance("SHA-256").digest(value.toByteArray(Charsets.UTF_8))
        .joinToString("") { "%02x".format(it) }.take(8)

/** What may be known about a stored secret without decrypting it. Has no value field, so it can be logged/shown. */
data class SecretInfo(
    val name: String,
    val kind: String,
    val created: String?,
    val source: String?,
    val fingerprint: String,
    val importedAt: String,
)

/** A decrypted value that will not leak through string templates or logs; use [reveal] at the point of use only. */
class SecretValue(val name: String, private val v: String) {
    fun reveal(): String = v
    override fun toString(): String = "SecretValue($name, ****)"
}

sealed class SecretStatus {
    object Present : SecretStatus() { override fun toString() = "Present" }
    object Missing : SecretStatus() { override fun toString() = "Missing" }
    /** The blob exists but cannot be opened (Keystore key gone after reinstall/restore, or tampering): re-send the bundle. */
    object NeedsReprovision : SecretStatus() { override fun toString() = "NeedsReprovision" }
}

/**
 * On-device secret store. Each secret is `dir/<name>.bin` = [CipherBox] blob (AES-256-GCM under the Keystore key
 * "hm_vault_v1", AAD `"$name|$kind"` so a blob renamed to another name/kind fails to open). `dir/meta.json` lists
 * name/kind/created/source/fingerprint/imported_at and never a value. Every value written or read is registered with
 * Redact so it is masked wherever it might surface.
 */
class SecretVault(private val dir: File, private val box: CipherBox, private val clock: () -> Long = System::currentTimeMillis) {

    private val lock = Any()

    @Synchronized private fun ensureDir() {
        if (!dir.isDirectory && !dir.mkdirs()) throw java.io.IOException("cannot create vault dir")
        privatize(dir, isDir = true)
    }

    fun put(name: String, kind: String, value: String, source: String? = null, created: String? = null): SecretInfo {
        requireName(name)
        require(kind in KINDS) { "unknown secret kind '$kind' for '$name'" }
        require(value.isNotEmpty()) { "empty value for '$name'" }
        SecretsRedact.registerAll(value)
        synchronized(lock) {
            ensureDir()
            val blob = box.seal(value.toByteArray(Charsets.UTF_8), aad(name, kind))
            writeAtomic(binFile(name), blob)
            val info = SecretInfo(name, kind, created, source, secretFingerprint(value), Instant.ofEpochMilli(clock()).toString())
            val meta = readMeta().filterNot { it.name == name } + info
            writeMeta(meta)
            return info
        }
    }

    /** The decrypted value, or null when it is absent or cannot be opened (see [status]). */
    fun get(name: String): String? {
        if (!NAME_RE.matches(name)) return null
        synchronized(lock) {
            val info = readMeta().firstOrNull { it.name == name } ?: return null
            val f = binFile(name)
            if (!f.isFile) return null
            return try {
                String(box.open(f.readBytes(), aad(name, info.kind)), Charsets.UTF_8).also(SecretsRedact::registerAll)
            } catch (e: GeneralSecurityException) {
                null   // AEADBadTagException (tamper / wrong AAD / new key), KeyPermanentlyInvalidated, UnrecoverableKey...
            } catch (e: java.io.IOException) {
                null
            } catch (e: Exception) {
                null   // Keystore failures also surface as ProviderException / android.security.KeyStoreException
            }
        }
    }

    fun reveal(name: String): SecretValue? = get(name)?.let { SecretValue(name, it) }

    fun status(name: String): SecretStatus = synchronized(lock) {
        val known = readMeta().any { it.name == name } && binFile(name).isFile
        when {
            !known -> SecretStatus.Missing
            get(name) != null -> SecretStatus.Present
            else -> SecretStatus.NeedsReprovision
        }
    }

    fun list(): List<SecretInfo> = synchronized(lock) { readMeta() }

    fun forget(name: String) {
        if (!NAME_RE.matches(name)) return
        synchronized(lock) {
            wipe(binFile(name))
            if (dir.isDirectory) writeMeta(readMeta().filterNot { it.name == name })
        }
    }

    fun forgetAll() {
        synchronized(lock) {
            dir.listFiles()?.forEach { if (it.isFile) wipe(it) }
        }
    }

    // ---- convenience accessors (canonical bundle name first, else the first stored secret of that kind) ----
    fun runpodKey(): String? = byKind("runpod_api_key", "runpod_api_key")
    fun hfToken(): String? = byKind("hf_token", "hf_token")
    fun colabOAuthJson(): String? = byKind("colab_oauth", "colab_oauth")
    fun rcloneDriveSection(): String? = byKind("rclone_drive", "rclone_drive")

    /** (private key, public key) from the ssh_private_key secret, whose value is JSON `{"private":..,"public":..}`. */
    fun sshKeyPair(): Pair<String, String>? {
        val raw = byKind("ssh_key", "ssh_private_key") ?: return null
        return parseSshPair(raw)
    }

    private fun byKind(preferredName: String, kind: String): String? {
        val metas = list()
        val pick = metas.firstOrNull { it.name == preferredName && it.kind == kind } ?: metas.firstOrNull { it.kind == kind }
        return pick?.let { get(it.name) }
    }

    // ---- files ----
    private fun binFile(name: String) = File(dir, "$name.bin")
    private val metaFile get() = File(dir, META)

    private fun readMeta(): List<SecretInfo> {
        val f = metaFile
        if (!f.isFile) return emptyList()
        return try {
            val arr = JSONObject(f.readText(Charsets.UTF_8)).optJSONArray("secrets") ?: return emptyList()
            (0 until arr.length()).mapNotNull { i ->
                val o = arr.optJSONObject(i) ?: return@mapNotNull null
                val name = o.optString("name", "")
                val kind = o.optString("kind", "")
                if (!NAME_RE.matches(name) || kind !in KINDS) return@mapNotNull null
                SecretInfo(name, kind, o.optStringOrNull("created"), o.optStringOrNull("source"),
                    o.optString("fingerprint", ""), o.optString("imported_at", ""))
            }
        } catch (e: org.json.JSONException) {
            emptyList()
        }
    }

    private fun writeMeta(items: List<SecretInfo>) {
        val arr = JSONArray()
        for (i in items.sortedBy { it.name }) {
            arr.put(JSONObject()
                .put("name", i.name).put("kind", i.kind)
                .put("created", i.created ?: JSONObject.NULL).put("source", i.source ?: JSONObject.NULL)
                .put("fingerprint", i.fingerprint).put("imported_at", i.importedAt))
        }
        writeAtomic(metaFile, JSONObject().put("version", 1).put("secrets", arr).toString().toByteArray(Charsets.UTF_8))
    }

    private fun writeAtomic(target: File, bytes: ByteArray) {
        val tmp = File(target.parentFile, ".${target.name}.tmp")
        FileOutputStream(tmp).use { out ->
            out.write(bytes)
            out.flush()
            out.fd.sync()
        }
        privatize(tmp, isDir = false)
        try {
            Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (e: Exception) {
            tmp.delete()
            throw e
        }
    }

    companion object {
        val NAME_RE = Regex("^[a-z][a-z0-9_]{0,63}$")
        val KINDS = setOf("runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_private_key")
        const val META = "meta.json"

        fun aad(name: String, kind: String): ByteArray = "$name|$kind".toByteArray(Charsets.UTF_8)

        fun requireName(name: String) = require(NAME_RE.matches(name)) { "invalid secret name" }

        fun forApp(ctx: Context): SecretVault =
            SecretVault(File(ctx.applicationContext.filesDir, "secrets"), JceCipherBox(KeystoreKeys::vaultKey))

        /** Parses an ssh_private_key value; null when it is not `{"private": non-empty, "public": non-empty}`. */
        fun parseSshPair(raw: String): Pair<String, String>? = try {
            val o = JSONObject(raw)
            val priv = o.optString("private", "")
            val pub = o.optString("public", "")
            if (priv.isBlank() || pub.isBlank()) null else Pair(priv, pub)
        } catch (e: org.json.JSONException) {
            null
        }

        /** Overwrites [f] with zeros of its length (best effort) and deletes it. */
        internal fun wipe(f: File) {
            if (!f.exists()) return
            try {
                val len = f.length()
                if (len > 0) java.io.RandomAccessFile(f, "rw").use { raf ->
                    val zeros = ByteArray(8192)
                    var left = len
                    raf.seek(0)
                    while (left > 0) {
                        val n = minOf(left, zeros.size.toLong()).toInt()
                        raf.write(zeros, 0, n)
                        left -= n
                    }
                    raf.fd.sync()
                }
            } catch (e: Exception) {
                // fall through to delete
            }
            f.delete()
        }

        internal fun privatize(f: File, isDir: Boolean) {
            f.setReadable(false, false); f.setWritable(false, false); f.setExecutable(false, false)
            f.setReadable(true, true); f.setWritable(true, true)
            if (isDir) f.setExecutable(true, true)
        }

        private fun JSONObject.optStringOrNull(k: String): String? =
            if (!has(k) || isNull(k)) null else optString(k, "").ifEmpty { null }
    }
}
