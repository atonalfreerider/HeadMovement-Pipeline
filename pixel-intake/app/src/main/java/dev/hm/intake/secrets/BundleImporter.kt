package dev.hm.intake.secrets

import android.content.Context
import org.json.JSONObject
import java.io.File

/** Names and kinds of what was imported, plus scrubbed per-entry errors. Never holds a value. */
data class ImportResult(val imported: List<SecretInfo>, val errors: List<String>) {
    val ok: Boolean get() = errors.isEmpty()
}

/**
 * Imports the credentials bundle the PC exporter delivers to `files/secrets-import/bundle.json` (written as
 * `bundle.json.part`, then renamed). Format (UTF-8 JSON, <= 1 MiB):
 * `{"schema":"hm-credentials","version":1,"created":ISO,"source_host":..,"secrets":[{name,kind,created,source,fingerprint,value}]}`.
 *
 * Valid entries go into the [SecretVault]; invalid ones are reported by name (partial import). Whatever happens, the
 * plaintext bundle is overwritten with zeros, deleted, and any `bundle.json.part` is removed too.
 */
class BundleImporter(
    private val importDir: File,
    private val vault: SecretVault,
    private val now: () -> Long = System::currentTimeMillis,
) {

    fun importIfPresent(): ImportResult? {
        val bundle = File(importDir, BUNDLE)
        if (!bundle.isFile) {
            // a transfer that died midway leaves plaintext in bundle.json.part; keep it only while it may be in flight
            val part = File(importDir, PART)
            if (part.isFile && now() - part.lastModified() > STALE_PART_MS) SecretVault.wipe(part)
            return null
        }
        val seen = ArrayList<String>()                 // every value from this bundle, masked exactly in errors
        val imported = ArrayList<SecretInfo>()
        val errors = ArrayList<String>()
        fun err(msg: String) { errors += SecretsRedact.scrub(msg, seen) }
        try {
            val len = bundle.length()
            if (len > MAX_BYTES) {
                err("bundle.json is $len bytes, over the ${MAX_BYTES}-byte limit")
                return ImportResult(imported, errors)
            }
            val bytes = bundle.inputStream().use { it.readNBytesCompat(MAX_BYTES + 1) }
            if (bytes.size > MAX_BYTES) {
                err("bundle.json grew over the ${MAX_BYTES}-byte limit")
                return ImportResult(imported, errors)
            }
            val root = try {
                JSONObject(String(bytes, Charsets.UTF_8))
            } catch (e: org.json.JSONException) {
                err("bundle.json is not valid JSON")
                return ImportResult(imported, errors)
            }
            // collect values first so even a malformed entry's value is masked in every error message
            root.optJSONArray("secrets")?.let { arr ->
                for (i in 0 until arr.length()) arr.optJSONObject(i)?.optString("value", "")?.takeIf { it.isNotEmpty() }?.let {
                    seen += it; SecretsRedact.registerAll(it)
                }
            }
            if (root.optString("schema") != SCHEMA) {
                err("unsupported schema (want '$SCHEMA')")
                return ImportResult(imported, errors)
            }
            if (root.optInt("version", -1) != VERSION) {
                err("unsupported bundle version (want $VERSION)")
                return ImportResult(imported, errors)
            }
            val arr = root.optJSONArray("secrets")
            if (arr == null) {
                err("bundle has no 'secrets' array")
                return ImportResult(imported, errors)
            }
            val bundleCreated = root.optString("created", "").ifEmpty { null }
            val names = HashSet<String>()
            for (i in 0 until arr.length()) {
                val o = arr.optJSONObject(i)
                if (o == null) { err("secrets[$i]: not an object"); continue }
                val rawName = o.optString("name", "")
                val label = if (SecretVault.NAME_RE.matches(rawName)) "'$rawName'" else "secrets[$i]"
                when {
                    !SecretVault.NAME_RE.matches(rawName) -> { err("$label: invalid name"); continue }
                    !names.add(rawName) -> { err("$label: duplicate name"); continue }
                }
                val kind = o.optString("kind", "")
                if (kind !in SecretVault.KINDS) { err("$label: unknown kind"); continue }
                val value = o.optString("value", "")
                if (value.isEmpty()) { err("$label: empty value"); continue }
                val fp = o.optString("fingerprint", "").lowercase()
                if (fp.isEmpty() || fp != secretFingerprint(value)) { err("$label: fingerprint mismatch"); continue }
                val problem = kindProblem(kind, value)
                if (problem != null) { err("$label: $problem"); continue }
                try {
                    imported += vault.put(rawName, kind, value,
                        source = o.optString("source", "").ifEmpty { null },
                        created = o.optString("created", "").ifEmpty { bundleCreated })
                } catch (e: Exception) {
                    err("$label: could not store (${e.javaClass.simpleName}: ${e.message ?: ""})")
                }
            }
        } catch (e: Exception) {
            err("import failed (${e.javaClass.simpleName}: ${e.message ?: ""})")
        } finally {
            SecretVault.wipe(bundle)
            SecretVault.wipe(File(importDir, PART))
        }
        return ImportResult(imported, errors)
    }

    /** Shape checks that a fingerprint cannot catch (wrong file exported under the right kind). */
    private fun kindProblem(kind: String, value: String): String? = when (kind) {
        "colab_oauth" -> if (ColabCredential.parse(value)?.isComplete == true) null
            else "colab_oauth needs refresh_token, client_id and client_secret"
        "ssh_private_key" -> if (SecretVault.parseSshPair(value) != null) null
            else "ssh_private_key value must be JSON {private, public}"
        "rclone_drive" -> if (value.trimStart().startsWith("[")) null else "rclone_drive value must be an rclone.conf section"
        else -> null
    }

    companion object {
        const val SCHEMA = "hm-credentials"
        const val VERSION = 1
        const val BUNDLE = "bundle.json"
        const val PART = "bundle.json.part"
        const val MAX_BYTES = 1L shl 20
        /** A lone bundle.json.part older than this is an abandoned transfer and is wiped. */
        const val STALE_PART_MS = 10 * 60 * 1000L

        fun forApp(ctx: Context): BundleImporter =
            BundleImporter(File(ctx.applicationContext.filesDir, "secrets-import"), SecretVault.forApp(ctx))

        private fun java.io.InputStream.readNBytesCompat(limit: Long): ByteArray {
            val out = java.io.ByteArrayOutputStream()
            val buf = ByteArray(8192)
            var total = 0L
            while (total < limit) {
                val n = read(buf, 0, minOf(buf.size.toLong(), limit - total).toInt())
                if (n < 0) break
                out.write(buf, 0, n)
                total += n
            }
            return out.toByteArray()
        }
    }
}
