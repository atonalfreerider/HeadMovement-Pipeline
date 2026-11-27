package dev.hm.intake.shelf

import dev.hm.intake.cloud.CloudException
import dev.hm.intake.cloud.S3Client
import dev.hm.intake.cloud.SigV4
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest

/** entry.json beside a manifest (§9.6): the catalog fields of one class version. */
data class ShelfEntry(
    val classId: String, val version: String, val tier: String, val title: String, val subtitle: String,
    val capture: String, val bytes: Long, val manifestSha256: String, val created: Double,
) {
    fun toJson(): JSONObject = JSONObject().put("class_id", classId).put("version", version).put("tier", tier)
        .put("title", title).put("subtitle", subtitle).put("capture", capture).put("bytes", bytes)
        .put("manifest_sha256", manifestSha256).put("created", created)

    companion object {
        fun parse(o: JSONObject, fallbackTier: String? = null) = ShelfEntry(
            o.getString("class_id"), o.getString("version"), o.optString("tier", fallbackTier ?: "quest_10k"),
            o.optString("title").ifEmpty { o.getString("class_id") }, o.optString("subtitle"), o.optString("capture"),
            o.optLong("bytes"), o.optString("manifest_sha256"), o.optDouble("created", 0.0).let { if (it.isNaN()) 0.0 else it },
        )
    }
}

data class ManifestFile(val path: String, val sha256: String, val size: Long)

object Ids {
    val CLASS_RE = Regex("^[a-z0-9_-]{1,64}$")
    val VERSION_RE = Regex("^[0-9a-f]{12}$")
    val BLOB_RE = Regex("^[0-9a-f]{64}$")
    val TIER_RE = Regex("^quest_[0-9]{1,3}k$")
}

/**
 * The phone's app-private shelf mirror, same layout as `hm/shelf/` (§9.7):
 * `blobs/sha256/<h2>/<h>` and `classes/<class_id>/<tier>/<version>/{manifest.json,entry.json}` (entry written last).
 */
class LocalShelf(val root: File) {
    fun blobFile(h: String): File { require(Ids.BLOB_RE.matches(h)); return File(root, "blobs/sha256/${h.substring(0, 2)}/$h") }
    fun versionDir(c: String, tier: String, v: String): File {
        require(Ids.CLASS_RE.matches(c) && Ids.TIER_RE.matches(tier) && Ids.VERSION_RE.matches(v)) { "bad class id, tier or version" }
        return File(root, "classes/$c/$tier/$v")
    }
    fun manifestFile(c: String, tier: String, v: String) = File(versionDir(c, tier, v), "manifest.json")
    fun entryFile(c: String, tier: String, v: String) = File(versionDir(c, tier, v), "entry.json")

    /** Every complete class version (entry.json present). */
    fun allEntries(): List<ShelfEntry> {
        val out = ArrayList<ShelfEntry>()
        File(root, "classes").listFiles()?.forEach { c ->
            c.listFiles()?.forEach { t ->
                t.listFiles()?.forEach { v ->
                    val e = File(v, "entry.json")
                    if (e.isFile && File(v, "manifest.json").isFile) runCatching { ShelfEntry.parse(JSONObject(e.readText()), t.name) }.getOrNull()
                        ?.takeIf { it.classId == c.name && it.version == v.name && it.tier == t.name }?.let { out += it }
                }
            }
        }
        return out
    }

    /** The newest version per class for [tier] (the headset catalog). */
    fun catalogFor(tier: String): Map<String, ShelfEntry> =
        allEntries().filter { it.tier == tier }.groupBy { it.classId }
            .mapValues { (_, l) -> l.maxWith(compareBy({ it.created }, { it.version })) }

    fun manifestFiles(e: ShelfEntry): List<ManifestFile> = runCatching {
        parseManifest(manifestFile(e.classId, e.tier, e.version).readText())
    }.getOrDefault(emptyList())

    @Volatile private var refCache: Pair<String, Set<String>>? = null

    /** Blobs referenced by a manifest in [tier]'s catalog (only those are served). */
    fun referencedBlobs(tier: String): Set<String> {
        val cat = catalogFor(tier)
        val sig = tier + "|" + cat.values.sortedBy { it.classId }.joinToString(",") { it.classId + "@" + it.version }
        refCache?.let { if (it.first == sig) return it.second }
        val refs = cat.values.flatMap { manifestFiles(it) }.map { it.sha256 }.filter { Ids.BLOB_RE.matches(it) }.toSet()
        refCache = sig to refs
        return refs
    }

    /** Removes every version of [classId], then blobs no manifest references any more. */
    fun remove(classId: String) {
        require(Ids.CLASS_RE.matches(classId))
        File(root, "classes/$classId").deleteRecursively()
        refCache = null
        gc()
    }

    fun gc() {
        val keep = allEntries().flatMap { manifestFiles(it) }.map { it.sha256 }.toSet()
        File(root, "blobs/sha256").listFiles()?.forEach { d ->
            d.listFiles()?.forEach { f ->
                if (f.name.contains(".part")) return@forEach   // leave in-progress downloads alone
                if (f.name !in keep) f.delete()
            }
        }
    }

    fun bytesOnDisk(e: ShelfEntry): Long = manifestFiles(e).sumOf { f -> blobFile(f.sha256).let { if (it.isFile) it.length() else 0L } }

    companion object {
        fun parseManifest(text: String): List<ManifestFile> {
            val a = JSONObject(text).optJSONArray("files") ?: return emptyList()
            return List(a.length()) { a.getJSONObject(it) }.map { ManifestFile(it.optString("path"), it.optString("sha256"), it.optLong("size")) }
        }

        fun sha256File(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(f).use { s -> val b = ByteArray(1 shl 20); while (true) { val r = s.read(b); if (r < 0) break; md.update(b, 0, r) } }
            return SigV4.hex(md.digest())
        }

        fun atomicWrite(f: File, bytes: ByteArray) {
            f.parentFile?.mkdirs()
            val t = File(f.parentFile, f.name + ".tmp")
            t.writeBytes(bytes)
            if (!t.renameTo(f)) { f.delete(); if (!t.renameTo(f)) throw java.io.IOException("rename failed: ${f.name}") }
        }
    }
}

/** Mirrors finished classes from `hm/shelf/` on the volume into [LocalShelf] (S3 GET with Range resume, sha-verified). */
class ShelfMirror(private val s3: S3Client, val shelf: LocalShelf) {
    class Remote(val entry: ShelfEntry, val entryKey: String, val local: Boolean)

    fun manifestKey(c: String, tier: String, v: String) = "hm/shelf/classes/$c/$tier/$v/manifest.json"
    fun blobKey(h: String) = "hm/shelf/blobs/sha256/${h.substring(0, 2)}/$h"

    /** Classes published on the volume (ListObjectsV2 classes/ * /entry.json, then each entry). */
    fun listRemote(): List<Remote> {
        val keys = s3.list("hm/shelf/classes/").objects.map { it.key }.filter { it.endsWith("/entry.json") }
        val local = shelf.allEntries().map { Triple(it.classId, it.tier, it.version) }.toSet()
        return keys.mapNotNull { k ->
            val parts = k.removePrefix("hm/shelf/classes/").split('/')
            if (parts.size != 4) return@mapNotNull null
            val e = runCatching { ShelfEntry.parse(JSONObject(s3.getText(k) ?: return@mapNotNull null), parts[1]) }.getOrNull() ?: return@mapNotNull null
            Remote(e, k, Triple(e.classId, e.tier, e.version) in local)
        }.sortedByDescending { it.entry.created }
    }

    /**
     * Downloads one class version: manifest (sha-checked against [manifestSha256] when given), each blob (resumable,
     * sha-verified, skipped when present), then manifest.json and entry.json (last).
     */
    fun download(classId: String, tier: String, version: String, manifestSha256: String?, onProgress: (Long, Long) -> Unit = { _, _ -> }): ShelfEntry {
        val mk = manifestKey(classId, tier, version)
        val mBytes = s3.getObject(mk) ?: throw CloudException("manifest missing on the volume: $mk")
        val mSha = SigV4.sha256Hex(mBytes)
        if (!manifestSha256.isNullOrEmpty() && mSha != manifestSha256) throw CloudException("manifest sha256 mismatch for $classId/$version")
        val eBytes = s3.getObject(mk.removeSuffix("manifest.json") + "entry.json")
        val files = LocalShelf.parseManifest(String(mBytes, Charsets.UTF_8))
        val total = files.sumOf { it.size }
        var done = 0L
        for (f in files.distinctBy { it.sha256 }) {
            if (!Ids.BLOB_RE.matches(f.sha256)) throw CloudException("bad blob id in manifest")
            val dest = shelf.blobFile(f.sha256)
            synchronized(blobLock(f.sha256)) {
                if (dest.isFile && dest.length() == f.size) { done += f.size; onProgress(done, total); return@synchronized }
                dest.parentFile?.mkdirs()
                val part = File(dest.parentFile, dest.name + ".part")
                val base = done
                s3.getToFile(blobKey(f.sha256), part, f.size) { d, _ -> onProgress(base + d, total) }
                val got = LocalShelf.sha256File(part)
                if (got != f.sha256) { part.delete(); throw CloudException("blob ${f.sha256.take(12)} failed its sha256 check (deleted, retry)") }
                if (!part.renameTo(dest)) {
                    if (!dest.isFile || dest.length() != f.size) throw CloudException("could not store blob ${f.sha256.take(12)}")
                    part.delete()
                }
                done += f.size
                onProgress(done, total)
            }
        }
        LocalShelf.atomicWrite(shelf.manifestFile(classId, tier, version), mBytes)
        val entry = eBytes?.let { runCatching { ShelfEntry.parse(JSONObject(String(it, Charsets.UTF_8)), tier) }.getOrNull() }
            ?: ShelfEntry(classId, version, tier, classId, "", "", total, mSha, System.currentTimeMillis() / 1000.0)
        LocalShelf.atomicWrite(shelf.entryFile(classId, tier, version), entry.copy(manifestSha256 = mSha).toJson().toString().toByteArray())
        return entry
    }

    companion object {
        private val blobLocks = java.util.concurrent.ConcurrentHashMap<String, Any>()
        private fun blobLock(sha: String): Any = blobLocks.computeIfAbsent(sha) { Any() }
    }
}
