package dev.hm.intake.net

import org.json.JSONArray
import org.json.JSONObject

/** Wire types for GET /v1/classes and GET /v1/headsets (REMOTE_AND_HEADSET.md §11). */

/** Publication consent: true, false or "?" (not recorded). */
enum class Tri { YES, NO, UNKNOWN;
    val label: String get() = when (this) { YES -> "yes"; NO -> "no"; UNKNOWN -> "?" }

    companion object {
        fun parse(v: Any?): Tri = when (v) {
            true, "true" -> YES
            false, "false" -> NO
            else -> UNKNOWN
        }
    }
}

data class HeadsetJob(val state: String, val label: String, val started: Double)

enum class HeadsetStatus(val label: String) {
    PUBLISHING("Publishing…"), FAILED("Failed"), ON_HEADSET("On headset"), WAITING("Waiting for headset"), NOT_SENT("Not on headset")
}

data class ClassHeadset(
    val wanted: Boolean,
    val publishedVersion: String?,
    val installedVersion: String?,
    val job: HeadsetJob?,
) {
    val status: HeadsetStatus get() = when {
        job?.state == "running" -> HeadsetStatus.PUBLISHING
        // installed = published beats a finished job: an old failure must not hide a class that is on the headset
        installedVersion != null && installedVersion == publishedVersion -> HeadsetStatus.ON_HEADSET
        job?.state == "failed" -> HeadsetStatus.FAILED
        wanted -> HeadsetStatus.WAITING
        else -> HeadsetStatus.NOT_SENT
    }
}

data class ClassInfo(
    val classId: String,
    val take: String,
    val capture: String,
    val title: String,
    val subtitle: String,
    val created: Double,
    val hasSplats: Boolean,
    val leadPublication: Tri,
    val followPublication: Tri,
    val publishable: Boolean,
    val blockers: List<String>,
    val headsets: Map<String, ClassHeadset>,
)

data class InstalledClass(val classId: String, val version: String)

data class HeadsetInfo(
    val name: String,
    val tier: String,
    val created: Double,
    val revoked: Boolean,
    val lastSeen: Double?,
    val installed: List<InstalledClass>,
    val freeBytes: Long?,
)

/** Result of POST send-to-headset: 202 "publishing" or 200 "queued". */
data class SendResult(val classId: String, val headset: String, val state: String, val httpStatus: Int)

object ClassesWire {
    private fun JSONObject.str(k: String): String? = if (has(k) && !isNull(k)) optString(k) else null
    private fun JSONObject.dbl(k: String): Double? = if (has(k) && !isNull(k)) optDouble(k) else null
    private fun JSONObject.lng(k: String): Long? = if (has(k) && !isNull(k)) optLong(k) else null
    private fun JSONArray?.objs(): List<JSONObject> = if (this == null) emptyList() else List(length()) { getJSONObject(it) }
    private fun JSONArray?.strs(): List<String> = if (this == null) emptyList() else List(length()) { optString(it) }

    private fun publication(consent: JSONObject?, who: String): Tri {
        val o = consent?.optJSONObject(who) ?: return Tri.UNKNOWN
        return if (!o.has("publication") || o.isNull("publication")) Tri.UNKNOWN else Tri.parse(o.get("publication"))
    }

    fun parseClass(o: JSONObject): ClassInfo {
        val hs = o.optJSONObject("headsets")
        val heads = LinkedHashMap<String, ClassHeadset>()
        hs?.keys()?.forEach { name ->
            val h = hs.getJSONObject(name)
            val job = h.optJSONObject("job")?.let { j -> HeadsetJob(j.optString("state"), j.optString("label"), j.optDouble("started", 0.0)) }
            heads[name] = ClassHeadset(h.optBoolean("wanted"), h.str("published_version"), h.str("installed_version"), job)
        }
        val consent = o.optJSONObject("consent")
        return ClassInfo(
            classId = o.getString("class_id"),
            take = o.optString("take"),
            capture = o.optString("capture"),
            title = o.optString("title").ifEmpty { o.optString("class_id") },
            subtitle = o.optString("subtitle"),
            created = o.optDouble("created", 0.0),
            hasSplats = o.optBoolean("has_splats"),
            leadPublication = publication(consent, "lead"),
            followPublication = publication(consent, "follow"),
            publishable = o.optBoolean("publishable"),
            blockers = o.optJSONArray("blockers").strs(),
            headsets = heads,
        )
    }

    /** GET /v1/classes, newest first (sorted again here in case the server does not). */
    fun parseClasses(body: JSONObject): List<ClassInfo> =
        body.optJSONArray("classes").objs().map(::parseClass).sortedByDescending { it.created }

    fun parseHeadset(o: JSONObject) = HeadsetInfo(
        name = o.getString("name"),
        tier = o.optString("tier"),
        created = o.optDouble("created", 0.0),
        revoked = o.optBoolean("revoked"),
        lastSeen = o.dbl("last_seen"),
        installed = o.optJSONArray("installed").objs().map { InstalledClass(it.optString("class_id"), it.optString("version")) },
        freeBytes = o.lng("free_bytes"),
    )

    fun parseHeadsets(body: JSONObject): List<HeadsetInfo> = body.optJSONArray("headsets").objs().map(::parseHeadset)
}
