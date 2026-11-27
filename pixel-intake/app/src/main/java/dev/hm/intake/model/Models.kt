package dev.hm.intake.model

import org.json.JSONArray
import org.json.JSONObject
import java.security.MessageDigest

/** How a clip reached the phone. Wire names match the intake API `received_via`. */
enum class ReceivedVia(val wire: String) {
    QUICKSHARE("quickshare"), SHARE("share"), PICKER("picker");

    companion object {
        fun parse(s: String?): ReceivedVia = entries.firstOrNull { it.wire == s } ?: SHARE
    }
}

data class Clip(
    val id: String,
    val uri: String,
    val displayName: String,
    val size: Long,
    val dateAddedMs: Long,
    val creationTimeMs: Long? = null,
    val durationMs: Long = 0,
    val width: Int = 0,
    val height: Int = 0,
    val rotation: Int = 0,
    val fps: Double? = null,
    val codec: String? = null,
    val bitrateBps: Long? = null,
    val hasAudio: Boolean? = null,
    val receivedVia: ReceivedVia = ReceivedVia.SHARE,
    val sha256: String? = null,
    val localCopy: String? = null,
) {
    companion object {
        /** Stable id: first 32 hex chars of sha256(uri + "|" + size). Valid as an API file_id. */
        fun idFor(uri: String, size: Long): String {
            val d = MessageDigest.getInstance("SHA-256").digest("$uri|$size".toByteArray())
            return d.joinToString("") { "%02x".format(it) }.substring(0, 32)
        }

        fun fromJson(o: JSONObject) = Clip(
            id = o.getString("id"),
            uri = o.getString("uri"),
            displayName = o.optString("displayName", ""),
            size = o.optLong("size", 0),
            dateAddedMs = o.optLong("dateAddedMs", 0),
            creationTimeMs = o.optLongOrNull("creationTimeMs"),
            durationMs = o.optLong("durationMs", 0),
            width = o.optInt("width", 0),
            height = o.optInt("height", 0),
            rotation = o.optInt("rotation", 0),
            fps = o.optDoubleOrNull("fps"),
            codec = o.optStringOrNull("codec"),
            bitrateBps = o.optLongOrNull("bitrateBps"),
            hasAudio = if (o.has("hasAudio") && !o.isNull("hasAudio")) o.getBoolean("hasAudio") else null,
            receivedVia = ReceivedVia.parse(o.optStringOrNull("receivedVia")),
            sha256 = o.optStringOrNull("sha256"),
            localCopy = o.optStringOrNull("localCopy"),
        )
    }

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("uri", uri).put("displayName", displayName).put("size", size)
        .put("dateAddedMs", dateAddedMs).putOpt("creationTimeMs", creationTimeMs)
        .put("durationMs", durationMs).put("width", width).put("height", height).put("rotation", rotation)
        .putOpt("fps", fps).putOpt("codec", codec).putOpt("bitrateBps", bitrateBps).putOpt("hasAudio", hasAudio)
        .put("receivedVia", receivedVia.wire).putOpt("sha256", sha256).putOpt("localCopy", localCopy)
}

enum class BatchState(val wire: String) {
    DRAFT("draft"), UPLOADING("uploading"), COMPLETE("complete"), SUBMITTED("submitted"),
    RUNNING("running"), DONE("done"), FAILED("failed");

    companion object {
        fun parse(s: String?): BatchState = entries.firstOrNull { it.wire == s } ?: DRAFT
    }
}

data class Consent(val cloudProcessing: Boolean = false, val publication: Boolean = false) {
    fun toWire(): JSONObject = JSONObject().put("cloud_processing", cloudProcessing).put("publication", publication)
    fun toJson(): JSONObject = JSONObject().put("cloudProcessing", cloudProcessing).put("publication", publication)

    companion object {
        fun fromJson(o: JSONObject?) = if (o == null) Consent() else
            Consent(o.optBoolean("cloudProcessing"), o.optBoolean("publication"))
    }
}

data class TakeForm(
    val take: String = "",
    val leadName: String = "",
    val leadStatureM: Double? = null,
    val followName: String = "",
    val followStatureM: Double? = null,
    val level: String = "intermediate",
    val category: String = "demo",
    val date: String? = null,
    val consentLead: Consent = Consent(),
    val consentFollow: Consent = Consent(),
    val confirmedBy: String = "",
    val confirmedAtMs: Long? = null,
    val songTitle: String? = null,
    val songArtist: String? = null,
    val wifiOnly: Boolean = true,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("take", take).put("leadName", leadName).putOpt("leadStatureM", leadStatureM)
        .put("followName", followName).putOpt("followStatureM", followStatureM)
        .put("level", level).put("category", category).putOpt("date", date)
        .put("consentLead", consentLead.toJson()).put("consentFollow", consentFollow.toJson())
        .put("confirmedBy", confirmedBy).putOpt("confirmedAtMs", confirmedAtMs)
        .putOpt("songTitle", songTitle).putOpt("songArtist", songArtist).put("wifiOnly", wifiOnly)

    companion object {
        fun fromJson(o: JSONObject?): TakeForm = if (o == null) TakeForm() else TakeForm(
            take = o.optString("take", ""),
            leadName = o.optString("leadName", ""),
            leadStatureM = o.optDoubleOrNull("leadStatureM"),
            followName = o.optString("followName", ""),
            followStatureM = o.optDoubleOrNull("followStatureM"),
            level = o.optString("level", "intermediate"),
            category = o.optString("category", "demo"),
            date = o.optStringOrNull("date"),
            consentLead = Consent.fromJson(o.optJSONObject("consentLead")),
            consentFollow = Consent.fromJson(o.optJSONObject("consentFollow")),
            confirmedBy = o.optString("confirmedBy", ""),
            confirmedAtMs = o.optLongOrNull("confirmedAtMs"),
            songTitle = o.optStringOrNull("songTitle"),
            songArtist = o.optStringOrNull("songArtist"),
            wifiOnly = o.optBoolean("wifiOnly", true),
        )
    }
}

data class Batch(
    val batchId: String,
    val label: String,
    val clipIds: List<String>,
    val state: BatchState = BatchState.DRAFT,
    val form: TakeForm = TakeForm(),
    val take: String? = null,
    val jobId: String? = null,
    val createdMs: Long = 0,
    val lastError: String? = null,
    val jobLine: String? = null,
    val serverWarnings: List<String> = emptyList(),
) {
    fun toJson(): JSONObject = JSONObject()
        .put("batchId", batchId).put("label", label).put("clipIds", JSONArray(clipIds))
        .put("state", state.wire).put("form", form.toJson()).putOpt("take", take).putOpt("jobId", jobId)
        .put("createdMs", createdMs).putOpt("lastError", lastError).putOpt("jobLine", jobLine)
        .put("serverWarnings", JSONArray(serverWarnings))

    companion object {
        fun fromJson(o: JSONObject) = Batch(
            batchId = o.getString("batchId"),
            label = o.optString("label", ""),
            clipIds = o.optJSONArray("clipIds").strings(),
            state = BatchState.parse(o.optStringOrNull("state")),
            form = TakeForm.fromJson(o.optJSONObject("form")),
            take = o.optStringOrNull("take"),
            jobId = o.optStringOrNull("jobId"),
            createdMs = o.optLong("createdMs", 0),
            lastError = o.optStringOrNull("lastError"),
            jobLine = o.optStringOrNull("jobLine"),
            serverWarnings = o.optJSONArray("serverWarnings").strings(),
        )
    }
}

data class FileUpload(
    val fileId: String,
    val received: Long = 0,
    val size: Long = 0,
    val done: Boolean = false,
    val verified: Boolean = false,
    val failed: String? = null,
) {
    fun toJson(): JSONObject = JSONObject().put("fileId", fileId).put("received", received).put("size", size)
        .put("done", done).put("verified", verified).putOpt("failed", failed)

    companion object {
        fun fromJson(o: JSONObject) = FileUpload(
            o.getString("fileId"), o.optLong("received"), o.optLong("size"),
            o.optBoolean("done"), o.optBoolean("verified"), o.optStringOrNull("failed"),
        )
    }
}

data class Settings(
    /** USB profile (adb reverse). */
    val intakeUrl: String = "http://127.0.0.1:8800",
    val monitorUrl: String = "http://127.0.0.1:8790/",
    val gapMin: Int = 10,
    val wifiOnlyDefault: Boolean = true,
    val deviceName: String = "pixel",
    /** Tailscale profile: https://<host>.ts.net:8443 (intake) and https://<host>.ts.net/ (monitor); "" = not set. */
    val remoteIntakeUrl: String = "",
    val remoteMonitorUrl: String = "",
    /** "auto" (USB, then Tailscale) | "usb" | "tailscale". */
    val route: String = ROUTE_AUTO,
) {
    fun toJson(): JSONObject = JSONObject().put("intakeUrl", intakeUrl).put("monitorUrl", monitorUrl)
        .put("gapMin", gapMin).put("wifiOnlyDefault", wifiOnlyDefault).put("deviceName", deviceName)
        .put("remoteIntakeUrl", remoteIntakeUrl).put("remoteMonitorUrl", remoteMonitorUrl).put("route", route)

    companion object {
        const val ROUTE_AUTO = "auto"
        const val ROUTE_USB = "usb"
        const val ROUTE_TAILSCALE = "tailscale"
        val ROUTES = listOf(ROUTE_AUTO, ROUTE_USB, ROUTE_TAILSCALE)

        fun parseRoute(s: String?): String = s?.lowercase()?.takeIf { it in ROUTES } ?: ROUTE_AUTO

        fun fromJson(o: JSONObject?): Settings {
            val d = Settings()
            if (o == null) return d
            return Settings(
                o.optString("intakeUrl", d.intakeUrl), o.optString("monitorUrl", d.monitorUrl),
                o.optInt("gapMin", d.gapMin), o.optBoolean("wifiOnlyDefault", d.wifiOnlyDefault),
                o.optString("deviceName", d.deviceName),
                o.optString("remoteIntakeUrl", d.remoteIntakeUrl), o.optString("remoteMonitorUrl", d.remoteMonitorUrl),
                parseRoute(o.optStringOrNull("route")),
            )
        }
    }
}

// --- small org.json helpers -------------------------------------------------------------------

fun JSONObject.optStringOrNull(k: String): String? = if (has(k) && !isNull(k)) optString(k) else null
fun JSONObject.optLongOrNull(k: String): Long? = if (has(k) && !isNull(k)) optLong(k) else null
fun JSONObject.optDoubleOrNull(k: String): Double? = if (has(k) && !isNull(k)) optDouble(k) else null
fun JSONArray?.strings(): List<String> = if (this == null) emptyList() else List(length()) { getString(it) }
