package dev.hm.intake.net

import dev.hm.intake.model.Clip
import dev.hm.intake.model.TakeForm
import org.json.JSONObject
import java.time.Instant

/** Builds wire bodies from app models, exactly per the v1 contract. */
object Wire {
    fun iso(ms: Long?): String? = ms?.let { Instant.ofEpochMilli(it).toString() }

    fun submitBody(f: TakeForm): JSONObject {
        val dance = JSONObject().put("level", f.level).put("category", f.category)
        f.date?.takeIf { it.isNotBlank() }?.let { dance.put("date", it) }
        val song: Any = if (!f.songTitle.isNullOrBlank() || !f.songArtist.isNullOrBlank())
            JSONObject().put("title", f.songTitle.orEmpty()).put("artist", f.songArtist.orEmpty()) else JSONObject.NULL
        return JSONObject()
            .put("take", f.take)
            .put("dancers", JSONObject()
                .put("lead", JSONObject().put("name", f.leadName.trim()).put("stature_m", f.leadStatureM ?: JSONObject.NULL))
                .put("follow", JSONObject().put("name", f.followName.trim()).put("stature_m", f.followStatureM ?: JSONObject.NULL)))
            .put("dance", dance)
            .put("consent", JSONObject()
                .put("lead", f.consentLead.toWire())
                .put("follow", f.consentFollow.toWire())
                .put("confirmed_by", f.confirmedBy.trim())
                .put("confirmed_at", iso(f.confirmedAtMs ?: System.currentTimeMillis())))
            .put("song", song)
    }

    fun fileSpec(c: Clip, sha256: String): IntakeClient.FileSpec = IntakeClient.FileSpec(
        fileId = c.id, name = c.displayName, size = c.size, sha256 = sha256,
        mtime = iso(c.dateAddedMs.takeIf { it > 0 }),
        durationS = c.durationMs.takeIf { it > 0 }?.let { it / 1000.0 },
        width = c.width.takeIf { it > 0 }, height = c.height.takeIf { it > 0 },
        fps = c.fps, rotation = c.rotation, codec = c.codec,
        creationTime = iso(c.creationTimeMs), receivedVia = c.receivedVia.wire,
    )
}
