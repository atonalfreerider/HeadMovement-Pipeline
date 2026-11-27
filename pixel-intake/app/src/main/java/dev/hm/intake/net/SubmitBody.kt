package dev.hm.intake.net

import dev.hm.intake.model.Clip
import dev.hm.intake.model.TakeForm
import org.json.JSONObject
import java.time.Instant

/** Builds wire bodies from app models, exactly per the v1 contract. */
object Wire {
    fun iso(ms: Long?): String? = ms?.let { Instant.ofEpochMilli(it).toString() }

    /**
     * The owner works with the dancers, who consent every time a class is filmed. Consent is recorded automatically as
     * informational metadata (all scopes true, owner_attested); nothing on the phone asks for it or gates on it.
     */
    fun ownerAttestation(atMs: Long?): JSONObject {
        fun scopes() = JSONObject().put("cloud_processing", true).put("publication", true)
        return JSONObject()
            .put("lead", scopes())
            .put("follow", scopes())
            .put("owner_attested", true)
            .put("confirmed_by", "owner")
            .put("confirmed_at", iso(atMs ?: System.currentTimeMillis()))
    }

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
            .put("consent", ownerAttestation(f.confirmedAtMs))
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
