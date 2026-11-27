package dev.hm.intake.logic

import dev.hm.intake.model.Clip

/** Client-side clip warnings; wording matches the intake server's `complete` warnings where they overlap. */
object Warnings {
    const val SHORT = "under 5 s"
    const val NO_AUDIO = "no audio (excluded when 2 or more cameras)"
    const val REENCODED = "possibly re-encoded"
    const val DUPLICATE = "duplicate"

    /** Expected bitrate for a camera original, by the short side of the frame. Null when too small to judge. */
    fun expectedBitrateBps(width: Int, height: Int): Long? {
        val short = minOf(width, height)
        return when {
            short >= 2160 -> 40_000_000L
            short >= 1080 -> 15_000_000L
            short >= 720 -> 7_000_000L
            else -> null
        }
    }

    private val IPHONE_NAME = Regex("^IMG_\\d+\\.", RegexOption.IGNORE_CASE)

    /** An iPhone-style name (IMG_1234) arriving as .mp4: iPhones record .MOV, so this was likely transcoded. */
    fun expectedMovArrivedAsMp4(name: String): Boolean =
        IPHONE_NAME.containsMatchIn(name) && name.lowercase().endsWith(".mp4")

    fun isAvc(codec: String?): Boolean {
        val c = codec?.lowercase() ?: return false
        return c.contains("avc") || c.contains("h264")
    }

    fun possiblyReencoded(c: Clip): Boolean {
        val br = c.bitrateBps ?: return false
        val exp = expectedBitrateBps(c.width, c.height) ?: return false
        val low = br < exp / 2
        return low && (isAvc(c.codec) || expectedMovArrivedAsMp4(c.displayName))
    }

    fun forClip(c: Clip, all: List<Clip>): List<String> = buildList {
        if (c.durationMs in 1 until 5_000) add(SHORT)
        if (c.hasAudio == false) add(NO_AUDIO)
        if (possiblyReencoded(c)) add(REENCODED)
        if (c.sha256 != null && all.any { it.id != c.id && it.size == c.size && it.sha256 == c.sha256 }) add(DUPLICATE)
    }
}
