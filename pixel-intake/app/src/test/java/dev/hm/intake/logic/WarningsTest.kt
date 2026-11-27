package dev.hm.intake.logic

import dev.hm.intake.model.Clip
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WarningsTest {
    private fun c(
        id: String = "a", name: String = "IMG_0001.MOV", dur: Long = 60_000, w: Int = 1920, h: Int = 1080,
        codec: String? = "video/hevc", br: Long? = 20_000_000, audio: Boolean? = true, size: Long = 100, sha: String? = null,
    ) = Clip(id = id, uri = "u/$id", displayName = name, size = size, dateAddedMs = 0, durationMs = dur, width = w,
        height = h, codec = codec, bitrateBps = br, hasAudio = audio, sha256 = sha)

    @Test fun clean() = assertEquals(emptyList<String>(), Warnings.forClip(c(), listOf(c())))

    @Test fun short() {
        assertTrue(Warnings.SHORT in Warnings.forClip(c(dur = 4_999), emptyList()))
        assertFalse(Warnings.SHORT in Warnings.forClip(c(dur = 5_000), emptyList()))
    }

    @Test fun noAudio() {
        assertTrue(Warnings.NO_AUDIO in Warnings.forClip(c(audio = false), emptyList()))
        assertFalse(Warnings.NO_AUDIO in Warnings.forClip(c(audio = null), emptyList()))
    }

    @Test fun reencodedAvcLowBitrate() {
        assertTrue(Warnings.possiblyReencoded(c(codec = "video/avc", br = 7_000_000)))          // 1080p < 7.5M
        assertFalse(Warnings.possiblyReencoded(c(codec = "video/avc", br = 8_000_000)))
        assertTrue(Warnings.possiblyReencoded(c(codec = "video/avc", w = 3840, h = 2160, br = 19_000_000)))
        assertFalse(Warnings.possiblyReencoded(c(codec = "video/avc", w = 1280, h = 720, br = 4_000_000)))
        assertTrue(Warnings.possiblyReencoded(c(codec = "video/avc", w = 720, h = 1280, br = 3_000_000)))   // portrait
        assertFalse(Warnings.possiblyReencoded(c(codec = "video/hevc", br = 5_000_000)))                     // hevc .MOV ok
        assertFalse(Warnings.possiblyReencoded(c(codec = "video/avc", w = 640, h = 480, br = 100_000)))      // too small to judge
        assertFalse(Warnings.possiblyReencoded(c(codec = "video/avc", br = null)))
    }

    @Test fun reencodedMovAsMp4() {
        assertTrue(Warnings.possiblyReencoded(c(name = "IMG_4821.mp4", codec = "video/hevc", br = 5_000_000)))
        assertFalse(Warnings.possiblyReencoded(c(name = "IMG_4821.mp4", codec = "video/hevc", br = 9_000_000)))
        assertFalse(Warnings.possiblyReencoded(c(name = "PXL_2026.mp4", codec = "video/hevc", br = 5_000_000)))
    }

    @Test fun duplicate() {
        val a = c(id = "a", sha = "ff", size = 10)
        val b = c(id = "b", sha = "ff", size = 10)
        val d = c(id = "d", sha = "ee", size = 10)
        assertTrue(Warnings.DUPLICATE in Warnings.forClip(a, listOf(a, b, d)))
        assertFalse(Warnings.DUPLICATE in Warnings.forClip(d, listOf(a, b, d)))
        assertFalse(Warnings.DUPLICATE in Warnings.forClip(a, listOf(a)))
        val noSha = c(id = "x", sha = null, size = 10)
        assertFalse(Warnings.DUPLICATE in Warnings.forClip(noSha, listOf(noSha, c(id = "y", sha = null, size = 10))))
    }
}
