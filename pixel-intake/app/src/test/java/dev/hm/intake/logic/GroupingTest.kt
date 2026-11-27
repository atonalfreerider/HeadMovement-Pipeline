package dev.hm.intake.logic

import dev.hm.intake.model.Clip
import org.junit.Assert.assertEquals
import org.junit.Test

class GroupingTest {
    private val T0 = 1_790_000_000_000L
    private fun c(name: String, startS: Long?, durS: Long, addedS: Long = 0) =
        Clip(id = name, uri = "content://x/$name", displayName = name, size = 1, dateAddedMs = T0 + addedS * 1000,
            creationTimeMs = startS?.let { T0 + it * 1000 }, durationMs = durS * 1000)

    private fun names(g: List<List<Clip>>) = g.map { grp -> grp.map { it.displayName } }

    @Test fun overlapChainIsTransitive() {
        // a overlaps b, b overlaps c, a does not overlap c
        val g = Grouping.group(listOf(c("c", 100, 60), c("a", 0, 60), c("b", 50, 60)))
        assertEquals(listOf(listOf("a", "b", "c")), names(g))
    }

    @Test fun fiveSecondThreshold() {
        val exactly5 = Grouping.group(listOf(c("a", 0, 60), c("b", 55, 60)))
        assertEquals(1, exactly5.size)
        val under5 = Grouping.group(listOf(c("a", 0, 60), c("b", 56, 60)))
        assertEquals(listOf(listOf("a"), listOf("b")), names(under5))
        val disjoint = Grouping.group(listOf(c("a", 0, 10), c("b", 600, 10)))
        assertEquals(2, disjoint.size)
    }

    @Test fun arrivalFallbackUsesGap() {
        val clips = listOf(c("x1", null, 30, addedS = 0), c("x2", null, 30, addedS = 300), c("x3", null, 30, addedS = 300 + 601))
        assertEquals(listOf(listOf("x1", "x2"), listOf("x3")), names(Grouping.group(clips, gapMin = 10)))
        assertEquals(listOf(listOf("x1", "x2", "x3")), names(Grouping.group(clips, gapMin = 11)))
        assertEquals(3, Grouping.group(clips, gapMin = 1).size)
    }

    @Test fun mixedInputs() {
        val clips = listOf(
            c("t2", 20, 120, addedS = 5000), c("t1", 0, 120, addedS = 5001),
            c("u1", null, 10, addedS = 3000), c("t3", 10_000, 60, addedS = 4000),
        )
        val g = names(Grouping.group(clips))
        // timed group ordered by creation time; groups ordered by earliest time
        assertEquals(listOf(listOf("t1", "t2"), listOf("u1"), listOf("t3")), g)
    }

    @Test fun orderWithinGroupByCreationThenArrival() {
        val g = Grouping.group(listOf(c("b", 0, 60, addedS = 2), c("a", 0, 60, addedS = 1)))
        assertEquals(listOf(listOf("a", "b")), names(g))
    }

    @Test fun mergeSplitMoveHelpers() {
        val g = listOf(listOf("a", "b"), listOf("c"), listOf("d", "e"))
        assertEquals(listOf(listOf("a", "b", "d", "e"), listOf("c")), Grouping.merge(g, 0, 2))
        assertEquals(listOf(listOf("a", "b"), listOf("d", "e", "c")), Grouping.merge(g, 2, 1))
        assertEquals(listOf(listOf("a"), listOf("b"), listOf("c"), listOf("d", "e")), Grouping.split(g, 0, 1))
        assertEquals(g, Grouping.split(g, 0, 0))
        assertEquals(listOf(listOf("a", "b", "c"), listOf("d", "e")), Grouping.move(g, 1, 0, 0))
        assertEquals(listOf(listOf("b", "a"), listOf("c"), listOf("d", "e")), Grouping.reorder(g, 0, 0, 1))
        assertEquals(listOf(listOf("a", "b"), listOf("d", "e")), Grouping.exclude(g, 1, 0))
    }
}
