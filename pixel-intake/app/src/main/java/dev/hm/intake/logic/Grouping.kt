package dev.hm.intake.logic

import dev.hm.intake.model.Clip

/**
 * Groups clips into takes.
 *
 * - Clips with a creation time: two clips are linked when their [start, start+duration] intervals overlap by at least
 *   [MIN_OVERLAP_MS]; groups are the connected components (transitive).
 * - Clips without a creation time are grouped by arrival time (dateAdded): a new group starts after a gap longer
 *   than gapMin minutes.
 * - Within a group: by creation time, then arrival. Groups are ordered by their earliest time.
 */
object Grouping {
    const val MIN_OVERLAP_MS = 5_000L

    fun overlapMs(a: Clip, b: Clip): Long {
        val sa = a.creationTimeMs ?: return 0
        val sb = b.creationTimeMs ?: return 0
        val lo = maxOf(sa, sb)
        val hi = minOf(sa + a.durationMs, sb + b.durationMs)
        return hi - lo
    }

    fun group(clips: List<Clip>, gapMin: Int = 10): List<List<Clip>> {
        val timed = clips.filter { it.creationTimeMs != null }
        val untimed = clips.filter { it.creationTimeMs == null }

        // union-find over timed clips
        val parent = IntArray(timed.size) { it }
        fun find(x: Int): Int {
            var r = x
            while (parent[r] != r) r = parent[r]
            var c = x
            while (parent[c] != r) { val n = parent[c]; parent[c] = r; c = n }
            return r
        }
        for (i in timed.indices) for (j in i + 1 until timed.size) {
            if (overlapMs(timed[i], timed[j]) >= MIN_OVERLAP_MS) {
                val ri = find(i); val rj = find(j)
                if (ri != rj) parent[ri] = rj
            }
        }
        val timedGroups = timed.indices.groupBy { find(it) }.values.map { idx -> idx.map { timed[it] } }

        val gapMs = gapMin.coerceAtLeast(0) * 60_000L
        val arrivalGroups = mutableListOf<MutableList<Clip>>()
        var last: Long? = null
        for (c in untimed.sortedWith(compareBy({ it.dateAddedMs }, { it.displayName }))) {
            if (last == null || c.dateAddedMs - last > gapMs) arrivalGroups += mutableListOf<Clip>()
            arrivalGroups.last() += c
            last = c.dateAddedMs
        }

        return (timedGroups + arrivalGroups)
            .map { sortWithin(it) }
            .sortedBy { g -> g.minOf { it.creationTimeMs ?: it.dateAddedMs } }
    }

    fun sortWithin(g: List<Clip>): List<Clip> =
        g.sortedWith(compareBy<Clip>({ it.creationTimeMs ?: Long.MAX_VALUE }, { it.dateAddedMs }, { it.displayName }))

    /** Merge group [j] into group [i] (order inside kept by [sortWithin]). */
    fun <T> merge(groups: List<List<T>>, i: Int, j: Int): List<List<T>> {
        require(i in groups.indices && j in groups.indices)
        if (i == j) return groups
        val merged = groups[i] + groups[j]
        val lo = minOf(i, j)
        return groups.filterIndexed { k, _ -> k != i && k != j }.toMutableList().apply { add(lo, merged) }
    }

    /** Split group [g] so that items from [at] onward form a new group placed right after it. */
    fun <T> split(groups: List<List<T>>, g: Int, at: Int): List<List<T>> {
        require(g in groups.indices)
        val grp = groups[g]
        if (at <= 0 || at >= grp.size) return groups
        return groups.toMutableList().apply {
            set(g, grp.subList(0, at).toList())
            add(g + 1, grp.subList(at, grp.size).toList())
        }
    }

    /** Move item [idx] of group [from] into group [to] at [toIdx] (end when null). Empty groups are dropped. */
    fun <T> move(groups: List<List<T>>, from: Int, idx: Int, to: Int, toIdx: Int? = null): List<List<T>> {
        require(from in groups.indices && to in groups.indices && idx in groups[from].indices)
        val out = groups.map { it.toMutableList() }.toMutableList()
        val item = out[from].removeAt(idx)
        val target = out[to]
        target.add((toIdx ?: target.size).coerceIn(0, target.size), item)
        return out.filter { it.isNotEmpty() }
    }

    /** Reorder within a group (camera order). */
    fun <T> reorder(groups: List<List<T>>, g: Int, from: Int, to: Int): List<List<T>> = move(groups, g, from, g, to)

    /** Remove an item from a group (exclude). Empty groups are dropped. */
    fun <T> exclude(groups: List<List<T>>, g: Int, idx: Int): List<List<T>> {
        val out = groups.map { it.toMutableList() }.toMutableList()
        out[g].removeAt(idx)
        return out.filter { it.isNotEmpty() }
    }
}
