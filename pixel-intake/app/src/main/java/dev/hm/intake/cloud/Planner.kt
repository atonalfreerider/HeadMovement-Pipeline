package dev.hm.intake.cloud

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/** Owner-set limits (Settings -> Cloud). null = auto from the estimate. */
data class CloudLimits(
    val maxUsdPerJob: Double? = null,
    val maxHoursPerJob: Double? = null,
    val dailyCapUsd: Double = DEFAULT_DAILY_CAP,
) {
    companion object {
        const val DEFAULT_DAILY_CAP = 25.0
        const val CEIL_USD_PER_JOB = 15.0
        const val CEIL_HOURS = 6.0
        const val BALANCE_RESERVE = 5.0
    }
}

/**
 * Plans a mono job: K = ceil(duration / chunk_s), count = min(K, 4, limits), minutes and $ per allowlisted GPU with
 * stock in EU-RO-1, ranked speed-first with the PC router's rule (cloud/base.py: $ + $20/h x hours).
 */
object Planner {
    const val TIME_VALUE_USD_PER_HR = 20.0

    data class Candidate(
        val gpu: Deploy.Gpu, val count: Int, val priceHr: Double, val estMinutes: Double, val estUsd: Double,
        val maxMinutes: Int, val maxUsd: Double, val score: Double,
    )

    data class Plan(
        val durationS: Double, val chunks: Int, val candidates: List<Candidate>, val skipped: List<String>,
        val avatars: Boolean, val splats: Boolean,
    ) {
        val best: Candidate? get() = candidates.firstOrNull()
    }

    fun chunks(durationS: Double, chunkS: Double): Int = max(1, ceil(durationS / chunkS).toInt())

    /** Wall minutes on [count] GPUs of [speed]: fixed + fits (chunks run in parallel rounds) + splats + avatars. */
    fun minutes(e: Deploy.Estimate, durationS: Double, speed: Double, count: Int, avatars: Boolean, splats: Boolean): Double {
        val k = chunks(durationS, e.chunkS)
        val rounds = ceil(k.toDouble() / count).toInt()
        val fitVideoS = min(durationS, rounds * e.chunkS)
        return e.fixedMin + e.gpuMinPerVideoS * fitVideoS / speed +
            (if (splats) e.splatMin / speed else 0.0) + (if (avatars) e.avatarsMin / speed else 0.0)
    }

    fun maxUsdFor(estUsd: Double, user: CloudLimits, deploy: Deploy): Double {
        val ceil = min(CloudLimits.CEIL_USD_PER_JOB, deploy.limits.maxUsdPerJob)
        val v = user.maxUsdPerJob ?: (estUsd * 1.5 + 1.0)
        return SpecJson.round2(min(v, ceil))
    }

    fun maxMinutesFor(estMin: Double, user: CloudLimits, deploy: Deploy): Int {
        val ceilMin = min(CloudLimits.CEIL_HOURS, deploy.limits.maxHours) * 60
        val v = user.maxHoursPerJob?.let { it * 60 } ?: (estMin * 1.5 + 20)
        return min(v, ceilMin).toInt()
    }

    /**
     * [offers] from GET /catalog/gpus (null = catalog unavailable: then no candidate, the app never guesses prices).
     * [fixedMaxUsd] keeps a confirmed max $ for every candidate (fallthrough after a 400 must not raise it).
     */
    fun plan(
        deploy: Deploy, durationS: Double, offers: List<GpuOffer>, user: CloudLimits,
        avatars: Boolean = true, splats: Boolean = true, fixedMaxUsd: Double? = null,
    ): Plan {
        val k = chunks(durationS, deploy.estimate.chunkS)
        val byId = offers.associateBy { it.id }
        val skipped = ArrayList<String>()
        val cands = ArrayList<Candidate>()
        for (g in deploy.gpus) {
            if (g.id !in GpuAllowlist.IDS) { skipped += "${g.label}: not allowlisted"; continue }
            val o = byId[g.id]
            if (o == null) { skipped += "${g.label}: not in the catalog"; continue }
            if (!o.inStock) { skipped += "${g.label}: no stock in ${Volume.DATA_CENTER}"; continue }
            val price = o.securePrice ?: run { skipped += "${g.label}: no secure price"; null } ?: continue
            var count = minOf(k, GpuAllowlist.MAX_GPUS, g.maxCount, deploy.limits.maxGpus)
            if (o.maxSecure > 0) count = min(count, o.maxSecure)
            count = max(1, count)
            val priceHr = price * count
            val m = minutes(deploy.estimate, durationS, g.speed, count, avatars, splats)
            val usd = priceHr * m / 60.0
            val maxUsd = fixedMaxUsd ?: maxUsdFor(usd, user, deploy)
            val maxMin = maxMinutesFor(m, user, deploy)
            if (usd > maxUsd) { skipped += "${g.label}: estimate $%.2f over max $%.2f".format(usd, maxUsd); continue }
            if (m > maxMin) { skipped += "${g.label}: estimate %.0f min over max %d min".format(m, maxMin); continue }
            cands += Candidate(g, count, priceHr, m, usd, maxMin, maxUsd, usd + TIME_VALUE_USD_PER_HR * m / 60.0)
        }
        cands.sortWith(compareBy({ SpecJson.round2(it.score) }, { it.estMinutes }))
        return Plan(durationS, k, cands, skipped, avatars, splats)
    }

    /** §9.3: min(start + max_minutes, start + max_usd / price_hr x 60 min) + 10 min (unix seconds). */
    fun hardCeil(startS: Long, maxMinutes: Int, maxUsd: Double, priceHr: Double): Long {
        val byTime = startS + maxMinutes * 60L
        val byUsd = if (priceHr > 0) startS + (maxUsd / priceHr * 3600.0).toLong() else byTime
        return min(byTime, byUsd) + 600
    }
}

/** Spend gates checked before every pod create (§6.3, §6.4). All must pass. */
object Gates {
    data class Input(
        val maxUsd: Double, val balance: Double?, val todaySpentUsd: Double, val committedUsd: Double,
        val dailyCapUsd: Double, val keysChecked: Boolean,
    )

    fun problems(i: Input): List<String> = buildList {
        if (!i.keysChecked) add("keys not checked: Settings -> Cloud -> Check")
        if (i.balance == null) add("balance unknown")
        else if (i.balance - CloudLimits.BALANCE_RESERVE < i.maxUsd)
            add("balance $%.2f minus the $%.0f reserve does not cover max $%.2f".format(i.balance, CloudLimits.BALANCE_RESERVE, i.maxUsd))
        val total = i.todaySpentUsd + i.committedUsd + i.maxUsd
        if (total > i.dailyCapUsd + 1e-9)
            add("daily cap $%.2f: today $%.2f spent + $%.2f committed + $%.2f this job".format(i.dailyCapUsd, i.todaySpentUsd, i.committedUsd, i.maxUsd))
    }
}

/** The phone-side watchdog (§6.2): when to delete a job pod. Pure; times in unix seconds. */
object Watchdog {
    const val STALE_S = 300L
    const val SKEW_S = 60L
    /** No status.json yet: the pod may still be pulling its image. After this long without one it counts as dead. */
    const val BOOT_GRACE_S = 900L

    enum class Trigger(val reason: String) {
        FINAL("final"), HARD_CEIL("timeout"), BUDGET("budget"), STALE("heartbeat stale"), POD_GONE("pod gone")
    }

    data class Input(
        val now: Long, val podCreated: Long, val hardCeil: Long, val maxUsd: Double, val priceHr: Double,
        val status: JobStatus?, val podMissing: Boolean,
    )

    fun costSoFar(now: Long, podCreated: Long, priceHr: Double): Double = priceHr * max(0L, now - podCreated) / 3600.0

    fun check(i: Input): Trigger? {
        val st = i.status
        if (st != null && st.final) return Trigger.FINAL
        if (i.podMissing) return Trigger.POD_GONE
        if (i.now > i.hardCeil) return Trigger.HARD_CEIL
        if (costSoFar(i.now, i.podCreated, i.priceHr) >= i.maxUsd) return Trigger.BUDGET
        val hb = st?.heartbeat
        if (hb != null) {
            if (i.now - hb > STALE_S + SKEW_S) return Trigger.STALE
        } else if (i.now - i.podCreated > BOOT_GRACE_S) return Trigger.STALE
        return null
    }
}
