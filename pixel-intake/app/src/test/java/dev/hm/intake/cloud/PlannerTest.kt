package dev.hm.intake.cloud

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PlannerTest {
    private val deploy = Deploy.parse(fixture("current.json"))
    private fun offer(id: String, price: Double, dc: String? = "HIGH") = GpuOffer(id, id, 24, price, 8, "HIGH", dc)
    private val offers = listOf(
        offer("NVIDIA GeForce RTX 4090", 0.69), offer("NVIDIA L40S", 0.86), offer("NVIDIA RTX 6000 Ada Generation", 0.77),
        offer("NVIDIA RTX A6000", 0.49), offer("NVIDIA H100 80GB HBM3", 2.69), offer("NVIDIA RTX 5090", 0.30),
    )

    @Test fun chunksAndCount() {
        assertEquals(1, Planner.chunks(20.0, 26.0))
        assertEquals(1, Planner.chunks(26.0, 26.0))
        assertEquals(3, Planner.chunks(60.0, 26.0))
        assertEquals(6, Planner.chunks(153.0, 26.0))
        val p = Planner.plan(deploy, 153.0, offers, CloudLimits())
        assertTrue(p.candidates.all { it.count == 4 })   // min(6, 4)
        assertEquals(3, Planner.plan(deploy, 60.0, offers, CloudLimits()).best!!.count)
    }

    @Test fun speedFirstWithTimeValue() {
        val p = Planner.plan(deploy, 20.0, offers, CloudLimits())
        // H100: 81.9 min, $3.67 -> score 30.97 beats L40S 105.5 min / $1.51 -> 36.7
        assertEquals("NVIDIA H100 80GB HBM3", p.best!!.gpu.id)
        assertEquals(listOf("H100", "L40S", "RTX 6000 Ada", "RTX 4090", "RTX A6000"), p.candidates.map { it.gpu.label })
        assertTrue(p.candidates.none { it.gpu.id == "NVIDIA RTX 5090" })   // not allowlisted even if cheapest
        val h = p.best!!
        assertEquals(30 + 1.3 * 20 / 1.6 + 45 / 1.6 + 12 / 1.6, h.estMinutes, 1e-6)
        assertEquals(2.69 * h.estMinutes / 60, h.estUsd, 1e-9)
    }

    @Test fun estimateModelUsesParallelRounds() {
        val e = deploy.estimate
        // 153 s, 4 GPUs: 6 chunks -> 2 rounds -> 52 s of fit video
        assertEquals(30 + 1.3 * 52 + 45 + 12, Planner.minutes(e, 153.0, 1.0, 4, true, true), 1e-9)
        assertEquals(30 + 1.3 * 20, Planner.minutes(e, 20.0, 1.0, 1, avatars = false, splats = false), 1e-9)
    }

    @Test fun limitsDefaultsAndCaps() {
        val p = Planner.plan(deploy, 20.0, offers, CloudLimits())
        val c = p.candidates.first { it.gpu.label == "RTX 4090" }
        assertEquals(SpecJson.round2(c.estUsd * 1.5 + 1), c.maxUsd, 1e-9)
        assertEquals((c.estMinutes * 1.5 + 20).toInt(), c.maxMinutes)
        // long clip on H100: $ capped at 15, minutes at 6 h
        val big = Planner.plan(deploy, 2000.0, offers, CloudLimits())
        big.candidates.forEach { assertTrue(it.maxUsd <= 15.0); assertTrue(it.maxMinutes <= 360) }
        // owner limit lowers it; estimates above it are skipped
        val low = Planner.plan(deploy, 20.0, offers, CloudLimits(maxUsdPerJob = 2.0))
        assertTrue(low.candidates.all { it.maxUsd == 2.0 && it.estUsd <= 2.0 })
        assertTrue(low.skipped.any { it.startsWith("H100") })
        // owner cannot exceed the ceilings
        assertEquals(15.0, Planner.plan(deploy, 20.0, offers, CloudLimits(maxUsdPerJob = 99.0)).best!!.maxUsd, 1e-9)
        assertTrue(Planner.plan(deploy, 20.0, offers, CloudLimits(maxHoursPerJob = 9.0)).best!!.maxMinutes <= 360)
    }

    @Test fun stockInEuRo1Only() {
        val p = Planner.plan(deploy, 20.0, offers.map { if (it.id.contains("H100")) it.copy(dcAvailability = "NONE") else if (it.id.contains("L40S")) it.copy(dcAvailability = null) else it }, CloudLimits())
        assertEquals("RTX 6000 Ada", p.best!!.gpu.label)
        assertTrue(p.skipped.any { it.contains("no stock in EU-RO-1") })
        assertNull(Planner.plan(deploy, 20.0, emptyList(), CloudLimits()).best)
    }

    @Test fun hardCeil() {
        // time bound: 90 min
        assertEquals(1000L + 90 * 60 + 600, Planner.hardCeil(1000, 90, 100.0, 1.0))
        // money bound: $1 at $2/h = 30 min
        assertEquals(1000L + 1800 + 600, Planner.hardCeil(1000, 90, 1.0, 2.0))
    }
}

class GatesTest {
    private fun i(maxUsd: Double = 3.0, bal: Double? = 50.0, spent: Double = 0.0, committed: Double = 0.0, cap: Double = 25.0, checked: Boolean = true) =
        Gates.Input(maxUsd, bal, spent, committed, cap, checked)

    @Test fun allPass() = assertTrue(Gates.problems(i()).isEmpty())
    @Test fun balanceReserve() {
        assertTrue(Gates.problems(i(bal = 8.0)).isEmpty())           // 8 - 5 >= 3
        assertEquals(1, Gates.problems(i(bal = 7.99)).size)
        assertEquals(1, Gates.problems(i(bal = null)).size)
    }
    @Test fun dailyCap() {
        assertTrue(Gates.problems(i(spent = 12.0, committed = 10.0)).isEmpty())   // 25
        assertEquals(1, Gates.problems(i(spent = 12.0, committed = 10.01)).size)
        assertEquals(1, Gates.problems(i(cap = 2.0)).size)
    }
    @Test fun keysMustBeChecked() = assertEquals(1, Gates.problems(i(checked = false)).size)
}

class WatchdogTest {
    private val st = JobStatus.parse(fixture("status_running.json"))   // heartbeat 1795011000
    private fun i(now: Long, status: JobStatus? = st, missing: Boolean = false, ceil: Long = 1795016000, maxUsd: Double = 2.5, price: Double = 0.89) =
        Watchdog.Input(now, 1795010000, ceil, maxUsd, price, status, missing)

    @Test fun healthy() = assertNull(Watchdog.check(i(1795011100)))
    @Test fun final() {
        for (s in listOf("done", "failed", "cancelled")) assertEquals(Watchdog.Trigger.FINAL, Watchdog.check(i(1795011100, st.copy(state = s))))
    }
    @Test fun staleHeartbeatWithSkew() {
        assertNull(Watchdog.check(i(1795011000 + 360)))
        assertEquals(Watchdog.Trigger.STALE, Watchdog.check(i(1795011000 + 361)))
    }
    @Test fun bootGraceWithoutStatus() {
        assertNull(Watchdog.check(i(1795010000 + 900, status = null)))
        assertEquals(Watchdog.Trigger.STALE, Watchdog.check(i(1795010000 + 901, status = null)))
    }
    @Test fun hardCeil() = assertEquals(Watchdog.Trigger.HARD_CEIL, Watchdog.check(i(1795011100, st.copy(heartbeat = 1795011100), ceil = 1795011099)))
    @Test fun budget() {
        // $0.89/h, max $0.5 -> 2022 s
        assertNull(Watchdog.check(i(1795010000 + 2000, st.copy(heartbeat = 1795012000), maxUsd = 0.5)))
        assertEquals(Watchdog.Trigger.BUDGET, Watchdog.check(i(1795010000 + 2023, st.copy(heartbeat = 1795012000), maxUsd = 0.5)))
    }
    @Test fun podGone() = assertEquals(Watchdog.Trigger.POD_GONE, Watchdog.check(i(1795011100, missing = true)))
}
