package dev.hm.intake.cloud

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test

class RunpodClientTest {
    private lateinit var rp: FakeRunpod
    private lateinit var c: RunpodClient
    private val sleeps = ArrayList<Long>()
    private val deploy = Deploy.parse(fixture("current.json"))
    private val id = "j20261126-140501-3fa2"

    @Before fun setUp() { rp = FakeRunpod(); c = RunpodClient({ rp.key }, rp.baseUrl, sleeper = { sleeps += it }) }
    @After fun tearDown() = rp.close()

    private fun body(gpu: String = "NVIDIA GeForce RTX 4090") = PodBody.build(deploy, id, gpu, 1, 1795016000)

    @Test fun createSendsExactlyTheContractBody() {
        val p = c.createPod(body())
        assertEquals("hmjob-$id", p.name)
        assertTrue(rp.createBodies.single().sameAs(org.json.JSONObject(fixture("pod_create_example.json"))))
        assertEquals(0.69, p.costPerHr, 1e-9)
    }

    @Test fun noStockIs400() {
        rp.noStock += "NVIDIA GeForce RTX 4090"
        try { c.createPod(body()); fail() } catch (e: RunpodError.NoStock) { assertEquals("NVIDIA GeForce RTX 4090", e.gpuId) }
        assertEquals(1, rp.createBodies.size)
    }

    @Test fun balanceIs402() {
        rp.create402 = true
        try { c.createPod(body()); fail() } catch (e: RunpodError.Balance) { }
    }

    @Test fun honoursRetryAfterOn429() {
        rp.create429 = 1
        c.createPod(body())
        assertEquals(2000L, sleeps.first())
        assertEquals(2, rp.createBodies.size)
    }

    @Test fun lostCreateAnswerIsFoundByNameBeforeAnyRetry() {
        rp.createThen503 = 1
        val p = c.createPod(body())
        assertEquals(1, rp.createBodies.size)       // never created twice
        assertEquals(1, rp.pods.size)
        assertEquals("hmjob-$id", p.name)
        val i503 = rp.log.indexOfFirst { it == "POST /pods" }
        assertEquals("GET /pods", rp.log[i503 + 1])
    }

    @Test fun real5xxRetriesAfterListing() {
        rp.create5xxNoPod = 2
        c.createPod(body())
        assertEquals(3, rp.createBodies.size)
        assertEquals(listOf("POST /pods", "GET /pods", "POST /pods", "GET /pods", "POST /pods"), rp.log)
    }

    @Test fun deleteFallsBackToTerminate() {
        val p = rp.addPod("hmjob-$id")
        rp.failDeletes = 1
        assertTrue(c.deletePod(p.getString("id"), "hmjob-$id"))
        assertTrue(rp.log.any { it.endsWith("/action") })
        assertTrue(rp.pods.isEmpty())
    }

    @Test fun refusesToDeleteOtherPods() {
        val p = rp.addPod("my-dev-box")
        try { c.deletePod(p.getString("id"), "my-dev-box"); fail() } catch (e: IllegalArgumentException) { }
        assertEquals(1, rp.pods.size)
    }

    @Test fun listsWithPaginationAndFiltersJobPods() {
        rp.pageSize = 2
        repeat(3) { rp.addPod("hmjob-j20261126-14050$it-3fa2") }
        rp.addPod("other")
        assertEquals(4, c.listPods().size)
        assertEquals(3, c.listJobPods().size)
        assertEquals("j20261126-140500-3fa2", c.listJobPods().minBy { it.name }.jobId)
    }

    @Test fun getBalanceCatalogBilling() {
        assertEquals(50.0, c.balance(), 1e-9)
        val cat = c.gpuCatalog()
        val g = cat.first { it.id == "NVIDIA L40S" }
        assertEquals("HIGH", g.dcAvailability); assertTrue(g.inStock); assertEquals(0.86, g.securePrice!!, 1e-9)
        assertEquals(0.42, c.podCost("pod9")!!, 1e-9)
        assertNull(c.getPod("nope"))
        assertTrue(rp.log.any { it.startsWith("GET /catalog/gpus?include=AVAILABILITY&product=POD") })
    }

    @Test fun badKeyIsUnauthorizedAndNotEchoed() {
        val bad = RunpodClient({ "rpa_wrongwrongwrong" }, rp.baseUrl, sleeper = {})
        try { bad.balance(); fail() } catch (e: RunpodError.Unauthorized) { assertFalse(e.message!!.contains("wrongwrong")) }
    }
}
