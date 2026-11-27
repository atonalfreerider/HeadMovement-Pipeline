package dev.hm.intake.cloud

import dev.hm.intake.net.ByteArraySource
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.time.ZoneOffset
import kotlin.random.Random

class JobEngineTest {
    @get:Rule val tmp = TemporaryFolder()
    private lateinit var s3: FakeS3
    private lateinit var rp: FakeRunpod
    private lateinit var engine: JobEngine
    private lateinit var repo: JobRepo
    private var now = 1795010000_000L
    private var limits = CloudLimits()
    private var checked = true
    private val video = Random(7).nextBytes(10_000)

    @Before fun setUp() {
        s3 = FakeS3(); rp = FakeRunpod()
        s3.objects[JobEngine.CURRENT_KEY] = fixture("current.json").toByteArray()
        repo = JobRepo(tmp.newFile("jobs.json").also { it.delete() })
        engine = JobEngine(
            S3Client({ S3Creds(s3.accessKey, s3.secretKey) }, s3.baseUrl, sleeper = {}, clock = { now }),
            RunpodClient({ rp.key }, rp.baseUrl, sleeper = {}), repo, { limits }, { checked }, "classcap/test",
            nowMs = { now }, zone = ZoneOffset.UTC, partSize = 4096,
        )
    }
    @After fun tearDown() { s3.close(); rp.close() }

    private fun req() = JobRequest("class_20261126_1", "Zouk", null, JobInput("", "IMG_1.MOV", video.size.toLong(), SigV4.sha256Hex(video)),
        Dancer("Lucas", 1.8), Dancer("Luiza", 1.65), "professional", "demo")

    private fun newJob(duration: Double = 20.0): CloudJob {
        val d = engine.readDeploy()
        return engine.newJob(d, engine.plan(d, duration), req(), "b1", "c1")
    }

    private fun submitted(): CloudJob {
        val j = newJob()
        engine.submit(j.jobId, ByteArraySource(video))
        return repo[j.jobId]!!
    }

    private fun status(j: CloudJob, state: String, hb: Long = now / 1000, extra: (JSONObject) -> Unit = {}) {
        val o = JSONObject(fixture("status_running.json")).put("job_id", j.jobId).put("state", state).put("heartbeat", hb).put("pod_id", j.podId)
        extra(o)
        s3.objects["hm/jobs/${j.jobId}/status.json"] = o.toString().toByteArray()
    }

    @Test fun submitUploadsThenSpecThenCreatesThenPodJson() {
        val j = submitted()
        val pre = "hm/jobs/${j.jobId}/"
        assertArrayEquals(video, s3.objects[pre + "in/IMG_1.MOV"])
        val spec = JSONObject(s3.objects[pre + "spec.json"]!!.toString(Charsets.UTF_8))
        assertEquals("mono", spec.getString("route"))
        assertEquals(pre + "in/IMG_1.MOV", spec.getJSONArray("inputs").getJSONObject(0).getString("key"))
        assertEquals("NVIDIA H100 80GB HBM3", spec.getJSONObject("gpu").getString("id"))
        val lim = spec.getJSONObject("limits")
        assertEquals(j.hardCeil, lim.getLong("hard_ceil"))
        assertEquals(Planner.hardCeil(now / 1000, lim.getInt("max_minutes"), lim.getDouble("max_usd"), lim.getDouble("price_hr")), j.hardCeil)
        val body = rp.createBodies.single()
        assertEquals(j.hardCeil.toString(), body.getJSONObject("env").getString("HM_HARD_CEIL"))
        assertEquals("hmjob-${j.jobId}", body.getString("name"))
        val pod = JSONObject(s3.objects[pre + "pod.json"]!!.toString(Charsets.UTF_8))
        assertEquals(j.podId, pod.getString("pod_id")); assertEquals(2.69, pod.getDouble("price_hr"), 1e-9)
        assertEquals("starting", j.state)
        // order on the volume: input parts, then spec.json, then pod.json
        val puts = s3.log.filter { it.startsWith("PUT") || it.startsWith("POST") }
        assertTrue(puts.indexOfLast { it.contains("in/IMG_1.MOV") } < puts.indexOfFirst { it.contains("spec.json") })
        assertTrue(puts.indexOfFirst { it.contains("spec.json") } < puts.indexOfFirst { it.contains("pod.json") })
    }

    @Test fun noStockFallsThroughTheAllowlistAndRewritesSpec() {
        rp.noStock += "NVIDIA H100 80GB HBM3"
        val j = submitted()
        assertEquals(listOf("NVIDIA H100 80GB HBM3", "NVIDIA L40S"), rp.createBodies.map { it.getJSONObject("gpu").getString("id") })
        assertEquals("NVIDIA L40S", j.gpuId)
        val spec = JSONObject(s3.objects["hm/jobs/${j.jobId}/spec.json"]!!.toString(Charsets.UTF_8))
        assertEquals("NVIDIA L40S", spec.getJSONObject("gpu").getString("id"))
        assertEquals(0.86, spec.getJSONObject("limits").getDouble("price_hr"), 1e-9)
    }

    @Test fun allOutOfStockFailsWithoutAPod() {
        rp.noStock += GpuAllowlist.IDS
        val j = submitted()
        assertEquals("failed", j.state); assertTrue(j.message!!.contains("no stock"))
        assertTrue(rp.pods.isEmpty())
    }

    @Test fun balanceGateBlocksCreate() {
        rp.balance = 6.0
        val j = submitted()
        assertEquals("failed", j.state); assertTrue(j.message!!, j.message!!.contains("balance"))
        assertTrue(rp.createBodies.isEmpty())
    }

    @Test fun dailyCapGateCountsSpentAndCommitted() {
        limits = CloudLimits(dailyCapUsd = 10.0)
        val a = submitted()                      // commits its max $ (~6.5)
        assertEquals("starting", a.state)
        val b = submitted()
        assertEquals("failed", b.state); assertTrue(b.message!!.contains("daily cap"))
        assertEquals(1, rp.createBodies.size)
    }

    @Test fun uncheckedKeysBlockCreate() {
        checked = false
        assertEquals("failed", submitted().state)
        assertTrue(rp.createBodies.isEmpty())
    }

    @Test fun lostCreateAnswerAdoptsThePod() {
        rp.createThen503 = 1
        val j = submitted()
        assertEquals(1, rp.pods.size); assertEquals(rp.pods.keys.single(), j.podId)
        assertEquals("starting", j.state)
    }

    @Test fun resubmitAfterCrashAdoptsExistingPod() {
        val j = newJob()
        val pod = rp.addPod("hmjob-${j.jobId}")
        engine.submit(j.jobId, ByteArraySource(video))
        assertEquals(pod.getString("id"), repo[j.jobId]!!.podId)
        assertTrue(rp.createBodies.isEmpty())
    }

    @Test fun pollFollowsStatus() {
        val j = submitted()
        now += 60_000
        status(j, "running")
        val o = engine.poll(j.jobId)!!
        assertNull(o.trigger)
        assertEquals("running", o.job.state); assertEquals("fits", o.job.status!!.step)
        assertEquals(1, rp.pods.size)
    }

    @Test fun watchdogFinalDeletesPodAndFetchesResult() {
        val j = submitted()
        s3.objects["hm/jobs/${j.jobId}/result.json"] = fixture("result_example.json").toByteArray()
        now += 3600_000
        status(j, "done")
        val o = engine.poll(j.jobId)!!
        assertEquals(Watchdog.Trigger.FINAL, o.trigger)
        assertTrue(o.deleted); assertTrue(o.becameDone)
        assertEquals("done", o.job.state); assertNotNull(o.job.result)
        assertTrue(rp.pods.isEmpty())
        assertEquals(0.42, repo[j.jobId]!!.costActual!!, 1e-9)    // actual cost recorded from /billing/pods
        assertFalse(repo[j.jobId]!!.active)
    }

    @Test fun watchdogStaleHeartbeat() {
        val j = submitted()
        now += 600_000
        status(j, "running", hb = now / 1000 - 361)
        val o = engine.poll(j.jobId)!!
        assertEquals(Watchdog.Trigger.STALE, o.trigger)
        assertEquals("failed", o.job.state); assertTrue(rp.pods.isEmpty())
    }

    @Test fun watchdogNoStatusAfterBootGrace() {
        val j = submitted()
        now += 899_000
        assertNull(engine.poll(j.jobId)!!.trigger)
        now += 2_000
        assertEquals(Watchdog.Trigger.STALE, engine.poll(j.jobId)!!.trigger)
        assertTrue(rp.pods.isEmpty())
    }

    @Test fun watchdogHardCeil() {
        val j = submitted()
        now = (j.hardCeil!! + 1) * 1000
        status(j, "running")
        rp.pods.values.single().put("cost", 0.0001)   // keep the budget trigger out of the way
        val o = engine.poll(j.jobId)!!
        assertEquals(Watchdog.Trigger.HARD_CEIL, o.trigger)
        assertTrue(o.job.message!!.startsWith("timeout")); assertTrue(rp.pods.isEmpty())
    }

    @Test fun watchdogBudget() {
        val j = submitted()
        // the pod turns out pricier than planned: $20/h, max ~6.5 $ -> about 20 min
        rp.pods.values.single().put("cost", 20.0)
        now += 25 * 60_000
        status(j, "running")
        val o = engine.poll(j.jobId)!!
        assertEquals(Watchdog.Trigger.BUDGET, o.trigger)
        assertTrue(o.job.message!!.startsWith("budget")); assertTrue(rp.pods.isEmpty())
    }

    @Test fun watchdogPodGone() {
        val j = submitted()
        rp.pods.clear()
        now += 60_000
        status(j, "running")
        val o = engine.poll(j.jobId)!!
        assertEquals(Watchdog.Trigger.POD_GONE, o.trigger)
        assertEquals("failed", o.job.state)
    }

    @Test fun s3OutageDoesNotKillAHealthyPodAsStale() {
        val j = submitted()
        now += 60_000
        status(j, "running")
        engine.poll(j.jobId)
        now += 30 * 60_000
        s3.fail503 = 1000
        val o = engine.poll(j.jobId)!!
        assertNull(o.trigger)
        assertEquals(1, rp.pods.size)
    }

    @Test fun cancelWritesCancelThenDeletes() {
        val j = submitted()
        engine.cancel(j.jobId)
        assertNotNull(s3.objects["hm/jobs/${j.jobId}/cancel"])
        assertTrue(rp.pods.isEmpty())
        assertEquals("cancelled", repo[j.jobId]!!.state)
        val iCancel = s3.log.indexOfFirst { it.endsWith("/cancel") }
        assertTrue(iCancel >= 0)
        assertTrue(rp.log.last().startsWith("DELETE /pods/"))
    }

    @Test fun retryReusesTheUploadedInput() {
        rp.noStock += GpuAllowlist.IDS
        val j = submitted()
        assertEquals("failed", j.state)
        rp.noStock.clear()
        now += 60_000
        val r = engine.retry(j.jobId)
        assertNotEquals(j.jobId, r.jobId)
        assertFalse(r.needsUpload)
        engine.submit(r.jobId, null)
        val done = repo[r.jobId]!!
        assertEquals("starting", done.state)
        val spec = JSONObject(s3.objects["hm/jobs/${r.jobId}/spec.json"]!!.toString(Charsets.UTF_8))
        assertEquals(r.jobId, spec.getString("job_id"))
        assertEquals("hm/jobs/${j.jobId}/in/IMG_1.MOV", spec.getJSONArray("inputs").getJSONObject(0).getString("key"))
        assertNull(s3.objects["hm/jobs/${r.jobId}/in/IMG_1.MOV"])
    }

    @Test fun sweepDeletesOrphansOnly() {
        val live = submitted()
        val fin = submitted().also { engine.cancel(it.jobId) }
        val orphan = rp.addPod("hmjob-j20261101-000000-abcd")      // unknown job
        val finished = rp.addPod("hmjob-${fin.jobId}")             // job is final
        val dup = rp.addPod("hmjob-${live.jobId}")                 // second pod of a live job
        val other = rp.addPod("my-dev-box")
        val r = engine.sweep()
        val left = rp.pods.keys
        assertTrue(live.podId in left)
        assertTrue(other.getString("id") in left)
        assertFalse(orphan.getString("id") in left); assertFalse(finished.getString("id") in left); assertFalse(dup.getString("id") in left)
        assertEquals(3, r.deleted.size)
    }

    @Test fun multipartUploadResumesAcrossSubmitCalls() {
        val j = newJob()
        s3.failPartAlways = 2
        runCatching { engine.submit(j.jobId, ByteArraySource(video)) }
        val st = repo[j.jobId]!!.upload
        assertNotNull(st); assertEquals(setOf(1), st!!.etags.keys)
        s3.failPartAlways = null
        s3.log.clear()
        engine.submit(j.jobId, ByteArraySource(video))
        assertArrayEquals(video, s3.objects["hm/jobs/${j.jobId}/in/IMG_1.MOV"])
        assertFalse(s3.log.any { it.contains("partNumber=1&") || it.endsWith("partNumber=1") })
        assertEquals("starting", repo[j.jobId]!!.state)
    }

    @Test fun repoPersists() {
        val j = submitted()
        val again = JobRepo(java.io.File(tmp.root, "jobs.json"))
        assertEquals(j, again[j.jobId])
    }

    @Test fun orchestratorPodBodyUsesSecretRefsAndNoPlaintext() {
        val d = engine.readDeploy()
        val body = PodBody.buildOrchestrator(d, "j20261126-140501-3fa2", 1800000000L)
        assertEquals("CPU", body.getString("computeType"))
        assertEquals("bash", body.getJSONArray("cmd").getString(0))
        assertEquals("/hmvol/hm/bin/orch_entry.sh", body.getJSONArray("cmd").getString(1))
        val env = body.getJSONObject("env")
        assertEquals("router", env.getString("HM_EXEC"))
        assertEquals("{{ RUNPOD_SECRET_hm_colab_oauth }}", env.getString("HM_CRED_COLAB_OAUTH"))
        assertEquals("{{ RUNPOD_SECRET_hm_hf_token }}", env.getString("HM_CRED_HF_TOKEN"))
        assertEquals("{{ RUNPOD_SECRET_hm_rclone_drive }}", env.getString("HM_CRED_RCLONE_DRIVE"))
    }

    @Test fun specRulesRejectTraversalAndLongFields() {
        assertEquals("a_b.mov", SpecRules.safeName("../--a..b.mov"))
        val bad = JobRequest("ph-20261126-a3f2", "x".repeat(121), null,
            JobInput("", "..bad.mov", 10, "a".repeat(64)),
            Dancer("Lead", 1.80), Dancer("Follow", 1.65), "intermediate", "lesson")
        val errs = SpecRules.validate(bad).map { it.first }
        assertTrue("title" in errs && "inputs.name" in errs)
    }
}
