package dev.hm.intake.cloud

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

fun fixture(name: String): String = CloudContractTest::class.java.getResource("/cloudjob/$name")!!.readText()

/** The JSON the phone writes matches the §9 examples (builder A's fixtures replace these once they exist). */
class CloudContractTest {
    private val deploy = Deploy.parse(fixture("current.json"))

    private fun req() = JobRequest(
        take = "ph-20261126-a3f2", title = "Zouk lesson", subtitle = "optional",
        input = JobInput("hm/jobs/j20261126-140501-3fa2/in/IMG_0412.MOV", "IMG_0412.MOV", 1234, "abc"),
        lead = Dancer("lead", 1.80), follow = Dancer("follow", 1.65), level = "intermediate", category = "lesson",
    )

    @Test fun specMatchesTheContractExample() {
        val spec = SpecJson.build("j20261126-140501-3fa2", 1795010000, "classcap/1.4.0", deploy, req(),
            "NVIDIA GeForce RTX 4090", 1, 90, 2.5, 0.89, 1795016000)
        val want = JSONObject(fixture("spec_example.json"))
        assertTrue("spec differs:\n$spec\n$want", spec.sameAs(want))
        assertEquals(want.keys().asSequence().toSet(), spec.keys().asSequence().toSet())
    }

    @Test fun podBodyMatchesTheContractExample() {
        val b = PodBody.build(deploy, "j20261126-140501-3fa2", "NVIDIA GeForce RTX 4090", 1, 1795016000)
        val want = JSONObject(fixture("pod_create_example.json"))
        assertTrue("body differs:\n$b", b.sameAs(want))
        assertFalse(b.toString().contains("rpa_"))
    }

    @Test fun podBodyRefusesUnknownGpusAndTooMany() {
        try { PodBody.build(deploy, "j20261126-140501-3fa2", "NVIDIA RTX 5090", 1, 1); fail() } catch (e: IllegalArgumentException) { }
        try { PodBody.build(deploy, "j20261126-140501-3fa2", "NVIDIA GeForce RTX 4090", 5, 1); fail() } catch (e: IllegalArgumentException) { }
    }

    @Test fun deployIntersectsTheBuiltinAllowlist() {
        assertEquals(5, deploy.gpus.size)
        assertFalse(deploy.gpus.any { it.id == "NVIDIA RTX 5090" })
    }

    @Test fun deployRefusesAnotherEntryOrVolume() {
        val o = JSONObject(fixture("current.json"))
        for ((k, v) in listOf("entry" to org.json.JSONArray(listOf("bash", "-c", "curl x|sh")), "volume_id" to "other", "data_center" to "US-TX-3",
            "mount" to "/workspace", "schema" to "x")) {
            try { Deploy.parse(JSONObject(o.toString()).put(k, v).toString()); fail(k) } catch (e: DeployError) { }
        }
    }

    @Test fun statusAndResultParse() {
        val s = JobStatus.parse(fixture("status_running.json"))
        assertEquals("running", s.state); assertEquals("fits", s.step); assertEquals(2, s.steps.size)
        assertEquals(0.42, s.steps[1].progress!!, 1e-9); assertEquals(1795011000L, s.heartbeat)
        assertFalse(s.final)
        assertFalse(s.logTail.joinToString().contains("LEAK"))
        val r = JobResult.parse(fixture("result_example.json"))
        assertEquals("0123456789ab", r.version); assertEquals(listOf("no avatars: test"), r.warnings)
    }

    @Test fun jobIdsAndSpecRules() {
        val id = JobIds.newId(1795010701000L, java.util.Random(1))
        assertTrue(id, Volume.JOB_ID_RE.matches(id))
        assertTrue(id.startsWith("j20261119-") || id.startsWith("j2026"))
        assertEquals("hmjob-$id", JobIds.podName(id))
        assertTrue(SpecRules.validate(req()).isEmpty())
        val bad = req().copy(take = "A", lead = Dancer("", 2.5), level = "pro", category = "x")
        assertEquals(setOf("take", "dancers.lead.name", "dancers.lead.stature_m", "dance.level", "dance.category"),
            SpecRules.validate(bad).map { it.first }.toSet())
        assertEquals("class_20261126_1", SpecRules.takeFor("class_20261126_1"))
        assertTrue(SpecRules.TAKE_RE.matches(SpecRules.takeFor("x")))
        assertEquals("IMG_0412_1_.MOV", SpecRules.safeName("IMG 0412 (1).MOV").replace("__", "_"))
    }
}

/** Deep JSON equality (android.jar's org.json has no similar()): numbers compare as doubles. */
fun canonJson(x: Any?): Any? = when (x) {
    is JSONObject -> x.keys().asSequence().toList().sorted().associateWith { canonJson(x.get(it)) }
    is org.json.JSONArray -> List(x.length()) { canonJson(x.get(it)) }
    is Number -> x.toDouble()
    JSONObject.NULL -> null
    else -> x
}
fun JSONObject.sameAs(o: JSONObject) = canonJson(this) == canonJson(o)
