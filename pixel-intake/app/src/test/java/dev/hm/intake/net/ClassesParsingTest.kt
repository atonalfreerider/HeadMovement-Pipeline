package dev.hm.intake.net

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class ClassesParsingTest {
    private val classesJson = """
    {"classes":[
      {"class_id":"class_20261120_1","take":"class_20261120_1","capture":"Mono_GuiJulissaH","title":"Older","subtitle":"a",
       "created":1795000000.5,"has_splats":false,
       "consent":{"lead":{"publication":true},"follow":{"publication":"?"}},
       "publishable":false,"blockers":["publication consent missing for follow","no export yet"],
       "headsets":{"quest3":{"wanted":false,"published_version":null,"installed_version":null,"job":null}}},
      {"class_id":"class_20261126_1","take":"class_20261126_1","capture":"Mono_X","title":"Newer","subtitle":"b",
       "created":1795600000.0,"has_splats":true,
       "consent":{"lead":{"publication":true},"follow":{"publication":false}},
       "publishable":true,"blockers":[],
       "headsets":{
         "quest3":{"wanted":true,"published_version":"0123456789ab","installed_version":"0123456789ab","job":null},
         "quest_b":{"wanted":true,"published_version":"0123456789ab","installed_version":"ffffffffffff","job":null},
         "quest_c":{"wanted":true,"published_version":null,"installed_version":null,"job":{"state":"running","label":"publish","started":1795600001.0}},
         "quest_d":{"wanted":true,"published_version":null,"installed_version":null,"job":{"state":"failed","label":"no splats","started":1795600002.0}}
       }}
    ]}"""

    @Test fun parsesClassInfoNewestFirst() {
        val cs = ClassesWire.parseClasses(JSONObject(classesJson))
        assertEquals(listOf("class_20261126_1", "class_20261120_1"), cs.map { it.classId })
        val old = cs[1]
        assertFalse(old.hasSplats); assertFalse(old.publishable)
        assertEquals(Tri.YES, old.leadPublication); assertEquals(Tri.UNKNOWN, old.followPublication)
        assertEquals(listOf("publication consent missing for follow", "no export yet"), old.blockers)
        val q = old.headsets.getValue("quest3")
        assertNull(q.publishedVersion); assertNull(q.installedVersion); assertNull(q.job)
        assertEquals(HeadsetStatus.NOT_SENT, q.status)
        assertEquals(1795000000.5, old.created, 1e-6)
    }

    @Test fun headsetStatuses() {
        val c = ClassesWire.parseClasses(JSONObject(classesJson))[0]
        assertEquals(Tri.NO, c.followPublication)
        assertEquals(HeadsetStatus.ON_HEADSET, c.headsets.getValue("quest3").status)
        assertEquals(HeadsetStatus.WAITING, c.headsets.getValue("quest_b").status)
        assertEquals(HeadsetStatus.PUBLISHING, c.headsets.getValue("quest_c").status)
        assertEquals(HeadsetStatus.FAILED, c.headsets.getValue("quest_d").status)
        assertEquals("Publishing…", HeadsetStatus.PUBLISHING.label)
        // an old failed job never hides a class that is on the headset
        val stale = ClassHeadset(wanted = true, publishedVersion = "0123456789ab", installedVersion = "0123456789ab",
            job = HeadsetJob("failed", "publish", 1.0))
        assertEquals(HeadsetStatus.ON_HEADSET, stale.status)
    }

    @Test fun missingConsentIsUnknown() {
        val c = ClassesWire.parseClass(JSONObject("""{"class_id":"x","created":1,"consent":{"lead":{}},"headsets":{}}"""))
        assertEquals(Tri.UNKNOWN, c.leadPublication); assertEquals(Tri.UNKNOWN, c.followPublication)
        assertEquals("x", c.title)
    }

    @Test fun parsesHeadsets() {
        val hs = ClassesWire.parseHeadsets(JSONObject("""
          {"headsets":[{"name":"quest3","tier":"quest_10k","created":1795000000.0,"revoked":false,"last_seen":null,
                        "installed":[{"class_id":"class_20261126_1","version":"0123456789ab"}],"free_bytes":null},
                       {"name":"old","tier":"quest_10k","created":1.0,"revoked":true,"last_seen":1795000100.0,
                        "installed":[],"free_bytes":12345678901}]}"""))
        assertEquals(2, hs.size)
        assertNull(hs[0].lastSeen); assertNull(hs[0].freeBytes)
        assertEquals(listOf(InstalledClass("class_20261126_1", "0123456789ab")), hs[0].installed)
        assertTrue(hs[1].revoked); assertEquals(12345678901L, hs[1].freeBytes); assertEquals(1795000100.0, hs[1].lastSeen!!, 1e-6)
    }

    @Test fun errorMapping() {
        val e = IntakeClient.toError(409, """{"error":{"code":"consent","message":"m","details":{"blockers":["publication consent missing for follow"]}}}""")
        assertTrue(e is IntakeError.ConsentBlocked)
        assertEquals(listOf("publication consent missing for follow"), (e as IntakeError.ConsentBlocked).blockers)
        val blocked = IntakeClient.toError(409, """{"error":{"code":"blocked","message":"m","details":{"blockers":["no film"]}}}""")
        assertTrue(blocked is IntakeError.ConsentBlocked)
        assertEquals(listOf("no film"), (blocked as IntakeError.ConsentBlocked).blockers)
        assertTrue(IntakeClient.toError(403, """{"error":{"code":"scope","message":"headset token"}}""") is IntakeError.Scope)
        val other = IntakeClient.toError(403, """{"error":{"code":"forbidden","message":"guard"}}""")
        assertTrue(other is IntakeError.ServerError)
        val conflict = IntakeClient.toError(409, """{"error":{"code":"offset_mismatch","message":"m","details":{"received":5}}}""")
        assertEquals(5L, (conflict as IntakeError.Conflict).received)
    }

    // --- against the fake server -----------------------------------------------------------------

    private val server = FakeIntakeServer().apply {
        addHeadset("quest3")
        addClass("class_a", 100.0, publishable = false, blockers = listOf("publication consent missing for follow"))
        addClass("class_b", 200.0)
        addClass("class_c", 150.0, published = "0123456789ab")
    }
    private val client = IntakeClient(server.baseUrl, { server.token }, 2000, 5000)

    @After fun tearDown() = server.close()

    @Test fun clientListsAndSends() {
        assertEquals(listOf("class_b", "class_c", "class_a"), client.listClasses().map { it.classId })
        assertEquals("quest3", client.listHeadsets().single().name)

        val pub = client.sendToHeadset("class_b", "quest3")
        assertEquals(202, pub.httpStatus); assertEquals("publishing", pub.state)
        val b = client.listClasses().first { it.classId == "class_b" }.headsets.getValue("quest3")
        assertTrue(b.wanted); assertEquals(HeadsetStatus.PUBLISHING, b.status)

        val q = client.sendToHeadset("class_c", "quest3")
        assertEquals(200, q.httpStatus); assertEquals("queued", q.state)
        assertEquals(HeadsetStatus.WAITING, client.listClasses().first { it.classId == "class_c" }.headsets.getValue("quest3").status)

        try { client.sendToHeadset("class_a", "quest3"); fail() } catch (e: IntakeError.ConsentBlocked) {
            assertEquals(listOf("publication consent missing for follow"), e.blockers)
        }
        try { client.sendToHeadset("nope", "quest3"); fail() } catch (e: IntakeError.ServerError) {
            assertEquals(404, e.status); assertEquals("unknown_class", e.code)
        }
        try { client.sendToHeadset("class_b", "quest9"); fail() } catch (e: IntakeError.ServerError) {
            assertEquals("unknown_headset", e.code)
        }

        assertFalse(client.removeFromHeadset("class_b", "quest3"))
        assertFalse(client.listClasses().first { it.classId == "class_b" }.headsets.getValue("quest3").wanted)
        assertEquals(listOf("POST class_b/quest3", "POST class_c/quest3", "POST class_a/quest3", "POST class_b/quest9", "DELETE class_b/quest3"),
            server.headsetCalls)
    }
}
