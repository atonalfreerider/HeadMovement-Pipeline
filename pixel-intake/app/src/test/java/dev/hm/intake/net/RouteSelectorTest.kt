package dev.hm.intake.net

import dev.hm.intake.model.Settings
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.ConnectException

class RouteSelectorTest {
    private val usb = "http://127.0.0.1:8800"
    private val ts = "https://hm-pc.tail1234.ts.net:8443"
    private val settings = Settings(intakeUrl = usb, remoteIntakeUrl = ts,
        monitorUrl = "http://127.0.0.1:8790/", remoteMonitorUrl = "https://hm-pc.tail1234.ts.net/")

    private var now = 1_000_000L
    private val up = mutableMapOf<String, Int>()      // url -> status; absent = connection refused
    private val calls = mutableListOf<String>()

    private val fakeHttp: (String, Int) -> Int = { url, timeout ->
        assertEquals(2_000, timeout)
        calls += url
        up[url] ?: throw ConnectException("refused")
    }
    private val sel = RouteSelector(fakeHttp, clock = { now })

    @Test fun autoOrderPrefersUsb() {
        assertEquals(listOf("usb", "tailscale"), sel.candidates(settings).map { it.name })
        up["$usb/v1/health"] = 200; up["$ts/v1/health"] = 200
        assertEquals(Route("usb", usb), sel.select(settings).route)
        assertEquals(listOf("$usb/v1/health"), calls)
    }

    @Test fun fallsBackToTailscaleWhenUsbDown() {
        up["$ts/v1/health"] = 200
        val s = sel.select(settings)
        assertEquals("tailscale", s.route!!.name)
        assertEquals("Tailscale", s.route?.label)
        assertTrue(s.reasons["usb"]!!.startsWith("Connect"))
    }

    @Test fun usbAnsweringErrorIsNotHealthy() {
        up["$usb/v1/health"] = 503; up["$ts/v1/health"] = 200
        val s = sel.select(settings)
        assertEquals("tailscale", s.route!!.name)
        assertEquals("HTTP 503", s.reasons["usb"])
    }

    @Test fun forcedRouteOnlyTriesThatOne() {
        up["$usb/v1/health"] = 200
        val forced = settings.copy(route = Settings.ROUTE_TAILSCALE)
        assertEquals(listOf("tailscale"), sel.candidates(forced).map { it.name })
        val s = sel.select(forced)
        assertNull(s.route)
        assertEquals(setOf("tailscale"), s.reasons.keys)
        assertEquals(listOf("$ts/v1/health"), calls)
        assertEquals(listOf("usb"), sel.candidates(settings.copy(route = Settings.ROUTE_USB)).map { it.name })
    }

    @Test fun emptyRemoteUrlSkipped() {
        val s = settings.copy(remoteIntakeUrl = "")
        assertEquals(listOf("usb"), sel.candidates(s).map { it.name })
        val r = sel.select(s)
        assertNull(r.route)
        assertEquals(listOf("usb"), r.reasons.keys.toList())
        // forced tailscale with no address: nothing to try
        assertEquals(emptyList<Route>(), sel.candidates(s.copy(route = "tailscale")))
        assertEquals("no address set", sel.select(s.copy(route = "tailscale")).summary)
    }

    @Test fun cachesForSixtySecondsAndInvalidates() {
        up["$usb/v1/health"] = 200
        assertEquals("usb", sel.select(settings).route!!.name)
        up.remove("$usb/v1/health"); up["$ts/v1/health"] = 200
        now += 59_000
        assertEquals("usb", sel.select(settings).route!!.name)       // cached, no probe
        assertEquals(1, calls.size)
        sel.invalidate()
        assertEquals("tailscale", sel.select(settings).route!!.name)
        now += 61_000
        up["$usb/v1/health"] = 200
        assertEquals("usb", sel.select(settings).route!!.name)       // expired: probed again in order
    }

    @Test fun cacheDropsWhenSettingsChange() {
        up["$usb/v1/health"] = 200; up["$ts/v1/health"] = 200
        assertEquals("usb", sel.select(settings).route!!.name)
        assertEquals("tailscale", sel.select(settings.copy(route = "tailscale")).route!!.name)
    }

    @Test fun monitorAcceptsAnyStatusBelow500() {
        up["http://127.0.0.1:8790/"] = 302
        assertEquals("usb", sel.select(settings, RouteSelector.Kind.MONITOR).route!!.name)
        sel.invalidate()
        up["http://127.0.0.1:8790/"] = 502
        up["https://hm-pc.tail1234.ts.net/"] = 401
        assertEquals("tailscale", sel.select(settings, RouteSelector.Kind.MONITOR).route!!.name)
        // the intake cache is separate from the monitor cache
        up["$usb/v1/health"] = 200
        assertEquals("usb", sel.select(settings).route!!.name)
    }

    @Test fun probeAllIgnoresRouteSetting() {
        up["$usb/v1/health"] = 200
        val m = sel.probeAll(settings.copy(route = "usb"))
        assertNull(m["usb"])
        assertTrue(m["tailscale"]!!.isNotEmpty())
        assertEquals("no address set", sel.probeAll(settings.copy(remoteIntakeUrl = ""))["tailscale"])
    }

    @Test fun settingsJsonBackwardCompatible() {
        val old = JSONObject("""{"intakeUrl":"http://127.0.0.1:8800","monitorUrl":"http://127.0.0.1:8790/","gapMin":12,"wifiOnlyDefault":false,"deviceName":"pixel"}""")
        val s = Settings.fromJson(old)
        assertEquals("", s.remoteIntakeUrl); assertEquals("", s.remoteMonitorUrl); assertEquals("auto", s.route)
        assertEquals(12, s.gapMin)
        val rt = Settings.fromJson(JSONObject(settings.copy(route = "tailscale").toJson().toString()))
        assertEquals(settings.copy(route = "tailscale"), rt)
        assertEquals("auto", Settings.fromJson(JSONObject("""{"route":"carrier-pigeon"}""")).route)
    }

    @Test fun realHttpAgainstFakeServer() {
        FakeIntakeServer().use { srv ->
            val real = RouteSelector()
            val s = Settings(intakeUrl = "http://127.0.0.1:1", remoteIntakeUrl = srv.baseUrl)
            assertEquals(srv.baseUrl, real.select(s).route!!.baseUrl)
        }
    }
}
