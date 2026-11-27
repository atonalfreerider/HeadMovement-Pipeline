package dev.hm.intake.auth

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class PairingTest {
    private val tok = "Ab9_-".repeat(9)   // 45 url-safe chars

    private fun bad(s: String) {
        try { Pairing.parse(s); fail("accepted: $s") } catch (e: Pairing.PairingError) { }
    }

    @Test fun parsesLocal() {
        val p = Pairing.parse("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=$tok&d=pixel")
        assertEquals("http://127.0.0.1:8800", p.baseUrl)
        assertEquals(tok, p.token)
        assertEquals("pixel", p.device)
    }

    @Test fun parsesHttpsAndTrimsWhitespace() {
        val p = Pairing.parse("  hmintake://pair?u=https%3A%2F%2Fpc.tail1234.ts.net%3A8443%2F&t=$tok&d=my%20phone\n")
        assertEquals("https://pc.tail1234.ts.net:8443", p.baseUrl)
        assertEquals("my phone", p.device)
    }

    @Test fun defaultsDevice() = assertEquals("pixel", Pairing.parse("hmintake://pair?u=http%3A%2F%2Flocalhost%3A8800&t=$tok").device)

    @Test fun rejectsHttpToRemoteHost() = bad("hmintake://pair?u=http%3A%2F%2F192.168.1.5%3A8800&t=$tok")

    @Test fun rejectsOtherSchemes() {
        bad("hmintake://pair?u=ftp%3A%2F%2F127.0.0.1&t=$tok")
        bad("https://pair?u=http%3A%2F%2F127.0.0.1&t=$tok")
        bad("hmintake://other?u=http%3A%2F%2F127.0.0.1&t=$tok")
    }

    @Test fun tokenRules() {
        bad("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=${"a".repeat(42)}")
        bad("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=${"a".repeat(65)}")
        bad("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=${"a".repeat(42)}%2B")
        Pairing.parse("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=${"a".repeat(43)}")
        Pairing.parse("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=${"a".repeat(64)}")
        bad("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800")
        bad("hmintake://pair")
    }

    @Test fun baseUrlCheck() {
        assertTrue(Pairing.isValidBaseUrl("http://10.0.2.2:8800"))
        assertTrue(Pairing.isValidBaseUrl("https://example.ts.net:8443"))
        assertFalse(Pairing.isValidBaseUrl("http://example.ts.net"))
        assertFalse(Pairing.isValidBaseUrl("not a url"))
    }

    @Test fun loopbackOnlyForDeepLinks() {
        assertTrue(Pairing.isLoopback("http://127.0.0.1:8800"))
        assertTrue(Pairing.isLoopback("http://LOCALHOST:8800"))
        assertFalse(Pairing.isLoopback("https://evil.example"))
        assertFalse(Pairing.isLoopback("https://127.0.0.1.evil.example"))
        assertFalse(Pairing.isLoopback("not a url"))
        assertEquals("evil.example", Pairing.hostOf("https://evil.example"))
        assertEquals("127.0.0.1:8800", Pairing.hostOf("http://127.0.0.1:8800"))
    }

    @Test fun tailscaleLinkFillsRemoteSlot() {
        val p = Pairing.parse("hmintake://pair?u=https%3A%2F%2Fhm-pc.tail1234.ts.net%3A8443&t=$tok&d=pixel")
        assertEquals(Pairing.Slot.TAILSCALE, Pairing.slotFor(p.baseUrl))
        assertEquals(Pairing.Slot.USB, Pairing.slotFor("http://127.0.0.1:8800"))
    }

    @Test fun nonTsNetHttpsRefusedForRemoteSlot() {
        try { Pairing.slotFor("https://intake.example.com:8443"); fail() } catch (e: Pairing.PairingError) { }
        assertFalse(Pairing.isValidRemoteBaseUrl("https://intake.example.com"))
        assertFalse(Pairing.isValidRemoteBaseUrl("http://hm-pc.tail1234.ts.net:8443"))   // https only
        assertFalse(Pairing.isValidRemoteBaseUrl("https://ts.net"))
        assertFalse(Pairing.isValidRemoteBaseUrl("https://hm-pc.ts.net.evil.example"))
        assertFalse(Pairing.isValidRemoteBaseUrl("https://127.0.0.1:8800"))
        assertTrue(Pairing.isValidRemoteBaseUrl("https://hm-pc.tail1234.ts.net:8443"))
        assertTrue(Pairing.isValidRemoteBaseUrl("https://HM-PC.tail1234.TS.NET/"))
    }

    @Test fun deepLinkStillRefusesNonLoopback() {
        // requestPair accepts a deep link only when isLoopback(base): a ts.net link parses but is not loopback
        val p = Pairing.parse("hmintake://pair?u=https%3A%2F%2Fhm-pc.tail1234.ts.net%3A8443&t=$tok")
        assertFalse(Pairing.isLoopback(p.baseUrl))
        assertTrue(Pairing.isLoopback(Pairing.parse("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=$tok").baseUrl))
    }
}
