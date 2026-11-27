package dev.hm.intake.auth

import java.net.URI
import java.net.URLDecoder

/** Parses `hmintake://pair?u=<urlencoded base>&t=<token>&d=<name>` (deep link or pasted text). */
object Pairing {
    data class Pair(val baseUrl: String, val token: String, val device: String)

    val LOCAL_HTTP_HOSTS = setOf("127.0.0.1", "localhost", "10.0.2.2")
    private val TOKEN_RE = Regex("^[A-Za-z0-9_-]{43,64}$")

    class PairingError(msg: String) : IllegalArgumentException(msg)

    fun parse(text: String): Pair {
        val s = text.trim()
        if (!s.startsWith("hmintake://pair", ignoreCase = true)) throw PairingError("not an hmintake://pair link")
        val q = s.substringAfter('?', "")
        if (q.isEmpty()) throw PairingError("missing parameters")
        val params = q.split('&').filter { it.isNotEmpty() }.associate {
            val k = it.substringBefore('=')
            val v = it.substringAfter('=', "")
            k to URLDecoder.decode(v, "UTF-8")
        }
        val u = params["u"]?.trimEnd('/') ?: throw PairingError("missing u")
        val t = params["t"] ?: throw PairingError("missing t")
        val d = params["d"]?.takeIf { it.isNotBlank() } ?: "pixel"
        checkBaseUrl(u)
        if (!TOKEN_RE.matches(t)) throw PairingError("token must be 43-64 url-safe characters")
        return Pair(u, t, d)
    }

    /** http(s) only; plain http only to loopback / emulator host. */
    fun checkBaseUrl(u: String) {
        val uri = try { URI(u) } catch (e: Exception) { throw PairingError("bad url") }
        val scheme = uri.scheme?.lowercase()
        val host = uri.host?.lowercase() ?: throw PairingError("url has no host")
        when (scheme) {
            "https" -> Unit
            "http" -> if (host !in LOCAL_HTTP_HOSTS) throw PairingError("http only for 127.0.0.1, localhost, 10.0.2.2")
            else -> throw PairingError("url must be http(s)")
        }
    }

    /** True when [u] points at this phone itself (adb reverse / emulator host): the only targets a deep link may pair to. */
    fun isLoopback(u: String): Boolean =
        runCatching { URI(u).host?.lowercase() in LOCAL_HTTP_HOSTS }.getOrDefault(false)

    /** host[:port] of [u] for the confirm dialog. */
    fun hostOf(u: String): String = runCatching {
        val x = URI(u); if (x.port > 0) "${x.host}:${x.port}" else x.host
    }.getOrNull() ?: u

    fun isValidBaseUrl(u: String): Boolean = runCatching { checkBaseUrl(u) }.isSuccess
}
