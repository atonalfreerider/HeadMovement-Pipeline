package dev.hm.intake.net

import dev.hm.intake.model.Settings
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/** A reachable way to the PC: "usb" (adb reverse, loopback) or "tailscale" (https *.ts.net). */
data class Route(val name: String, val baseUrl: String) {
    val label: String get() = when (name) { RouteSelector.USB -> "USB"; RouteSelector.TAILSCALE -> "Tailscale"; else -> name }
}

/**
 * Picks the route to the PC intake server (or the monitor) from the settings' USB and Tailscale profiles.
 *
 * - auto = [usb, tailscale], skipping empty URLs; a forced route = just that one.
 * - Intake probe: GET <base>/v1/health must answer 2xx. Monitor probe: GET <base> answering anything < 500.
 * - The winner is cached for [ttlMs] per kind; [invalidate] drops the cache (e.g. after an IOException mid-upload).
 *
 * Pure JVM: [http] (url, timeoutMs) -> status code, throwing IOException when unreachable; [clock] in ms.
 */
class RouteSelector(
    private val http: (String, Int) -> Int = ::defaultHttp,
    private val clock: () -> Long = System::currentTimeMillis,
    private val ttlMs: Long = 60_000,
    private val timeoutMs: Int = 2_000,
) {
    enum class Kind { INTAKE, MONITOR }

    /** [route] = the winner, or null with a reason per candidate tried ("usb" -> "connection refused"). */
    data class Selection(val route: Route?, val reasons: Map<String, String>) {
        val summary: String get() = route?.label
            ?: if (reasons.isEmpty()) "no address set" else reasons.entries.joinToString("; ") { "${it.key}: ${it.value}" }
    }

    private data class Cached(val key: List<Route>, val route: Route, val atMs: Long)

    private val cache = HashMap<Kind, Cached>()
    private val lock = Any()

    fun candidates(s: Settings, kind: Kind = Kind.INTAKE): List<Route> {
        val usb = Route(USB, (if (kind == Kind.INTAKE) s.intakeUrl else s.monitorUrl).trim())
        val ts = Route(TAILSCALE, (if (kind == Kind.INTAKE) s.remoteIntakeUrl else s.remoteMonitorUrl).trim())
        val all = when (Settings.parseRoute(s.route)) {
            Settings.ROUTE_USB -> listOf(usb)
            Settings.ROUTE_TAILSCALE -> listOf(ts)
            else -> listOf(usb, ts)
        }
        return all.filter { it.baseUrl.isNotEmpty() }
    }

    /** Probe one route; null = reachable, else a short reason. */
    fun probe(r: Route, kind: Kind = Kind.INTAKE): String? = try {
        val url = if (kind == Kind.INTAKE) r.baseUrl.trimEnd('/') + "/v1/health" else r.baseUrl
        val st = http(url, timeoutMs)
        when {
            kind == Kind.INTAKE && st in 200..299 -> null
            kind == Kind.MONITOR && st in 100..499 -> null
            else -> "HTTP $st"
        }
    } catch (e: IOException) {
        e.javaClass.simpleName.removeSuffix("Exception").ifEmpty { "IO" }.let { n ->
            if (e.message.isNullOrBlank()) n else "$n: ${e.message!!.take(80)}"
        }
    } catch (e: Exception) {
        e.javaClass.simpleName
    }

    fun select(s: Settings, kind: Kind = Kind.INTAKE): Selection {
        val cands = candidates(s, kind)
        synchronized(lock) {
            cache[kind]?.let { c ->
                if (c.key == cands && clock() - c.atMs < ttlMs) return Selection(c.route, emptyMap())
            }
        }
        val reasons = LinkedHashMap<String, String>()
        for (r in cands) {
            val why = probe(r, kind)
            if (why == null) {
                synchronized(lock) { cache[kind] = Cached(cands, r, clock()) }
                return Selection(r, reasons)
            }
            reasons[r.name] = why
        }
        synchronized(lock) { cache.remove(kind) }
        return Selection(null, reasons)
    }

    /** Probe both profiles regardless of the route setting (Settings > Test both). name -> null (ok) or reason. */
    fun probeAll(s: Settings, kind: Kind = Kind.INTAKE): Map<String, String?> =
        candidates(s.copy(route = Settings.ROUTE_AUTO), kind).associate { it.name to probe(it, kind) }.let { m ->
            linkedMapOf<String, String?>().apply {
                put(USB, if (USB in m) m[USB] else "no address set")
                put(TAILSCALE, if (TAILSCALE in m) m[TAILSCALE] else "no address set")
            }
        }

    fun invalidate(kind: Kind? = null) = synchronized(lock) { if (kind == null) cache.clear() else cache.remove(kind) }

    companion object {
        const val USB = "usb"
        const val TAILSCALE = "tailscale"

        fun defaultHttp(url: String, timeoutMs: Int): Int {
            val c = URL(url).openConnection() as HttpURLConnection
            try {
                c.connectTimeout = timeoutMs
                c.readTimeout = timeoutMs
                c.instanceFollowRedirects = false
                c.useCaches = false
                c.requestMethod = "GET"
                return c.responseCode
            } finally {
                c.disconnect()
            }
        }
    }
}
