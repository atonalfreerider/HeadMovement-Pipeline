package dev.hm.intake.cloud

import java.util.concurrent.CopyOnWriteArraySet

/**
 * Scrubs secrets from every string that may reach a log, an exception message or the UI: Authorization headers,
 * Bearer tokens, SigV4 credentials/signatures, Runpod/S3/headset key shapes, and the exact values of the keys the app
 * holds (registered by [CloudSecrets] when it loads them).
 */
object Redact {
    private val known = CopyOnWriteArraySet<String>()
    const val MASK = "[redacted]"

    /** Remember a secret value so it is masked wherever it appears. Values shorter than 8 chars are ignored. */
    fun register(secret: String?) {
        if (secret != null && secret.length >= 8) known.add(secret)
    }

    fun forget(secret: String?) { if (secret != null) known.remove(secret) }
    fun forgetAll() = known.clear()

    private val patterns = listOf(
        // a whole Authorization header line / map entry (also "Authorization=[...]" from header dumps)
        Regex("(?i)(authorization\\s*[:=]\\s*\\[?)[^\\r\\n\\]]*"),
        Regex("(?i)(bearer\\s+)[A-Za-z0-9._~+/=-]+"),
        Regex("(?i)(credential=)[^,\\s&]+"),
        Regex("(?i)(signature=)[0-9a-f]+"),
        Regex("(?i)(x-amz-security-token[:=]\\s*)\\S+"),
        Regex("(?i)(aws4-hmac-sha256\\s+)[^\\r\\n]*"),
        Regex("()\\b(rpa|rps|hmq|hmi)_[A-Za-z0-9_-]{6,}"),
    )

    fun scrub(s: String?): String {
        if (s == null) return ""
        var out: String = s
        for (k in known) if (k.isNotEmpty()) out = out.replace(k, MASK)
        for (p in patterns) out = p.replace(out) { m -> m.groupValues[1] + MASK }
        return out
    }

    /** A message safe to show or log for [t] (class name + scrubbed message, causes included). */
    fun describe(t: Throwable): String {
        val parts = ArrayList<String>()
        var c: Throwable? = t
        var depth = 0
        while (c != null && depth < 4) {
            parts += (c.javaClass.simpleName + (c.message?.let { ": " + scrub(it) } ?: ""))
            c = c.cause.takeIf { it !== c }
            depth++
        }
        return parts.joinToString(" <- ")
    }
}

/** Exceptions of the cloud clients carry only scrubbed messages; they never wrap a cause that might hold a secret. */
open class CloudException(message: String) : Exception(Redact.scrub(message))
