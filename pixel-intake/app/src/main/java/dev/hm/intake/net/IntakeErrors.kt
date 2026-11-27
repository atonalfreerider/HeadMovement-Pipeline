package dev.hm.intake.net

import org.json.JSONObject

/** Typed errors for the intake API v1. */
sealed class IntakeError(message: String, cause: Throwable? = null) : Exception(message, cause) {
    /** 409. [received] is set for `offset_mismatch`; [details] carries e.g. `missing` for `incomplete`. */
    class Conflict(val code: String, val received: Long?, val details: JSONObject, msg: String) : IntakeError("409 $code: $msg")
    /** 416 bad_range. */
    class RangeError(msg: String) : IntakeError("416 bad_range: $msg")
    /** 422 sha256_mismatch on the final chunk; the server reset the file to 0. */
    class ShaMismatch(msg: String) : IntakeError("422 sha256_mismatch: $msg")
    /** 401: token missing, wrong or revoked. Pair again. */
    class Unauthorized(msg: String) : IntakeError("401 unauthorized: $msg")
    /** 409 blocked on send-to-headset: the class is not ready to publish yet (no film, no export yet ...);
     *  [blockers] are human-readable reasons. Consent is never a blocker; any consent reason is dropped. */
    class NotReady(val blockers: List<String>, msg: String) :
        IntakeError("not ready: " + (blockers.joinToString("; ").ifEmpty { msg }))
    /** 403 scope: this token may not use that route (e.g. a headset token on an intake route). */
    class Scope(msg: String) : IntakeError("403 scope: $msg")
    /** Any other HTTP error (403, 404, 413, 422 invalid, 429, 5xx, 507 ...). */
    class ServerError(val status: Int, val code: String, msg: String, val details: JSONObject = JSONObject()) :
        IntakeError("$status $code: $msg") {
        val retryable: Boolean get() = status == 429 || (status >= 500 && status != 507)
    }
    /** Could not reach the server (connection refused, timeout, DNS ...). */
    class Offline(cause: Throwable) : IntakeError("offline: ${cause.javaClass.simpleName}: ${cause.message}", cause)
}
