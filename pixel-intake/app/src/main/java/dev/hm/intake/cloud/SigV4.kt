package dev.hm.intake.cloud

import java.security.MessageDigest
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/** AWS Signature Version 4 (header auth), as S3 uses it. Pure JVM; tested against the AWS published S3 examples. */
object SigV4 {
    const val ALGO = "AWS4-HMAC-SHA256"
    const val EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    const val UNSIGNED = "UNSIGNED-PAYLOAD"

    private val AMZ_DATE: DateTimeFormatter = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss'Z'").withZone(ZoneOffset.UTC)

    fun amzDate(epochMs: Long): String = AMZ_DATE.format(Instant.ofEpochMilli(epochMs))

    fun hex(b: ByteArray): String {
        val sb = StringBuilder(b.size * 2)
        for (x in b) { val v = x.toInt() and 0xff; sb.append(HEX[v ushr 4]); sb.append(HEX[v and 15]) }
        return sb.toString()
    }
    private val HEX = "0123456789abcdef".toCharArray()

    fun sha256Hex(b: ByteArray): String = hex(MessageDigest.getInstance("SHA-256").digest(b))
    fun sha256Hex(s: String): String = sha256Hex(s.toByteArray(Charsets.UTF_8))

    fun hmac(key: ByteArray, data: String): ByteArray =
        Mac.getInstance("HmacSHA256").apply { init(SecretKeySpec(key, "HmacSHA256")) }.doFinal(data.toByteArray(Charsets.UTF_8))

    /** RFC 3986 encoding as SigV4 wants it: unreserved A-Z a-z 0-9 - . _ ~ kept, the rest %XX (upper hex), '/' kept if [keepSlash]. */
    fun uriEncode(s: String, keepSlash: Boolean): String {
        val sb = StringBuilder()
        for (b in s.toByteArray(Charsets.UTF_8)) {
            val c = (b.toInt() and 0xff).toChar()
            if (c in 'A'..'Z' || c in 'a'..'z' || c in '0'..'9' || c == '-' || c == '.' || c == '_' || c == '~' || (keepSlash && c == '/')) sb.append(c)
            else sb.append('%').append("%02X".format(b.toInt() and 0xff))
        }
        return sb.toString()
    }

    /** Canonical query string from raw (decoded) parameters: each name and value encoded, sorted by name then value. */
    fun canonicalQuery(params: List<Pair<String, String>>): String =
        params.map { uriEncode(it.first, false) to uriEncode(it.second, false) }
            .sortedWith(compareBy({ it.first }, { it.second }))
            .joinToString("&") { "${it.first}=${it.second}" }

    private fun trimAll(v: String) = v.trim().replace(Regex("\\s+"), " ")

    data class Signed(val canonicalRequest: String, val stringToSign: String, val signature: String, val authorization: String, val signedHeaders: String)

    /**
     * Signs a request. [canonicalUri] is already encoded (e.g. "/bucket/hm/jobs/x/in/a%20b.mov"), [headers] are the
     * headers to sign (host included), [payloadHash] the hex SHA-256 of the body (or [UNSIGNED]).
     */
    fun sign(
        method: String, canonicalUri: String, query: List<Pair<String, String>>, headers: Map<String, String>,
        payloadHash: String, accessKey: String, secretKey: String, region: String, service: String, amzDate: String,
    ): Signed {
        val h = headers.entries.associate { it.key.lowercase() to trimAll(it.value) }.toSortedMap()
        val signedHeaders = h.keys.joinToString(";")
        val canonical = buildString {
            append(method).append('\n')
            append(canonicalUri.ifEmpty { "/" }).append('\n')
            append(canonicalQuery(query)).append('\n')
            h.forEach { (k, v) -> append(k).append(':').append(v).append('\n') }
            append('\n')
            append(signedHeaders).append('\n')
            append(payloadHash)
        }
        val date = amzDate.substring(0, 8)
        val scope = "$date/$region/$service/aws4_request"
        val sts = "$ALGO\n$amzDate\n$scope\n${sha256Hex(canonical)}"
        val kDate = hmac(("AWS4$secretKey").toByteArray(Charsets.UTF_8), date)
        val kRegion = hmac(kDate, region)
        val kService = hmac(kRegion, service)
        val kSigning = hmac(kService, "aws4_request")
        val sig = hex(hmac(kSigning, sts))
        val auth = "$ALGO Credential=$accessKey/$scope, SignedHeaders=$signedHeaders, Signature=$sig"
        return Signed(canonical, sts, sig, auth, signedHeaders)
    }
}
