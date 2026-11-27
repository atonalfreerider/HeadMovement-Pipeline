package dev.hm.intake.headset

import dev.hm.intake.cloud.SigV4
import java.io.ByteArrayOutputStream
import java.math.BigInteger
import java.security.PublicKey
import java.security.cert.X509Certificate
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/** §9.7: what the phone's certificate pins and shows. */
data class PhoneIdentity(val spkiSha256: String, val name: String) {
    val phoneId: String get() = phoneIdOf(spkiSha256)
    val keyCheck: String get() = keyCheckOf(spkiSha256)

    companion object {
        fun spkiSha256(pub: PublicKey): String = SigV4.sha256Hex(pub.encoded)
        fun spkiSha256(cert: X509Certificate): String = spkiSha256(cert.publicKey)
        fun phoneIdOf(spki: String) = spki.substring(0, 16)
        /** int(spki[0:8], 16) % 1000000, zero-padded to 6. */
        fun keyCheckOf(spki: String) = String.format(Locale.US, "%06d", java.lang.Long.parseLong(spki.substring(0, 8), 16) % 1_000_000L)
    }
}

/**
 * A minimal DER writer for one self-signed X.509 v3 certificate with an EC P-256 key and ecdsa-with-SHA256.
 * The platform has no public certificate builder; this signs through [sign] so the key can stay in AndroidKeyStore.
 */
object SelfSignedCert {
    private const val OID_ECDSA_SHA256 = "1.2.840.10045.4.3.2"
    private const val OID_CN = "2.5.4.3"
    private const val OID_BASIC_CONSTRAINTS = "2.5.29.19"
    private const val OID_KEY_USAGE = "2.5.29.15"

    fun build(publicKey: PublicKey, cn: String, notBefore: Date, notAfter: Date, serial: BigInteger, sign: (ByteArray) -> ByteArray): ByteArray {
        val algId = seq(oid(OID_ECDSA_SHA256))
        val name = seq(set(seq(oid(OID_CN), tlv(0x0c, cn.toByteArray(Charsets.UTF_8)))))
        val validity = seq(time(notBefore), time(notAfter))
        val ext = tlv(0xa3, seq(
            seq(oid(OID_BASIC_CONSTRAINTS), tlv(0x01, byteArrayOf(0xff.toByte())), tlv(0x04, seq())),
            // digitalSignature (bit 0) for ECDHE-ECDSA server keys
            seq(oid(OID_KEY_USAGE), tlv(0x01, byteArrayOf(0xff.toByte())), tlv(0x04, tlv(0x03, byteArrayOf(0x07, 0x80.toByte())))),
        ))
        val tbs = seq(tlv(0xa0, int(BigInteger.valueOf(2))), int(serial), algId, name, validity, name, publicKey.encoded, ext)
        val sig = sign(tbs)
        return seq(tbs, algId, tlv(0x03, byteArrayOf(0) + sig))
    }

    // ---- DER primitives
    fun tlv(tag: Int, content: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(tag)
        val n = content.size
        when {
            n < 0x80 -> out.write(n)
            n < 0x100 -> { out.write(0x81); out.write(n) }
            n < 0x10000 -> { out.write(0x82); out.write(n shr 8); out.write(n and 0xff) }
            else -> { out.write(0x83); out.write(n shr 16); out.write((n shr 8) and 0xff); out.write(n and 0xff) }
        }
        out.write(content)
        return out.toByteArray()
    }

    fun seq(vararg parts: ByteArray) = tlv(0x30, parts.fold(ByteArray(0)) { a, b -> a + b })
    fun set(vararg parts: ByteArray) = tlv(0x31, parts.fold(ByteArray(0)) { a, b -> a + b })
    fun int(v: BigInteger) = tlv(0x02, v.toByteArray())

    fun oid(s: String): ByteArray {
        val p = s.split('.').map { it.toLong() }
        val out = ByteArrayOutputStream()
        out.write((p[0] * 40 + p[1]).toInt())
        for (x in p.drop(2)) {
            val stack = ArrayList<Int>()
            var v = x
            stack += (v and 0x7f).toInt(); v = v shr 7
            while (v > 0) { stack += ((v and 0x7f) or 0x80).toInt(); v = v shr 7 }
            for (b in stack.reversed()) out.write(b)
        }
        return tlv(0x06, out.toByteArray())
    }

    fun time(d: Date): ByteArray {
        val cal = java.util.Calendar.getInstance(TimeZone.getTimeZone("UTC")).apply { time = d }
        val utc = cal.get(java.util.Calendar.YEAR) < 2050
        val f = SimpleDateFormat(if (utc) "yyMMddHHmmss'Z'" else "yyyyMMddHHmmss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }
        return tlv(if (utc) 0x17 else 0x18, f.format(d).toByteArray(Charsets.US_ASCII))
    }
}
