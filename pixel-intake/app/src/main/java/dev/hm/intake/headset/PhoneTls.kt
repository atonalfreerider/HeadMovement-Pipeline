package dev.hm.intake.headset

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.io.File
import java.math.BigInteger
import java.net.InetSocketAddress
import java.net.Socket
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.Principal
import java.security.PrivateKey
import java.security.SecureRandom
import java.security.Signature
import java.security.cert.X509Certificate
import java.security.spec.ECGenParameterSpec
import java.util.Date
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLEngine
import javax.net.ssl.SSLSocket
import javax.net.ssl.TrustManager
import javax.net.ssl.X509ExtendedKeyManager
import javax.net.ssl.X509TrustManager
import javax.security.auth.x500.X500Principal

/**
 * The headset server's certificate (§9.7): self-signed EC P-256, 20 years, CN classcap-<phone_id>.
 * Preferred: the key lives in AndroidKeyStore (non-exportable) and Conscrypt signs the handshake through it.
 * Fallback (if Conscrypt refuses the keystore key server-side): a software key in an app-private PKCS12 whose
 * password is wrapped by a keystore AES key. The mode that worked first is remembered so the pin never changes.
 */
object PhoneTls {
    const val ALIAS = "hm_headset_tls"
    private const val PW_ALIAS = "hm_headset_p12"
    const val MODE_KEYSTORE = "keystore"
    const val MODE_SOFTWARE = "software"
    private const val YEARS_20_MS = 20L * 365 * 24 * 3600 * 1000 + 5L * 24 * 3600 * 1000

    class Material(val key: PrivateKey, val cert: X509Certificate, val mode: String) {
        val spkiSha256: String get() = PhoneIdentity.spkiSha256(cert)
    }

    private fun prefs(ctx: Context) = ctx.getSharedPreferences("hm_headset_tls", Context.MODE_PRIVATE)
    fun savedMode(ctx: Context): String? = prefs(ctx).getString("mode", null)
    fun saveMode(ctx: Context, m: String) = prefs(ctx).edit().putString("mode", m).apply()

    private fun ks() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }

    fun keystoreMaterial(): Material {
        val ks = ks()
        if (!ks.containsAlias(ALIAS)) {
            val now = System.currentTimeMillis()
            val g = KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, "AndroidKeyStore")
            g.initialize(KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_SIGN)
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_NONE, KeyProperties.DIGEST_SHA256, KeyProperties.DIGEST_SHA384, KeyProperties.DIGEST_SHA512)
                .setCertificateSubject(X500Principal("CN=classcap"))
                .setCertificateSerialNumber(BigInteger.valueOf(now))
                .setCertificateNotBefore(Date(now - 86_400_000))
                .setCertificateNotAfter(Date(now + YEARS_20_MS))
                .build())
            val kp = g.generateKeyPair()
            // replace the generated certificate by one named after the phone id (needs the key, so it comes second)
            runCatching {
                val spki = PhoneIdentity.spkiSha256(kp.public)
                val der = SelfSignedCert.build(kp.public, "classcap-" + PhoneIdentity.phoneIdOf(spki), Date(now - 86_400_000), Date(now + YEARS_20_MS),
                    BigInteger(63, SecureRandom())) { tbs -> Signature.getInstance("SHA256withECDSA").run { initSign(kp.private); update(tbs); sign() } }
                val cert = java.security.cert.CertificateFactory.getInstance("X.509").generateCertificate(der.inputStream()) as X509Certificate
                ks.setKeyEntry(ALIAS, kp.private, null, arrayOf(cert))
            }
        }
        val key = ks.getKey(ALIAS, null) as PrivateKey
        return Material(key, ks.getCertificate(ALIAS) as X509Certificate, MODE_KEYSTORE)
    }

    private fun pwKey(): SecretKey {
        val ks = ks()
        (ks.getKey(PW_ALIAS, null) as? SecretKey)?.let { return it }
        val g = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        g.init(KeyGenParameterSpec.Builder(PW_ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).setKeySize(256).build())
        return g.generateKey()
    }

    private fun p12Password(ctx: Context): CharArray {
        val p = prefs(ctx)
        val ct = p.getString("pw.ct", null); val iv = p.getString("pw.iv", null)
        if (ct != null && iv != null) {
            val c = Cipher.getInstance("AES/GCM/NoPadding")
            c.init(Cipher.DECRYPT_MODE, pwKey(), GCMParameterSpec(128, Base64.decode(iv, Base64.NO_WRAP)))
            return String(c.doFinal(Base64.decode(ct, Base64.NO_WRAP)), Charsets.UTF_8).toCharArray()
        }
        val raw = ByteArray(24).also { SecureRandom().nextBytes(it) }
        val pw = Base64.encodeToString(raw, Base64.NO_WRAP or Base64.NO_PADDING)
        val c = Cipher.getInstance("AES/GCM/NoPadding")
        c.init(Cipher.ENCRYPT_MODE, pwKey())
        p.edit().putString("pw.ct", Base64.encodeToString(c.doFinal(pw.toByteArray()), Base64.NO_WRAP))
            .putString("pw.iv", Base64.encodeToString(c.iv, Base64.NO_WRAP)).apply()
        return pw.toCharArray()
    }

    fun softwareMaterial(ctx: Context): Material {
        val f = File(ctx.filesDir, "headset_tls.p12")
        val pw = p12Password(ctx)
        val store = KeyStore.getInstance("PKCS12")
        if (f.isFile) {
            f.inputStream().use { store.load(it, pw) }
        } else {
            store.load(null, pw)
            val kp = KeyPairGenerator.getInstance("EC").apply { initialize(ECGenParameterSpec("secp256r1")) }.generateKeyPair()
            val now = System.currentTimeMillis()
            val spki = PhoneIdentity.spkiSha256(kp.public)
            val der = SelfSignedCert.build(kp.public, "classcap-" + PhoneIdentity.phoneIdOf(spki), Date(now - 86_400_000), Date(now + YEARS_20_MS),
                BigInteger(63, SecureRandom())) { tbs -> Signature.getInstance("SHA256withECDSA").run { initSign(kp.private); update(tbs); sign() } }
            val cert = java.security.cert.CertificateFactory.getInstance("X.509").generateCertificate(der.inputStream()) as X509Certificate
            store.setKeyEntry(ALIAS, kp.private, pw, arrayOf(cert))
            val tmp = File(ctx.filesDir, "headset_tls.p12.tmp")
            tmp.outputStream().use { store.store(it, pw) }
            tmp.renameTo(f)
        }
        return Material(store.getKey(ALIAS, pw) as PrivateKey, store.getCertificate(ALIAS) as X509Certificate, MODE_SOFTWARE)
    }

    fun sslContext(m: Material): SSLContext {
        fun isEc(keyType: String?) = keyType == "EC" || keyType == "EC_EC"
        val km = object : X509ExtendedKeyManager() {
            override fun getClientAliases(keyType: String?, issuers: Array<out Principal>?) = null
            override fun chooseClientAlias(keyType: Array<out String>?, issuers: Array<out Principal>?, socket: Socket?) = null
            override fun getServerAliases(keyType: String?, issuers: Array<out Principal>?) = if (isEc(keyType)) arrayOf(ALIAS) else emptyArray()
            override fun chooseServerAlias(keyType: String?, issuers: Array<out Principal>?, socket: Socket?) = if (isEc(keyType)) ALIAS else null
            override fun chooseEngineServerAlias(keyType: String?, issuers: Array<out Principal>?, engine: SSLEngine?) = if (isEc(keyType)) ALIAS else null
            override fun getCertificateChain(alias: String?) = arrayOf(m.cert)
            override fun getPrivateKey(alias: String?) = m.key
        }
        return SSLContext.getInstance("TLS").apply { init(arrayOf(km), null, SecureRandom()) }
    }

    /** Connects to our own server on loopback, does a handshake and checks the served SPKI. */
    fun selfTest(port: Int, expectedSpki: String): String? = try {
        val trustAll = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
        val ctx = SSLContext.getInstance("TLS").apply { init(null, arrayOf<TrustManager>(trustAll), SecureRandom()) }
        (ctx.socketFactory.createSocket() as SSLSocket).use { s ->
            s.connect(InetSocketAddress("127.0.0.1", port), 3000)
            s.soTimeout = 5000
            s.startHandshake()
            val leaf = s.session.peerCertificates[0] as X509Certificate
            val got = PhoneIdentity.spkiSha256(leaf)
            s.outputStream.write("GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".toByteArray())
            s.outputStream.flush()
            val line = s.inputStream.bufferedReader().readLine() ?: ""
            when {
                got != expectedSpki -> "served a different key"
                !line.startsWith("HTTP/1.1 200") -> "health answered '$line'"
                else -> null
            }
        }
    } catch (e: Exception) {
        e.javaClass.simpleName + ": " + (e.message ?: "")
    }
}
