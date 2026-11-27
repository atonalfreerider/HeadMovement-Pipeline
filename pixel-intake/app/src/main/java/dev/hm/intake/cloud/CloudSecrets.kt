package dev.hm.intake.cloud

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** The three cloud keys the owner types in (never anyone else): Runpod API key, S3 access key, S3 secret. */
data class CloudKeys(val runpodApiKey: String?, val s3AccessKey: String?, val s3Secret: String?) {
    val complete: Boolean get() = !runpodApiKey.isNullOrBlank() && !s3AccessKey.isNullOrBlank() && !s3Secret.isNullOrBlank()

    /** Changes whenever any key changes; lets "Check" results expire on a key change without storing the keys twice. */
    fun fingerprint(): String {
        val md = java.security.MessageDigest.getInstance("SHA-256")
        listOf(runpodApiKey, s3AccessKey, s3Secret).forEach { md.update((it ?: "").toByteArray()); md.update(0) }
        return md.digest().take(8).joinToString("") { "%02x".format(it) }
    }

    override fun toString(): String = "CloudKeys(runpod=${last4(runpodApiKey)}, s3=${last4(s3AccessKey)}, secret=${last4(s3Secret)})"

    companion object {
        /** What the UI may show of a key: its last 4 characters. */
        fun last4(s: String?): String = when {
            s.isNullOrEmpty() -> "not set"
            s.length <= 4 -> "••••"
            else -> "••••" + s.takeLast(4)
        }
    }
}

/**
 * Same pattern as [dev.hm.intake.auth.TokenStore]: each value is AES/GCM-encrypted with an Android Keystore key
 * ("hm_cloud", non-exportable) and only ciphertext + IV live in private prefs. Values are never logged; every loaded
 * value is registered with [Redact] so it is masked if it ever reaches a message.
 */
class CloudSecrets(ctx: Context) {
    private val prefs = ctx.applicationContext.getSharedPreferences("hm_cloud_keys", Context.MODE_PRIVATE)

    private fun key(): SecretKey {
        val ks = KeyStore.getInstance(KEYSTORE).apply { load(null) }
        (ks.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE)
        gen.init(KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build())
        return gen.generateKey()
    }

    @Volatile private var cache: CloudKeys? = null

    private fun put(name: String, value: String?) {
        val e = prefs.edit()
        if (value.isNullOrBlank()) {
            e.remove("$name.ct").remove("$name.iv")
        } else {
            val c = Cipher.getInstance(TRANSFORM)
            c.init(Cipher.ENCRYPT_MODE, key())
            val ct = c.doFinal(value.toByteArray(Charsets.UTF_8))
            e.putString("$name.ct", Base64.encodeToString(ct, Base64.NO_WRAP))
                .putString("$name.iv", Base64.encodeToString(c.iv, Base64.NO_WRAP))
            Redact.register(value)
        }
        e.apply()
    }

    private fun get(name: String): String? {
        val ct = prefs.getString("$name.ct", null) ?: return null
        val iv = prefs.getString("$name.iv", null) ?: return null
        return try {
            val c = Cipher.getInstance(TRANSFORM)
            c.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, Base64.decode(iv, Base64.NO_WRAP)))
            String(c.doFinal(Base64.decode(ct, Base64.NO_WRAP)), Charsets.UTF_8).also(Redact::register)
        } catch (e: Exception) {
            null
        }
    }

    /** Sets only the non-null arguments (a blank string clears that key). */
    fun save(runpodApiKey: String? = null, s3AccessKey: String? = null, s3Secret: String? = null) {
        runpodApiKey?.let { put(RUNPOD, it.trim()) }
        s3AccessKey?.let { put(S3_ACCESS, it.trim()) }
        s3Secret?.let { put(S3_SECRET, it.trim()) }
        cache = null
    }

    fun load(): CloudKeys = cache ?: CloudKeys(get(RUNPOD), get(S3_ACCESS), get(S3_SECRET)).also { cache = it }

    /** "Forget keys": wipes the ciphertexts and the cached values. The Keystore key itself stays (it protects nothing now). */
    fun forget() {
        load().let { Redact.forget(it.runpodApiKey); Redact.forget(it.s3AccessKey); Redact.forget(it.s3Secret) }
        prefs.edit().clear().apply()
        cache = null
    }

    companion object {
        private const val KEYSTORE = "AndroidKeyStore"
        private const val ALIAS = "hm_cloud"
        private const val TRANSFORM = "AES/GCM/NoPadding"
        private const val RUNPOD = "runpod"
        private const val S3_ACCESS = "s3_access"
        private const val S3_SECRET = "s3_secret"
    }
}
