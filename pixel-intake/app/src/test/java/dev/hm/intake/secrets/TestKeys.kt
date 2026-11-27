package dev.hm.intake.secrets

import javax.crypto.KeyGenerator
import javax.crypto.SecretKey

/** A plain JCE AES-256 key standing in for the Android Keystore key in JVM unit tests. */
internal object TestKeys {
    fun aes(): SecretKey = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
    fun box(key: SecretKey = aes()): JceCipherBox = JceCipherBox { key }

    /** Obviously fake test values (not real credentials). */
    const val RUNPOD = "rpa_TESTONLYfakekey0123456789"
    const val HF = "hf_TESTONLYfaketoken0123456789"
    val COLAB = """{"type":"authorized_user","client_id":"fake-client.apps.example","client_secret":"TESTONLY-client-secret",""" +
        """"refresh_token":"TESTONLY-refresh-token-xyz","token":"TESTONLY-access","token_uri":"https://oauth2.example/token",""" +
        """"expiry":"2026-11-26T13:00:00Z","scopes":["a","b"],"account":"owner@example.com","universe_domain":"googleapis.com"}"""
    const val RCLONE = "[hmdrive]\ntype = drive\nscope = drive\ntoken = {\"access_token\":\"TESTONLY-drive-token\"}\n"
    val SSH = """{"private":"-----BEGIN OPENSSH PRIVATE KEY-----\nTESTONLYkeymaterial\n-----END OPENSSH PRIVATE KEY-----\n","public":"ssh-ed25519 AAAATESTONLY test"}"""
}
