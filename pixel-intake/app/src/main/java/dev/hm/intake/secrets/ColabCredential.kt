package dev.hm.intake.secrets

import org.json.JSONObject

/**
 * The Colab CLI's Google `authorized_user` credential (colab_oauth secret). Only presence of the confidential fields is
 * exposed; the fields themselves stay private and [toString] shows nothing secret.
 */
class ColabCredential private constructor(
    private val refreshToken: String,
    private val clientId: String,
    private val clientSecret: String,
    val account: String?,
    val scopes: List<String>,
    val expiry: String?,
) {
    val isComplete: Boolean get() = refreshToken.isNotBlank() && clientId.isNotBlank() && clientSecret.isNotBlank()

    override fun toString(): String = "ColabCredential(account=${account ?: "?"}, scopes=${scopes.size}, complete=$isComplete)"

    companion object {
        /** Null when [json] is not a JSON object; otherwise check [isComplete]. */
        fun parse(json: String): ColabCredential? = try {
            val o = JSONObject(json)
            val scopes = o.optJSONArray("scopes")?.let { a -> (0 until a.length()).map { a.optString(it) } }
                ?: o.optString("scopes", "").split(' ').filter { it.isNotBlank() }
            ColabCredential(
                refreshToken = o.optString("refresh_token", ""),
                clientId = o.optString("client_id", ""),
                clientSecret = o.optString("client_secret", ""),
                account = o.optString("account", "").ifEmpty { null },
                scopes = scopes,
                expiry = o.optString("expiry", "").ifEmpty { null },
            ).also { listOf(it.refreshToken, it.clientSecret, o.optString("token", "")).forEach(SecretsRedact::register) }
        } catch (e: org.json.JSONException) {
            null
        }

        /** Env var for a vault secret: `colab_oauth` -> `HM_CRED_COLAB_OAUTH`. */
        fun envName(vaultName: String): String = "HM_CRED_" + vaultName.uppercase()

        /**
         * `HM_CRED_<UPPER_NAME>=<value>` for every readable secret in [vault] (or only [names]), the per-secret form that
         * `dancecap credentials materialize --from-env` accepts. For use only when Runpod secret refs are unavailable,
         * and only over ssh stdin ([SecretEnv.toShellExports]) — never as pod env, which Runpod shows in its console/API.
         */
        fun toOrchestratorEnv(vault: SecretVault, names: Collection<String>? = null): SecretEnv {
            val out = LinkedHashMap<String, String>()
            for (info in vault.list()) {
                if (names != null && info.name !in names) continue
                val v = vault.get(info.name) ?: continue
                out[envName(info.name)] = v
            }
            return SecretEnv(out)
        }
    }
}

/** A Map of env name -> secret value whose [toString] lists names only. */
class SecretEnv(private val m: Map<String, String>) : Map<String, String> by m {
    override fun toString(): String = "SecretEnv(" + m.keys.joinToString(", ") { "$it=****" } + ")"

    /** `export NAME='value'` lines (POSIX single-quote escaping) to write to a remote shell's stdin. */
    fun toShellExports(): String = buildString {
        for ((k, v) in m) append("export ").append(k).append("='").append(v.replace("'", "'\\''")).append("'\n")
    }
}
