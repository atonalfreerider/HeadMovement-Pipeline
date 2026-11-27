package dev.hm.intake.secrets

import org.json.JSONObject
import java.net.URLEncoder

/** Raised for unexpected Runpod answers; its message is scrubbed and never contains the secret value. */
class PodSecretException(message: String) : Exception(message)

enum class SecretSync { Created, Updated, NoScope }

/**
 * Runpod account secrets, so pods get credentials as `{{ RUNPOD_SECRET_<name> }}` template refs instead of plaintext
 * env. A key without the secrets scope answers 401/403 -> [SecretSync.NoScope]; the caller then falls back to piping
 * `HM_CRED_*` over ssh stdin (see [ColabCredential.toOrchestratorEnv]).
 */
object PodSecretRefs {
    const val HF_SECRET_NAME = "hm_hf_token"
    const val SECRETS_URL = "https://api.runpod.io/v2/account/secrets"

    /** The pod-env template that Runpod replaces with the account secret's value at pod start. */
    fun envRef(name: String): String = "{{ RUNPOD_SECRET_$name }}"

    /** Account-secret name for a vault secret: `hf_token` -> `hm_hf_token`, `colab_oauth` -> `hm_colab_oauth`. */
    fun podSecretName(vaultName: String): String = "hm_$vaultName"

    /**
     * Create (POST) or, on 409, update (PATCH `/{name}`) the account secret [name]. [http] does the call with the
     * Bearer key and returns (status, body); it must not log the body it sends.
     */
    fun ensureRunpodSecret(http: (method: String, url: String, body: String?) -> Pair<Int, String>, name: String, value: String): SecretSync {
        require(Regex("^[A-Za-z][A-Za-z0-9_]{0,63}$").matches(name)) { "invalid Runpod secret name" }
        if (value.isEmpty()) throw PodSecretException("empty value for Runpod secret '$name'")
        SecretsRedact.registerAll(value)
        // scrub the whole text before any truncation: cutting first could split an echoed value past the exact match
        fun scrub(s: String) = SecretsRedact.scrub(s, listOf(value))
        fun call(method: String, url: String, body: String): Pair<Int, String> = try {
            http(method, url, body)
        } catch (e: Exception) {
            throw PodSecretException(scrub("$method Runpod secret '$name' failed: ${e.javaClass.simpleName}: ${e.message ?: ""}"))
        }

        val (code, resp) = call("POST", SECRETS_URL, JSONObject().put("name", name).put("value", value).toString())
        return when (code) {
            200, 201 -> SecretSync.Created
            401, 403 -> SecretSync.NoScope
            409 -> {
                val url = "$SECRETS_URL/" + URLEncoder.encode(name, "UTF-8")
                val (c2, r2) = call("PATCH", url, JSONObject().put("value", value).toString())
                when (c2) {
                    200, 201, 204 -> SecretSync.Updated
                    401, 403 -> SecretSync.NoScope
                    else -> throw PodSecretException(scrub("update Runpod secret '$name': HTTP $c2 ${r2}").take(400))
                }
            }
            else -> throw PodSecretException(scrub("create Runpod secret '$name': HTTP $code ${resp}").take(400))
        }
    }
}
