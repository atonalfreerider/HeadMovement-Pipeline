package dev.hm.intake.cloud

import android.content.Context
import android.content.pm.ApplicationInfo
import dev.hm.intake.headset.HeadsetHub
import dev.hm.intake.secrets.SecretVault
import dev.hm.intake.shelf.ShelfMirror
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File

/** Non-secret cloud settings (prefs "hm_cloud_settings"). */
data class CloudSettings(
    val limits: CloudLimits = CloudLimits(),
    /** Fingerprint of the keys the last green Check ran with (null = not checked). */
    val checkedFingerprint: String? = null,
    val checkedAtMs: Long = 0,
    /** Debug builds only: point the clients at a local fake (adb reverse). */
    val s3BaseOverride: String = "",
    val runpodBaseOverride: String = "",
    /** null = auto (true when Colab OAuth is in the vault); true/false forces Colab-first CPU orchestrator vs direct GPU pod. */
    val colabFirst: Boolean? = null,
)

/** Process-wide cloud wiring: keys, credentials vault, settings, the job repo and engine, the shelf mirror. */
object CloudHub {
    private lateinit var app: Context
    lateinit var secrets: CloudSecrets; private set
    lateinit var vault: SecretVault; private set
    lateinit var repo: JobRepo; private set
    private val submitLock = Any()
    private val _settings = MutableStateFlow(CloudSettings())
    val settings: StateFlow<CloudSettings> = _settings.asStateFlow()

    @Synchronized fun init(ctx: Context) {
        if (::app.isInitialized) return
        app = ctx.applicationContext
        secrets = CloudSecrets(app)
        vault = SecretVault.forApp(app)
        repo = JobRepo(File(app.filesDir, "cloud_jobs.json"))
        HeadsetHub.init(app)
        _settings.value = loadSettings()
        secrets.load()   // registers the values with Redact
        vault.runpodKey() // registers vaulted Runpod key with Redact if present
    }

    val debuggable: Boolean get() = (app.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

    private fun prefs() = app.getSharedPreferences("hm_cloud_settings", Context.MODE_PRIVATE)

    private fun loadSettings(): CloudSettings {
        val p = prefs()
        fun d(k: String) = if (p.contains(k)) p.getFloat(k, 0f).toDouble() else null
        val cf = if (p.contains("colab_first")) p.getBoolean("colab_first", true) else null
        return CloudSettings(
            CloudLimits(d("max_usd"), d("max_hours"), d("daily_cap") ?: CloudLimits.DEFAULT_DAILY_CAP),
            p.getString("checked_fp", null), p.getLong("checked_at", 0),
            p.getString("s3_base", "") ?: "", p.getString("runpod_base", "") ?: "",
            cf,
        )
    }

    fun updateSettings(fn: (CloudSettings) -> CloudSettings) {
        val s = fn(_settings.value)
        val e = prefs().edit()
        s.limits.maxUsdPerJob?.let { e.putFloat("max_usd", it.toFloat()) } ?: e.remove("max_usd")
        s.limits.maxHoursPerJob?.let { e.putFloat("max_hours", it.toFloat()) } ?: e.remove("max_hours")
        e.putFloat("daily_cap", s.limits.dailyCapUsd.toFloat())
        s.checkedFingerprint?.let { e.putString("checked_fp", it) } ?: e.remove("checked_fp")
        s.colabFirst?.let { e.putBoolean("colab_first", it) } ?: e.remove("colab_first")
        e.putLong("checked_at", s.checkedAtMs).putString("s3_base", s.s3BaseOverride).putString("runpod_base", s.runpodBaseOverride).apply()
        _settings.value = s
    }

    /** CloudKeys with Runpod API key falling back to the provisioned SecretVault when not typed manually. */
    fun effectiveKeys(): CloudKeys {
        val k = secrets.load()
        val rp = k.runpodApiKey?.takeIf { it.isNotBlank() } ?: vault.runpodKey()?.takeIf { it.isNotBlank() }
        return k.copy(runpodApiKey = rp)
    }

    val keysChecked: Boolean get() {
        val k = effectiveKeys()
        return k.complete && _settings.value.checkedFingerprint == k.fingerprint()
    }

    val useColabFirst: Boolean get() = _settings.value.colabFirst ?: (vault.colabOAuthJson() != null)

    private fun s3Base() = _settings.value.s3BaseOverride.takeIf { debuggable && it.isNotBlank() } ?: Volume.ENDPOINT
    private fun runpodBase() = _settings.value.runpodBaseOverride.takeIf { debuggable && it.isNotBlank() } ?: RunpodClient.BASE

    fun s3(): S3Client = S3Client({
        val k = effectiveKeys()
        S3Creds(k.s3AccessKey ?: throw CloudException("no S3 access key: Settings -> Cloud"), k.s3Secret ?: throw CloudException("no S3 secret: Settings -> Cloud"))
    }, s3Base())

    fun runpod(): RunpodClient = RunpodClient({ effectiveKeys().runpodApiKey ?: throw CloudException("no Runpod API key: Settings -> Cloud") }, runpodBase())

    fun engine(): JobEngine = JobEngine(
        s3(), runpod(), repo, { _settings.value.limits }, { keysChecked }, createdBy(),
        submitLock = submitLock,
        colabFirst = { useColabFirst },
        orchestratorSecrets = {
            val present = vault.list().map { it.name }.filter { it in setOf("colab_oauth", "hf_token", "rclone_drive") }
            present.ifEmpty { listOf("colab_oauth", "hf_token", "rclone_drive") }
        },
    )

    fun mirror(): ShelfMirror = ShelfMirror(s3(), HeadsetHub.shelf)

    fun createdBy(): String = "classcap/" + runCatching { app.packageManager.getPackageInfo(app.packageName, 0).versionName }.getOrNull().orEmpty()

    /** Pods seen by the last list (UI "Pods on your account"). */
    val pods = MutableStateFlow<List<Pod>?>(null)
    val podsError = MutableStateFlow<String?>(null)
    val lastSweepMs = MutableStateFlow(0L)
}
