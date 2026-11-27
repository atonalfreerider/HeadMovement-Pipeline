package dev.hm.intake.headset

import android.content.Context
import android.content.Intent
import android.net.wifi.WifiManager
import android.os.Build
import android.util.Log
import dev.hm.intake.shelf.LocalShelf
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.net.InetSocketAddress
import javax.net.ssl.SSLServerSocket

/** Process-wide state of the headset side: registry, pairing window, local shelf, and the running server. */
object HeadsetHub {
    const val PORT = 8443
    private const val TAG = "HeadsetHub"

    data class ServerState(
        val running: Boolean = false, val starting: Boolean = false, val port: Int = PORT, val tlsMode: String? = null,
        val error: String? = null, val identity: PhoneIdentity? = null, val addrs: List<String> = emptyList(),
    )

    private lateinit var app: Context
    lateinit var registry: HeadsetRegistry; private set
    lateinit var shelf: LocalShelf; private set
    val pairing = PairingWindow()
    private val _state = MutableStateFlow(ServerState())
    val state: StateFlow<ServerState> = _state.asStateFlow()

    private var server: MiniHttpServer? = null
    private var discovery: DiscoveryResponder? = null
    private var mlock: WifiManager.MulticastLock? = null
    @Volatile private var identity: PhoneIdentity? = null

    @Synchronized fun init(ctx: Context) {
        if (::app.isInitialized) return
        app = ctx.applicationContext
        registry = HeadsetRegistry(File(app.filesDir, "headsets.json"))
        shelf = LocalShelf(File(app.filesDir, "shelf"))
    }

    fun deviceName(): String = Build.MODEL ?: "Android phone"

    private fun bind(m: PhoneTls.Material): MiniHttpServer {
        val ss = PhoneTls.sslContext(m).serverSocketFactory.createServerSocket() as SSLServerSocket
        ss.reuseAddress = true
        ss.bind(InetSocketAddress(PORT), 50)
        ss.needClientAuth = false
        runCatching { ss.enabledProtocols = ss.supportedProtocols.filter { it == "TLSv1.2" || it == "TLSv1.3" }.toTypedArray() }
        val id = PhoneIdentity(m.spkiSha256, deviceName())
        identity = id
        val api = HeadsetApi(shelf, registry, pairing, { identity ?: id }, onPaired = { onPaired() })
        return MiniHttpServer(ss, api::handle, onError = { Log.w(TAG, it) }).start()
    }

    /** Starts the HTTPS server + discovery (blocking; call off the main thread). Keystore key first, software fallback. */
    @Synchronized fun start() {
        if (_state.value.running) return
        _state.value = _state.value.copy(starting = true, error = null)
        try {
            val saved = PhoneTls.savedMode(app)
            var m = if (saved == PhoneTls.MODE_SOFTWARE) PhoneTls.softwareMaterial(app) else PhoneTls.keystoreMaterial()
            var srv = bind(m)
            var why = PhoneTls.selfTest(srv.port, m.spkiSha256)
            if (why != null && m.mode == PhoneTls.MODE_KEYSTORE && saved != PhoneTls.MODE_KEYSTORE) {
                Log.w(TAG, "keystore TLS key refused server-side ($why); using the software key")
                srv.stop()
                m = PhoneTls.softwareMaterial(app)
                srv = bind(m)
                why = PhoneTls.selfTest(srv.port, m.spkiSha256)
            }
            if (why == null && saved == null) PhoneTls.saveMode(app, m.mode)
            server = srv
            if (mlock == null) {
                runCatching {
                    val wm = app.getSystemService(Context.WIFI_SERVICE) as WifiManager
                    mlock = wm.createMulticastLock("classcap-discovery").apply { setReferenceCounted(false); acquire() }
                }
            }
            discovery = DiscoveryResponder({ identity!! }, PORT, { pairing.isOpen }).also { it.start() }
            _state.value = ServerState(running = true, tlsMode = m.mode, identity = identity, addrs = Discovery.siteLocalIpv4(),
                error = why?.let { "self-test: $it" })
        } catch (e: Exception) {
            Log.w(TAG, "start failed: ${e.javaClass.simpleName}")
            runCatching { server?.stop() }
            server = null
            runCatching { mlock?.release() }; mlock = null
            _state.value = ServerState(running = false, error = "${e.javaClass.simpleName}: ${e.message}")
        }
    }

    @Synchronized fun stop() {
        runCatching { server?.stop() }; server = null
        runCatching { discovery?.stop() }; discovery = null
        closePairing()
        runCatching { mlock?.release() }; mlock = null
        _state.value = _state.value.copy(running = false, starting = false)
    }

    fun refreshAddrs() { _state.value = _state.value.copy(addrs = Discovery.siteLocalIpv4()) }

    /** Opens the 120 s pairing window (the service must be running). */
    @Synchronized fun openPairing(): PairingWindow.State {
        val s = pairing.open()
        if (mlock == null) {
            runCatching {
                val wm = app.getSystemService(Context.WIFI_SERVICE) as WifiManager
                mlock = wm.createMulticastLock("classcap-discovery").apply { setReferenceCounted(false); acquire() }
            }
        }
        Thread {
            Thread.sleep(PairingWindow.WINDOW_MS + 500)
            if (!pairing.isOpen) closePairing()
        }.apply { isDaemon = true; start() }
        return s
    }

    @Synchronized fun closePairing() {
        pairing.close()
    }

    private fun onPaired() = closePairing()

    fun startService(ctx: Context) {
        val i = Intent(ctx, HeadsetService::class.java)
        runCatching { ctx.startForegroundService(i) }.onFailure { Log.w(TAG, "cannot start the headset service now: ${it.javaClass.simpleName}") }
    }

    fun stopService(ctx: Context) {
        ctx.startService(Intent(ctx, HeadsetService::class.java).setAction(HeadsetService.ACTION_STOP))
    }
}
