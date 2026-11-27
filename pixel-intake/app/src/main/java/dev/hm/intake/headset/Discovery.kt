package dev.hm.intake.headset

import org.json.JSONArray
import org.json.JSONObject
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.Inet4Address
import java.net.InetSocketAddress
import java.net.NetworkInterface

/** §9.8 discovery on UDP 8801. */
object Discovery {
    const val PORT = 8801

    /** The reply to one datagram, or null when the phone must stay silent. */
    fun reply(msg: String, id: PhoneIdentity, port: Int, addrs: List<String>, pairingOpen: Boolean): String? {
        val o = runCatching { JSONObject(msg) }.getOrNull() ?: return null
        if (o.optInt("v", 0) != 1) return null
        val answer = when (o.optString("hm")) {
            "pair?" -> pairingOpen
            "where?" -> o.optString("phone_id") == id.phoneId
            else -> false
        }
        if (!answer) return null
        return JSONObject().put("hm", "here").put("v", 1).put("phone_id", id.phoneId).put("name", id.name).put("port", port)
            .put("spki_sha256", id.spkiSha256).put("addrs", JSONArray(addrs)).toString()
    }

    /** Every site-local IPv4 address of an up interface (Wi-Fi and hotspot): 10/8, 172.16/12, 192.168/16. */
    fun siteLocalIpv4(): List<String> = runCatching {
        NetworkInterface.getNetworkInterfaces().toList().filter { it.isUp && !it.isLoopback }
            .flatMap { it.inetAddresses.toList() }.filterIsInstance<Inet4Address>()
            .filter { it.isSiteLocalAddress }.map { it.hostAddress ?: "" }.filter { it.isNotEmpty() }.distinct()
    }.getOrDefault(emptyList())
}

/** Answers discovery datagrams while the headset server runs. */
class DiscoveryResponder(
    private val identity: () -> PhoneIdentity,
    private val httpsPort: Int,
    private val pairingOpen: () -> Boolean,
    private val udpPort: Int = Discovery.PORT,
    private val onError: (Exception) -> Unit = {},
) {
    @Volatile private var sock: DatagramSocket? = null
    @Volatile private var running = false

    fun start() {
        if (running) return
        running = true
        Thread({
            try {
                val s = DatagramSocket(null).apply { reuseAddress = true; broadcast = true; bind(InetSocketAddress(udpPort)) }
                sock = s
                val buf = ByteArray(2048)
                while (running) {
                    val p = DatagramPacket(buf, buf.size)
                    try { s.receive(p) } catch (e: Exception) { if (!running) break else continue }
                    val msg = String(p.data, p.offset, p.length, Charsets.UTF_8)
                    try {
                        val r = Discovery.reply(msg, identity(), httpsPort, Discovery.siteLocalIpv4(), pairingOpen()) ?: continue
                        val b = r.toByteArray(Charsets.UTF_8)
                        s.send(DatagramPacket(b, b.size, p.socketAddress))
                    } catch (e: Exception) { onError(e) }
                }
            } catch (e: Exception) {
                onError(e)
            } finally {
                runCatching { sock?.close() }
            }
        }, "hm-discovery").apply { isDaemon = true; start() }
    }

    fun stop() { running = false; runCatching { sock?.close() } }
}
