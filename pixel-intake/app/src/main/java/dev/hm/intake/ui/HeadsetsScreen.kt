package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay

/** The phone's headset server: on/off, addresses, pairing code + key check, paired headsets and Revoke. */
@Composable
fun HeadsetsScreen(cloud: CloudViewModel) {
    val srv by cloud.server.collectAsStateWithLifecycle()
    val heads by cloud.headsets.collectAsStateWithLifecycle()
    val pw by cloud.pairing.collectAsStateWithLifecycle()
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    var revoke by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) { cloud.refreshAddrs(); while (true) { now = System.currentTimeMillis(); delay(1000) } }
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("Headset server", style = MaterialTheme.typography.titleMedium)
                Text(when {
                    srv.running -> "on · https port ${srv.port} · TLS key: ${srv.tlsMode}"
                    srv.starting -> "starting…"
                    else -> "off"
                }, style = MaterialTheme.typography.bodySmall)
            }
            Switch(srv.running || srv.starting, { cloud.setServer(it) })
        }
        srv.error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
        srv.identity?.let { id ->
            Text("Phone id ${id.phoneId} · key check ${id.keyCheck}", style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
        }
        Text("Addresses (Wi-Fi / hotspot): " + srv.addrs.ifEmpty { listOf("none: join Wi-Fi or turn on the hotspot") }.joinToString(", "),
            style = MaterialTheme.typography.bodySmall)
        Text("The server turns on by itself while a headset is paired. Same Wi-Fi as the Quest, or the Quest on this phone's hotspot (guest networks with client isolation block it).",
            style = MaterialTheme.typography.bodySmall)

        HorizontalDivider()
        val open = pw?.let { !it.closed && now < it.expiresMs } == true
        if (open) {
            val p = pw!!
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("On the Quest: Classes -> Pair with phone, enter", style = MaterialTheme.typography.bodyMedium)
                    Text(p.code.chunked(3).joinToString(" "), fontSize = 40.sp, fontFamily = FontFamily.Monospace)
                    Text("valid ${(p.expiresMs - now) / 1000} s · single use · ${5 - p.tries} tries left", style = MaterialTheme.typography.bodySmall)
                    srv.identity?.let { Text("Key check (must match the Quest): ${it.keyCheck}", style = MaterialTheme.typography.titleSmall) }
                    Text("If the Quest cannot find the phone, type one of: ${srv.addrs.joinToString(", ")}", style = MaterialTheme.typography.bodySmall)
                    OutlinedButton(onClick = { cloud.cancelPairing() }) { Text("Stop pairing") }
                }
            }
        } else {
            pw?.takeIf { it.tooMany }?.let { Text("Pairing stopped after 5 wrong codes.", color = MaterialTheme.colorScheme.error) }
            Button(onClick = { cloud.pair() }) { Text("Pair a headset") }
        }

        HorizontalDivider()
        Text("Paired headsets", style = MaterialTheme.typography.titleSmall)
        val list = heads.values.sortedBy { it.name }
        if (list.isEmpty()) Text("None yet.", style = MaterialTheme.typography.bodySmall)
        list.forEach { h ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(h.name, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                        if (h.revoked) {
                            Text("revoked", color = MaterialTheme.colorScheme.error)
                            TextButton(onClick = { cloud.forgetHeadset(h.name) }) { Text("Forget") }
                        } else OutlinedButton(onClick = { revoke = h.name }) { Text("Revoke") }
                    }
                    Text("tier ${h.tier} · last seen ${h.lastSeen?.let { fmtTime(it * 1000) } ?: "never"}", style = MaterialTheme.typography.bodySmall)
                    Text("installed: " + h.installed.joinToString { "${it.classId} (${it.version.take(6)})" }.ifEmpty { "none reported" }, style = MaterialTheme.typography.bodySmall)
                    Text("free: ${h.freeBytes?.let { fmtBytes(it) } ?: "unknown"} · app ${h.appVersion ?: "?"} · wanted ${h.wanted.size}", style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
    revoke?.let { n ->
        AlertDialog(onDismissRequest = { revoke = null }, title = { Text("Revoke $n?") },
            text = { Text("Its token stops working at once. Pair it again to use it with this phone.") },
            confirmButton = { TextButton(onClick = { cloud.revoke(n); revoke = null }) { Text("Revoke") } },
            dismissButton = { TextButton(onClick = { revoke = null }) { Text("Cancel") } })
    }
}
