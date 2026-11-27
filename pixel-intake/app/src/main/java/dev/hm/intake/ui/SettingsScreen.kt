package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.auth.Pairing
import dev.hm.intake.model.Settings
import dev.hm.intake.net.RouteSelector

/** null = ok (or empty: optional), else the error message. */
private fun remoteError(u: String): String? =
    if (u.isBlank()) null else runCatching { Pairing.checkRemoteBaseUrl(u.trim()) }.exceptionOrNull()?.message

private fun usbError(u: String): String? =
    if (u.isBlank()) "required" else runCatching { Pairing.checkBaseUrl(u.trim()) }.exceptionOrNull()?.message

@Composable
fun SettingsScreen(vm: AppViewModel, cloud: CloudViewModel) {
    val state by vm.state.collectAsStateWithLifecycle()
    val pair by vm.pairStatus.collectAsStateWithLifecycle()
    val route by vm.intakeRoute.collectAsStateWithLifecycle()
    val test by vm.routeTest.collectAsStateWithLifecycle()
    val s = state.settings
    var intake by remember { mutableStateOf(s.intakeUrl) }
    var monitor by remember { mutableStateOf(s.monitorUrl) }
    var rIntake by remember { mutableStateOf(s.remoteIntakeUrl) }
    var rMonitor by remember { mutableStateOf(s.remoteMonitorUrl) }
    var gap by remember { mutableStateOf(s.gapMin.toString()) }
    var paste by remember { mutableStateOf("") }
    // a pasted Tailscale pairing link fills remoteIntakeUrl: reflect it in the field
    LaunchedEffect(s.intakeUrl, s.remoteIntakeUrl) { intake = s.intakeUrl; rIntake = s.remoteIntakeUrl }
    LaunchedEffect(Unit) { vm.healthPing() }

    val errUsbIntake = usbError(intake)
    val errUsbMonitor = usbError(monitor)
    val errRIntake = remoteError(rIntake)
    val errRMonitor = remoteError(rMonitor)
    val valid = listOf(errUsbIntake, errUsbMonitor, errRIntake, errRMonitor).all { it == null }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        CloudSettingsSection(cloud)
        HorizontalDivider()
        Text("PC (optional, development)", style = MaterialTheme.typography.titleSmall)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Pairing: $pair", Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
            RouteChip(route)
        }
        OutlinedTextField(paste, { paste = it }, Modifier.fillMaxWidth(), label = { Text("Paste hmintake://pair?... link") })
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(enabled = paste.isNotBlank(), onClick = { vm.pair(paste.trim()); paste = "" }) { Text("Pair") }
            OutlinedButton(onClick = { vm.unpair() }) { Text("Unpair") }
            OutlinedButton(onClick = { vm.testConnection() }) { Text("Test") }
        }

        HorizontalDivider()
        Text("Route to the PC", style = MaterialTheme.typography.titleSmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(Settings.ROUTE_AUTO to "Auto", Settings.ROUTE_USB to "USB", Settings.ROUTE_TAILSCALE to "Tailscale").forEach { (v, l) ->
                FilterChip(selected = s.route == v, onClick = {
                    vm.store.settings { it.copy(route = v) }
                    vm.invalidateRoutes(); vm.healthPing()
                }, label = { Text(l) })
            }
        }
        Text("Auto uses USB when the cable and adb reverse are there, otherwise Tailscale.", style = MaterialTheme.typography.bodySmall)

        Text("USB (adb reverse)", style = MaterialTheme.typography.labelLarge)
        UrlField(intake, { intake = it }, "Intake URL", errUsbIntake)
        UrlField(monitor, { monitor = it }, "Monitor URL", errUsbMonitor)

        Text("Tailscale address", style = MaterialTheme.typography.labelLarge)
        UrlField(rIntake, { rIntake = it }, "Intake, https://<pc>.<tailnet>.ts.net:8443", errRIntake)
        UrlField(rMonitor, { rMonitor = it }, "Monitor, https://<pc>.<tailnet>.ts.net/", errRMonitor)

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { vm.testBoth() }) { Text("Test both") }
        }
        test?.let { t ->
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                listOf(RouteSelector.USB to "USB", RouteSelector.TAILSCALE to "Tailscale").forEach { (k, l) ->
                    val i = t.intake[k]; val m = t.monitor[k]
                    Text("$l  intake: ${i ?: "ok"}  |  monitor: ${m ?: "ok"}",
                        style = MaterialTheme.typography.bodySmall,
                        color = if (i == null) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error)
                }
            }
        }

        HorizontalDivider()
        OutlinedTextField(gap, { gap = it.filter(Char::isDigit) }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Batch gap (minutes)") })
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Wi-Fi only by default", Modifier.weight(1f))
            Switch(s.wifiOnlyDefault, { v -> vm.store.settings { it.copy(wifiOnlyDefault = v) } })
        }
        Button(enabled = valid, onClick = {
            vm.store.settings {
                it.copy(
                    intakeUrl = intake.trim().trimEnd('/'), monitorUrl = monitor.trim(),
                    remoteIntakeUrl = rIntake.trim().trimEnd('/'), remoteMonitorUrl = rMonitor.trim(),
                    gapMin = gap.toIntOrNull()?.coerceIn(1, 240) ?: it.gapMin,
                )
            }
            vm.invalidateRoutes(); vm.healthPing()
            vm.say("saved")
        }) { Text("Save") }
        Text("Cleartext http is allowed only for 127.0.0.1, localhost and 10.0.2.2 (adb reverse tcp:8800 tcp:8800). " +
            "Away from home, install Tailscale on the phone, sign in with the PC's account, and fill the Tailscale address.",
            style = MaterialTheme.typography.bodySmall)
    }
}

@Composable
private fun UrlField(value: String, onChange: (String) -> Unit, label: String, error: String?) {
    OutlinedTextField(
        value, onChange, Modifier.fillMaxWidth(), singleLine = true, label = { Text(label) },
        isError = error != null, supportingText = error?.let { e -> { Text(e) } },
    )
}
