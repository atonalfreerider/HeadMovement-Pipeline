package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle

@Composable
fun SettingsScreen(vm: AppViewModel) {
    val state by vm.state.collectAsStateWithLifecycle()
    val pair by vm.pairStatus.collectAsStateWithLifecycle()
    val online by vm.online.collectAsStateWithLifecycle()
    val s = state.settings
    var intake by remember { mutableStateOf(s.intakeUrl) }
    var monitor by remember { mutableStateOf(s.monitorUrl) }
    var gap by remember { mutableStateOf(s.gapMin.toString()) }
    var paste by remember { mutableStateOf("") }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Pairing: $pair", style = MaterialTheme.typography.titleSmall)
        Text("PC: " + when (online) { true -> "online"; false -> "offline - uploads queued"; null -> "unknown" })
        OutlinedTextField(paste, { paste = it }, Modifier.fillMaxWidth(), label = { Text("Paste hmintake://pair?... link") })
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(enabled = paste.isNotBlank(), onClick = { vm.pair(paste.trim()); paste = ""; intake = vm.store.value.settings.intakeUrl }) { Text("Pair") }
            OutlinedButton(onClick = { vm.unpair() }) { Text("Unpair") }
            OutlinedButton(onClick = { vm.testConnection() }) { Text("Test connection") }
        }
        OutlinedTextField(intake, { intake = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Intake URL") })
        OutlinedTextField(monitor, { monitor = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Monitor URL") })
        OutlinedTextField(gap, { gap = it.filter(Char::isDigit) }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Batch gap (minutes)") })
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Wi-Fi only by default", Modifier.weight(1f))
            Switch(s.wifiOnlyDefault, { v -> vm.store.settings { it.copy(wifiOnlyDefault = v) } })
        }
        Button(onClick = {
            vm.store.settings {
                it.copy(intakeUrl = intake.trim().trimEnd('/'), monitorUrl = monitor.trim(), gapMin = gap.toIntOrNull()?.coerceIn(1, 240) ?: it.gapMin)
            }
            vm.say("saved")
        }) { Text("Save") }
        Text("Cleartext http is allowed only for 127.0.0.1, localhost and 10.0.2.2 (use adb reverse tcp:8800 tcp:8800).",
            style = MaterialTheme.typography.bodySmall)
    }
}
