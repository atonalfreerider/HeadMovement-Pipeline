package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import dev.hm.intake.net.ClassHeadset
import dev.hm.intake.net.ClassInfo
import dev.hm.intake.net.HeadsetInfo
import dev.hm.intake.net.HeadsetStatus
import dev.hm.intake.net.RouteState
import dev.hm.intake.net.Tri
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Finished classes on the PC and, per paired headset, Send to headset / Remove from headset.
 * Polls every 10 s while visible. Headset pairing happens on the PC (adb), not here.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ClassesScreen(vm: AppViewModel) {
    val ui by vm.classes.collectAsStateWithLifecycle()
    val route by vm.intakeRoute.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    LaunchedEffect(lifecycle) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            while (true) {
                vm.refreshClasses()
                delay(10_000)
            }
        }
    }
    val offline = route is RouteState.Down
    PullToRefreshBox(
        isRefreshing = ui.refreshing && ui.loaded,
        onRefresh = { scope.launch { vm.invalidateRoutes(); vm.refreshClasses() } },
        modifier = Modifier.fillMaxSize(),
    ) {
        LazyColumn(Modifier.fillMaxSize()) {
            item {
                Row(Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text("Classes", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                    RouteChip(route)
                }
            }
            ui.error?.let { e -> item { Text(e, Modifier.padding(12.dp), color = MaterialTheme.colorScheme.error) } }
            if (ui.loaded && ui.headsets.none { !it.revoked }) item {
                Text("No headset paired. Pair one on the PC: python -m dancecap.intake_server pair-headset --name quest3 ... (see docs/REMOTE_AND_HEADSET.md §5.5).",
                    Modifier.padding(horizontal = 12.dp, vertical = 4.dp), style = MaterialTheme.typography.bodySmall)
            }
            if (ui.loaded && ui.classes.isEmpty()) item { Text("No finished classes on the PC yet.", Modifier.padding(16.dp)) }
            if (!ui.loaded && ui.error == null) item { Text("Loading…", Modifier.padding(16.dp)) }
            items(ui.classes, key = { it.classId }) { c ->
                ClassCard(c, ui.headsets.filter { !it.revoked }, ui.pending, enabled = !offline, vm)
            }
        }
    }
}

@Composable
private fun ClassCard(c: ClassInfo, headsets: List<HeadsetInfo>, pending: Set<Pair<String, String>>, enabled: Boolean, vm: AppViewModel) {
    Card(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(c.title, style = MaterialTheme.typography.titleSmall)
                    if (c.subtitle.isNotBlank()) Text(c.subtitle, style = MaterialTheme.typography.bodySmall)
                }
                AssistChip(onClick = {}, enabled = false, label = { Text(if (c.hasSplats) "splats" else "mesh only") })
            }
            Text("${c.classId}  ·  consent to publish: lead ${c.leadPublication.label}, follow ${c.followPublication.label}",
                style = MaterialTheme.typography.bodySmall,
                color = if (c.leadPublication == Tri.YES && c.followPublication == Tri.YES) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.error)
            if (!c.publishable) {
                Text("Cannot be sent: " + c.blockers.joinToString("; ").ifEmpty { "not publishable" },
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            }
            headsets.forEach { h ->
                val st = c.headsets[h.name] ?: ClassHeadset(false, null, null, null)
                val busy = (c.classId to h.name) in pending
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Column(Modifier.weight(1f)) {
                        Text(h.name, style = MaterialTheme.typography.labelLarge)
                        Text(statusLine(st), style = MaterialTheme.typography.bodySmall,
                            color = if (st.status == HeadsetStatus.FAILED) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    if (st.wanted) {
                        OutlinedButton(enabled = enabled && !busy, onClick = { vm.removeFromHeadset(c.classId, h.name) }) { Text("Remove from headset") }
                    } else {
                        Button(enabled = enabled && !busy, onClick = { vm.sendToHeadset(c.classId, h.name) }) { Text("Send to headset") }
                    }
                }
            }
            if (!enabled) Text("PC not reachable: connect USB (adb reverse) or Tailscale.", style = MaterialTheme.typography.bodySmall)
        }
    }
}

private fun statusLine(h: ClassHeadset): String = when (h.status) {
    HeadsetStatus.PUBLISHING -> "Publishing…" + (h.job?.label?.takeIf { it.isNotBlank() }?.let { " ($it)" } ?: "")
    HeadsetStatus.FAILED -> "Failed" + (h.job?.label?.takeIf { it.isNotBlank() }?.let { ": $it" } ?: "")
    HeadsetStatus.ON_HEADSET -> "On headset (${h.installedVersion})"
    HeadsetStatus.WAITING -> "Waiting for headset" + (h.installedVersion?.let { " (has old $it)" } ?: "")
    HeadsetStatus.NOT_SENT -> if (h.installedVersion != null) "On headset (unmarked)" else "Not on headset"
}
