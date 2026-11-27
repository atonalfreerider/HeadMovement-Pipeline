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
import androidx.compose.runtime.setValue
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Finished classes on the PC and, per paired headset, Send to headset / Remove from headset.
 * Polls every 10 s while visible. Headset pairing happens on the PC (adb), not here.
 */
@Composable
fun ClassesScreen(vm: AppViewModel, cloud: CloudViewModel) {
    var pcOpen by androidx.compose.runtime.saveable.rememberSaveable { androidx.compose.runtime.mutableStateOf(false) }
    if (pcOpen) {
        Column(Modifier.fillMaxSize()) {
            androidx.compose.material3.TextButton(onClick = { pcOpen = false }) { Text("< Classes on this phone") }
            PcClassesScreen(vm)
        }
    } else PhoneClasses(cloud) { pcOpen = true }
}

/** Classes on the phone's shelf (served to paired headsets) and on the cloud shelf (hm/shelf/), with Download. */
@Composable
private fun PhoneClasses(cloud: CloudViewModel, openPc: () -> Unit) {
    val local by cloud.localClasses.collectAsStateWithLifecycle()
    val remote by cloud.remoteClasses.collectAsStateWithLifecycle()
    val remoteErr by cloud.remoteError.collectAsStateWithLifecycle()
    val heads by cloud.headsets.collectAsStateWithLifecycle()
    val changed by cloud.shelfChanged.collectAsStateWithLifecycle()
    val jobs by cloud.jobs.collectAsStateWithLifecycle()
    var confirmRemove by androidx.compose.runtime.remember { androidx.compose.runtime.mutableStateOf<String?>(null) }
    LaunchedEffect(changed, jobs.values.count { it.shelf == "done" }) { cloud.refreshLocal(); cloud.refreshRemote() }
    val active = heads.values.filter { !it.revoked }.sortedBy { it.name }
    LazyColumn(Modifier.fillMaxSize()) {
        item {
            Row(Modifier.fillMaxWidth().padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Classes on this phone", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                OutlinedButton(onClick = { cloud.refreshLocal(); cloud.refreshRemote() }) { Text("Refresh") }
            }
            if (active.isEmpty()) Text("No headset paired: Headsets -> Pair a headset.", Modifier.padding(horizontal = 12.dp), style = MaterialTheme.typography.bodySmall)
        }
        if (local.isEmpty()) item { Text("None yet. Finished cloud jobs download here by themselves.", Modifier.padding(12.dp)) }
        items(local, key = { "l-" + it.classId + it.tier }) { e ->
            Card(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
                Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(e.title, style = MaterialTheme.typography.titleSmall)
                            if (e.subtitle.isNotBlank()) Text(e.subtitle, style = MaterialTheme.typography.bodySmall)
                            Text("${e.classId} · v${e.version.take(6)} · ${e.tier} · ${fmtBytes(e.bytes)}", style = MaterialTheme.typography.bodySmall)
                        }
                        androidx.compose.material3.TextButton(onClick = { confirmRemove = e.classId }) { Text("Remove") }
                    }
                    active.filter { it.tier == e.tier }.forEach { h ->
                        val wanted = e.classId in h.wanted
                        val inst = h.installed.firstOrNull { it.classId == e.classId }
                        val line = when {
                            inst != null && inst.version == e.version -> "On headset"
                            inst != null -> "On headset (older ${inst.version.take(6)})" + if (wanted) ", update waiting" else ""
                            wanted -> "Waiting for the headset's next sync"
                            else -> "Not on headset"
                        }
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Column(Modifier.weight(1f)) {
                                Text(h.name, style = MaterialTheme.typography.labelLarge)
                                Text(line, style = MaterialTheme.typography.bodySmall)
                            }
                            if (wanted) OutlinedButton(onClick = { cloud.setWanted(h.name, e.classId, false) }) { Text("Remove from headset") }
                            else Button(onClick = { cloud.setWanted(h.name, e.classId, true) }) { Text("Send to headset") }
                        }
                    }
                }
            }
        }
        item {
            Text("On the cloud shelf (hm/shelf)", Modifier.padding(start = 12.dp, top = 12.dp), style = MaterialTheme.typography.titleMedium)
            remoteErr?.let { Text(it, Modifier.padding(12.dp), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
        }
        val rs = remote
        if (rs == null && remoteErr == null) item { Text("Loading…", Modifier.padding(12.dp)) }
        if (rs != null && rs.isEmpty()) item { Text("Nothing published on the volume yet.", Modifier.padding(12.dp)) }
        if (rs != null) items(rs, key = { "r-" + it.entryKey }) { r ->
            Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(r.entry.title, style = MaterialTheme.typography.bodyMedium)
                    Text("${r.entry.classId} · v${r.entry.version.take(6)} · ${r.entry.tier} · ${fmtBytes(r.entry.bytes)}", style = MaterialTheme.typography.bodySmall)
                }
                if (r.local) Text("on phone", style = MaterialTheme.typography.labelMedium)
                else OutlinedButton(onClick = { cloud.download(r.entry) }) { Text("Download") }
            }
        }
        item {
            androidx.compose.material3.TextButton(onClick = openPc, modifier = Modifier.padding(8.dp)) { Text("Classes on the PC (dev) >") }
        }
    }
    confirmRemove?.let { id ->
        androidx.compose.material3.AlertDialog(
            onDismissRequest = { confirmRemove = null },
            title = { Text("Remove $id from this phone?") },
            text = { Text("Its files are deleted from the phone and headsets stop being offered it. It stays on the cloud shelf and can be downloaded again.") },
            confirmButton = { androidx.compose.material3.TextButton(onClick = { cloud.removeLocal(id); confirmRemove = null }) { Text("Remove") } },
            dismissButton = { androidx.compose.material3.TextButton(onClick = { confirmRemove = null }) { Text("Cancel") } },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PcClassesScreen(vm: AppViewModel) {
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
            Text(c.classId, style = MaterialTheme.typography.bodySmall)
            if (c.blockers.isNotEmpty()) {
                Text("Not ready yet: " + c.blockers.joinToString("; "),
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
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
