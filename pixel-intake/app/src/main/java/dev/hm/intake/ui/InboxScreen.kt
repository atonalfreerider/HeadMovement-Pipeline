package dev.hm.intake.ui

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Intent
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.logic.Warnings
import dev.hm.intake.media.MediaScanner
import dev.hm.intake.model.ReceivedVia
import kotlinx.coroutines.delay

@Composable
fun InboxScreen(vm: AppViewModel, onBatch: () -> Unit) {
    val ctx = LocalContext.current
    val state by vm.state.collectAsStateWithLifecycle()
    val access by vm.access.collectAsStateWithLifecycle()
    val receiveUntil by vm.receiveUntilMs.collectAsStateWithLifecycle()
    var selected by remember { mutableStateOf(setOf<String>()) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { vm.rescan() }
    val notifLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(24)) { uris ->
        vm.importUris(uris, ReceivedVia.PICKER)
    }
    LaunchedEffect(Unit) {
        if (vm.access.value == MediaScanner.Access.NONE) permLauncher.launch(MediaScanner.permissions())
    }

    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(receiveUntil) {
        while (receiveUntil > System.currentTimeMillis()) { now = System.currentTimeMillis(); delay(1000) }
        now = System.currentTimeMillis()
    }

    val clips = remember(state) { vm.inboxClips().sortedByDescending { it.dateAddedMs } }
    val all = state.clips.values.toList()

    Column(Modifier.fillMaxWidth()) {
        if (access != MediaScanner.Access.FULL) {
            Surface(color = MaterialTheme.colorScheme.tertiaryContainer, modifier = Modifier.fillMaxWidth()) {
                Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        if (access == MediaScanner.Access.PARTIAL) "Only some videos are visible. Quick Share arrivals may be missed."
                        else "No video access. The Quick Share folder cannot be scanned.",
                        Modifier.weight(1f), style = MaterialTheme.typography.bodySmall,
                    )
                    TextButton(onClick = { permLauncher.launch(MediaScanner.permissions()) }) { Text("Grant all videos") }
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = {
                if (Build.VERSION.SDK_INT >= 33) notifLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                vm.startReceiveMode()
                val qs = Intent("com.google.android.gms.nearby.SHARING_SETTINGS")
                try { ctx.startActivity(qs) } catch (_: ActivityNotFoundException) {
                    try { ctx.startActivity(Intent(Settings.ACTION_SETTINGS)) } catch (_: Exception) { }
                } catch (_: SecurityException) {
                    ctx.startActivity(Intent(Settings.ACTION_SETTINGS))
                }
            }) {
                val left = (receiveUntil - now).coerceAtLeast(0) / 1000
                Text(if (left > 0) "Receive %d:%02d".format(left / 60, left % 60) else "Receive mode")
            }
            OutlinedButton(onClick = {
                picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
            }) { Text("Pick") }
            Spacer(Modifier.weight(1f))
            Button(enabled = selected.isNotEmpty(), onClick = {
                vm.newBatch(selected.toList()); selected = emptySet(); onBatch()
            }) { Text("New batch (${selected.size})") }
        }
        if (clips.isEmpty()) {
            Text(
                "No videos yet. Receive with Quick Share (they land in Download/Quick Share), share videos to ClassCap, or pick them.",
                Modifier.padding(16.dp),
            )
        }
        LazyColumn(Modifier.fillMaxWidth()) {
            items(clips, key = { it.id }) { c ->
                val warns = Warnings.forClip(c, all)
                val sel = c.id in selected
                Card(
                    Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)
                        .clickable { selected = if (sel) selected - c.id else selected + c.id },
                    colors = if (sel) CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer)
                    else CardDefaults.cardColors(),
                ) {
                    Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Checkbox(sel, { selected = if (it) selected + c.id else selected - c.id })
                        Thumb(c)
                        Spacer(Modifier.width(8.dp))
                        Column(Modifier.weight(1f)) {
                            Text(c.displayName, style = MaterialTheme.typography.titleSmall, maxLines = 1)
                            Text(clipSummary(c), style = MaterialTheme.typography.bodySmall)
                            Text("${c.receivedVia.wire}  rec ${fmtTime(c.creationTimeMs)}", style = MaterialTheme.typography.bodySmall)
                            warns.forEach { Text("! $it", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
                        }
                        TextButton(onClick = { vm.removeClip(c.id) }) { Text("Hide") }
                    }
                }
            }
        }
    }
}
