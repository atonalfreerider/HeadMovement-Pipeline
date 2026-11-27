package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.model.BatchState

@Composable
fun UploadsScreen(vm: AppViewModel) {
    val state by vm.state.collectAsStateWithLifecycle()
    val route by vm.intakeRoute.collectAsStateWithLifecycle()
    LaunchedEffect(Unit) { vm.healthPing() }
    val batches = state.batches.values.filter { it.state != BatchState.DRAFT }.sortedByDescending { it.createdMs }
    LazyColumn(Modifier.fillMaxWidth()) {
        item { RouteChip(route, modifier = Modifier.padding(start = 12.dp, top = 8.dp)) }
        if (batches.isEmpty()) item { Text("Nothing sent yet.", Modifier.padding(16.dp)) }
        items(batches, key = { it.batchId }) { b ->
            Card(Modifier.fillMaxWidth().padding(8.dp)) {
                Column(Modifier.padding(8.dp)) {
                    Text(b.take ?: b.label, style = MaterialTheme.typography.titleSmall)
                    Text("state ${b.state.wire}" + (b.jobId?.let { "  job $it" } ?: ""), style = MaterialTheme.typography.bodySmall)
                    b.lastError?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
                    b.clipIds.forEachIndexed { i, id ->
                        val c = state.clips[id]
                        val u = state.upload(b.batchId, id)
                        val size = u?.size?.takeIf { it > 0 } ?: c?.size ?: 0
                        val rec = u?.received ?: 0
                        Text("%02d %s  %s / %s%s".format(
                            i + 1, c?.displayName ?: id.take(8), fmtBytes(rec), fmtBytes(size),
                            when { u?.verified == true -> "  verified"; u?.failed != null -> "  FAILED: ${u.failed}"; else -> "" },
                        ), style = MaterialTheme.typography.bodySmall)
                        LinearProgressIndicator(
                            progress = { if (size > 0) (rec.toFloat() / size).coerceIn(0f, 1f) else 0f },
                            modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
                        )
                    }
                    if (b.state == BatchState.UPLOADING || b.lastError != null) {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(onClick = { vm.pause(b.batchId) }) { Text("Pause") }
                            OutlinedButton(onClick = { vm.retry(b.batchId) }) { Text("Retry") }
                        }
                    }
                }
            }
        }
    }
}
