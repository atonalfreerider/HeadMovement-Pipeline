package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle

@Composable
fun TakesScreen(vm: AppViewModel, onBatch: () -> Unit) {
    val state by vm.state.collectAsStateWithLifecycle()
    val groups by vm.groups.collectAsStateWithLifecycle()
    LaunchedEffect(state.clips.size, state.excluded.size, state.settings.gapMin) { vm.regroup() }

    Column(Modifier.fillMaxWidth()) {
        Row(Modifier.fillMaxWidth().padding(8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { vm.regroup() }) { Text("Regroup") }
            if (state.excluded.isNotEmpty()) OutlinedButton(onClick = { vm.restoreExcluded() }) { Text("Restore ${state.excluded.size} excluded") }
        }
        Text(
            "Clips that overlap by 5 s or more are one take; clips without a recording time are grouped by arrival (gap ${state.settings.gapMin} min).",
            Modifier.padding(horizontal = 12.dp), style = MaterialTheme.typography.bodySmall,
        )
        LazyColumn(Modifier.fillMaxWidth()) {
            itemsIndexed(groups) { gi, ids ->
                Card(Modifier.fillMaxWidth().padding(8.dp)) {
                    Column(Modifier.padding(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Take ${gi + 1}: ${ids.size} camera(s)", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
                            if (gi + 1 < groups.size) TextButton(onClick = { vm.merge(gi, gi + 1) }) { Text("Merge next") }
                            Button(enabled = ids.isNotEmpty(), onClick = { vm.newBatch(ids); onBatch() }) { Text("Batch") }
                        }
                        ids.forEachIndexed { ci, id ->
                            val c = state.clips[id] ?: return@forEachIndexed
                            Row(Modifier.padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text("%02d".format(ci + 1), Modifier.width(24.dp))
                                Thumb(c, Modifier.size(80.dp, 45.dp))
                                Spacer(Modifier.width(6.dp))
                                Column(Modifier.weight(1f)) {
                                    Text(c.displayName, maxLines = 1, style = MaterialTheme.typography.bodyMedium)
                                    Text("${fmtTime(c.creationTimeMs)}  ${fmtDur(c.durationMs)}", style = MaterialTheme.typography.bodySmall)
                                }
                                TextButton(onClick = { vm.reorder(gi, ci, ci - 1) }, enabled = ci > 0) { Text("Up") }
                                TextButton(onClick = { vm.split(gi, ci) }, enabled = ci > 0) { Text("Split") }
                                TextButton(onClick = { vm.moveToNext(gi, ci) }) { Text("Move") }
                                TextButton(onClick = { vm.exclude(gi, ci) }) { Text("X") }
                            }
                        }
                    }
                }
            }
        }
    }
}
