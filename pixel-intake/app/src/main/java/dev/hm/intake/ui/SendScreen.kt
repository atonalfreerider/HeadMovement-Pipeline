package dev.hm.intake.ui

import android.provider.MediaStore
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.logic.FormRules
import dev.hm.intake.logic.Warnings
import dev.hm.intake.model.Batch
import dev.hm.intake.model.BatchState
import kotlinx.coroutines.delay

@Composable
fun SendScreen(vm: AppViewModel, cloud: CloudViewModel, onJobs: () -> Unit = {}) {
    val state by vm.state.collectAsStateWithLifecycle()
    val sel by vm.selectedBatch.collectAsStateWithLifecycle()
    val batches = state.batches.values.sortedByDescending { it.createdMs }
    val b = batches.firstOrNull { it.batchId == sel } ?: batches.firstOrNull()
    if (b == null) {
        Text("No batch yet. Select clips in Inbox or a take in Takes, then tap New batch.", Modifier.padding(16.dp))
        return
    }
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            batches.take(4).forEach { x ->
                FilterChip(x.batchId == b.batchId, { vm.selectedBatch.value = x.batchId },
                    label = { Text((x.take ?: x.form.take).takeLast(14), maxLines = 1) })
            }
        }
        if (b.state == BatchState.DRAFT) DraftForm(vm, b, cloud, onJobs) else SentStatus(vm, b)
        CloudJobsOf(cloud, b.batchId, onJobs)
    }
}

@Composable
private fun DraftForm(vm: AppViewModel, b: Batch, cloud: CloudViewModel, onJobs: () -> Unit) {
    val state by vm.state.collectAsStateWithLifecycle()
    val f = b.form
    val clips = b.clipIds.mapNotNull { state.clips[it] }
    val all = state.clips.values.toList()
    val problems = FormRules.validate(f, clips.size, clips.sumOf { it.size })
    fun upd(fn: (dev.hm.intake.model.TakeForm) -> dev.hm.intake.model.TakeForm) = vm.updateForm(b.batchId, fn)

    Text("Cameras (camera order = upload order)", style = MaterialTheme.typography.titleSmall)
    clips.forEachIndexed { i, c ->
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("%02d %s".format(i + 1, c.displayName), Modifier.weight(1f), maxLines = 1)
            TextButton(onClick = { vm.moveClipInBatch(b.batchId, i, -1) }, enabled = i > 0) { Text("Up") }
            TextButton(onClick = { vm.moveClipInBatch(b.batchId, i, 1) }, enabled = i < clips.size - 1) { Text("Down") }
        }
        Warnings.forClip(c, all).forEach { Text("  ! $it", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
    }
    Text("Total ${fmtBytes(clips.sumOf { it.size })}", style = MaterialTheme.typography.bodySmall)

    OutlinedTextField(f.take, { v -> upd { it.copy(take = v.trim()) } }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Take id") })
    DancerFields("Lead", f.leadName, f.leadStatureM,
        { v -> upd { it.copy(leadName = v) } }, { v -> upd { it.copy(leadStatureM = v) } })
    DancerFields("Follow", f.followName, f.followStatureM,
        { v -> upd { it.copy(followName = v) } }, { v -> upd { it.copy(followStatureM = v) } })
    Text("Level")
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        FormRules.LEVELS.forEach { l -> FilterChip(f.level == l, { upd { it.copy(level = l) } }, label = { Text(l) }) }
    }
    Text("Category")
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        FormRules.CATEGORIES.forEach { l -> FilterChip(f.category == l, { upd { it.copy(category = l) } }, label = { Text(l) }) }
    }
    OutlinedTextField(f.date ?: "", { v -> upd { it.copy(date = v.ifBlank { null }) } }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Date YYYY-MM-DD") })
    OutlinedTextField(f.songTitle ?: "", { v -> upd { it.copy(songTitle = v.ifBlank { null }) } }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Song title (optional)") })
    OutlinedTextField(f.songArtist ?: "", { v -> upd { it.copy(songArtist = v.ifBlank { null }) } }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Song artist (optional)") })
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Wi-Fi only", Modifier.weight(1f))
        Switch(f.wifiOnly, { v -> upd { it.copy(wifiOnly = v) } })
    }
    problems.forEach { Text("${it.field}: ${it.message}", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
    RunInCloud(cloud, b, clips.map { it.id to it.displayName }, FormRules.canSend(f, clips.size, clips.sumOf { it.size }), onJobs)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(enabled = FormRules.canSend(f, clips.size, clips.sumOf { it.size }), onClick = { vm.send(b.batchId) }) { Text("Send to PC (dev)") }
        OutlinedButton(onClick = { vm.discardDraft(b.batchId); vm.selectedBatch.value = null }) { Text("Discard") }
    }
}

@Composable
private fun DancerFields(
    role: String, name: String, stature: Double?,
    onName: (String) -> Unit, onStature: (Double?) -> Unit,
) {
    var st by remember(role) { mutableStateOf(stature?.toString() ?: "") }
    Text(role, style = MaterialTheme.typography.titleSmall)
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedTextField(name, onName, Modifier.weight(2f), singleLine = true, label = { Text("Name") })
        OutlinedTextField(st, { v -> st = v; onStature(v.replace(',', '.').toDoubleOrNull()) }, Modifier.weight(1f), singleLine = true,
            label = { Text("Height m") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
    }
}

@Composable
private fun SentStatus(vm: AppViewModel, b: Batch) {
    val ctx = LocalContext.current
    val state by vm.state.collectAsStateWithLifecycle()
    var confirm by remember { mutableStateOf(false) }
    LaunchedEffect(b.batchId) {
        while (true) { vm.poll(b.batchId); delay(5_000) }
    }
    val mediaDelete = rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { r ->
        vm.say(if (r.resultCode == android.app.Activity.RESULT_OK) "gallery copies deleted" else "gallery delete cancelled")
    }
    Text(b.take ?: b.label, style = MaterialTheme.typography.titleMedium)
    Text("Batch: ${b.state.wire}")
    Text("Job: ${b.jobId ?: "-"}")
    b.jobLine?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
    b.lastError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    b.serverWarnings.forEach { Text("! $it", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
    val verifiedAll = b.clipIds.all { state.upload(b.batchId, it)?.verified == true }
    Text(if (verifiedAll) "All files verified on the PC." else "Some files not yet verified.", style = MaterialTheme.typography.bodySmall)
    Text("Pod steps wait for approval on the PC (analysis resume <run> --yes).", style = MaterialTheme.typography.bodySmall)
    OutlinedButton(enabled = verifiedAll, onClick = { confirm = true }) { Text("Delete local copies") }
    if (confirm) {
        val (files, media) = vm.localCopiesFor(b.batchId) ?: (emptyList<java.io.File>() to emptyList())
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text("Delete local copies?") },
            text = { Text("${files.size} copy(ies) in app storage will be deleted. ${media.size} gallery video(s) will need a second system confirmation. The PC keeps its verified copies.") },
            confirmButton = {
                TextButton(onClick = {
                    confirm = false
                    vm.deleteAppCopies(b.batchId)
                    if (media.isNotEmpty()) {
                        val pi = MediaStore.createDeleteRequest(ctx.contentResolver, media)
                        mediaDelete.launch(IntentSenderRequest.Builder(pi.intentSender).build())
                    }
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text("Cancel") } },
        )
    }
}

/** "Run in cloud": pick the one video (mono), see the estimate, confirm. Nothing is spent before the confirm. */
@Composable
private fun RunInCloud(cloud: CloudViewModel, b: Batch, clips: List<Pair<String, String>>, formOk: Boolean, onJobs: () -> Unit) {
    val keys by cloud.keys.collectAsStateWithLifecycle()
    val plan by cloud.planUi.collectAsStateWithLifecycle()
    var pick by remember { mutableStateOf(false) }
    Button(enabled = formOk && keys.checked && clips.isNotEmpty(), onClick = {
        if (clips.size == 1) cloud.plan(b.batchId, clips[0].first, false) else pick = true
    }) { Text("Run in cloud") }
    if (!keys.checked) Text("Run in cloud needs the cloud keys checked (More -> Settings -> Cloud).", style = MaterialTheme.typography.bodySmall)
    else if (clips.size > 1) Text("Several videos: the cloud runs one of them, mono (one view). Multi-view is not automatic yet.", style = MaterialTheme.typography.bodySmall)
    if (pick) AlertDialog(
        onDismissRequest = { pick = false },
        title = { Text("Which video? (mono, one view)") },
        text = {
            Column {
                clips.forEach { (id, name) -> TextButton(onClick = { pick = false; cloud.plan(b.batchId, id, true) }) { Text(name) } }
            }
        },
        confirmButton = {},
        dismissButton = { TextButton(onClick = { pick = false }) { Text("Cancel") } },
    )
    val p = plan
    if (p != null && p.batchId == b.batchId) PlanDialog(cloud, p, onJobs)
}

@Composable
private fun PlanDialog(cloud: CloudViewModel, p: CloudViewModel.PlanUi, onJobs: () -> Unit) {
    var title by remember(p.clipId) { mutableStateOf(p.title) }
    val best = p.plan?.best
    val (_, reqProblems) = remember(p, title) { cloud.requestFor(p.batchId, p.clipId, title) }
    val canRun = !p.loading && best != null && p.problems.isEmpty() && reqProblems.isEmpty()
    AlertDialog(
        onDismissRequest = { cloud.closePlan() },
        title = { Text(if (p.mono) "Run in cloud: mono (one view)" else "Run in cloud") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("${p.clipName} · ${fmtDur((p.durationS * 1000).toLong())}", style = MaterialTheme.typography.bodySmall)
                if (p.loading) { Text(p.status.ifEmpty { "planning…" }); androidx.compose.material3.LinearProgressIndicator(Modifier.fillMaxWidth()) }
                p.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Class title") })
                if (best != null) {
                    Text("${best.count}x ${best.gpu.label} (${p.plan!!.chunks} chunk(s) of ≤${p.deploy?.estimate?.chunkS?.toInt() ?: 26} s)", style = MaterialTheme.typography.titleSmall)
                    Text("about %.0f min, about $%.2f ($%.2f/h)".format(best.estMinutes, best.estUsd, best.priceHr))
                    Text("limits: max $%.2f, max %d min (the pod stops itself at the limit)".format(best.maxUsd, best.maxMinutes), style = MaterialTheme.typography.bodySmall)
                    Text("today: $%.2f spent + $%.2f running + this max $%.2f of the $%.0f daily cap".format(p.todaySpent, p.committed, best.maxUsd, p.dailyCap),
                        style = MaterialTheme.typography.bodySmall)
                    val others = p.plan.candidates.drop(1)
                    if (others.isNotEmpty()) Text("if out of stock, then: " + others.joinToString { "${it.count}x ${it.gpu.label}" }, style = MaterialTheme.typography.bodySmall)
                }
                (p.problems + reqProblems).forEach { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
                p.plan?.skipped?.takeIf { it.isNotEmpty() && best == null }?.forEach { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = { TextButton(enabled = canRun, onClick = { cloud.confirmRun(title); onJobs() }) { Text("Upload and run") } },
        dismissButton = { TextButton(onClick = { cloud.closePlan() }) { Text("Cancel") } },
    )
}

@Composable
private fun CloudJobsOf(cloud: CloudViewModel, batchId: String, onJobs: () -> Unit) {
    val jobs by cloud.jobs.collectAsStateWithLifecycle()
    val mine = jobs.values.filter { it.batchId == batchId }.sortedByDescending { it.createdMs }
    if (mine.isEmpty()) return
    Text("Cloud jobs of this batch", style = MaterialTheme.typography.titleSmall)
    mine.forEach { j ->
        TextButton(onClick = onJobs) { Text("${j.jobId}: ${dev.hm.intake.work.Notifications.jobLine(j)}") }
    }
}
