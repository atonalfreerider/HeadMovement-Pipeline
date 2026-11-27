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
import androidx.compose.material3.Checkbox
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
import dev.hm.intake.model.Consent
import kotlinx.coroutines.delay

@Composable
fun SendScreen(vm: AppViewModel) {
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
        if (b.state == BatchState.DRAFT) DraftForm(vm, b) else SentStatus(vm, b)
    }
}

@Composable
private fun DraftForm(vm: AppViewModel, b: Batch) {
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
    DancerFields("Lead", f.leadName, f.leadStatureM, f.consentLead,
        { v -> upd { it.copy(leadName = v) } }, { v -> upd { it.copy(leadStatureM = v) } }, { v -> upd { it.copy(consentLead = v) } })
    DancerFields("Follow", f.followName, f.followStatureM, f.consentFollow,
        { v -> upd { it.copy(followName = v) } }, { v -> upd { it.copy(followStatureM = v) } }, { v -> upd { it.copy(consentFollow = v) } })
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
    OutlinedTextField(f.confirmedBy, { v -> upd { it.copy(confirmedBy = v) } }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Consent confirmed by") })
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Wi-Fi only", Modifier.weight(1f))
        Switch(f.wifiOnly, { v -> upd { it.copy(wifiOnly = v) } })
    }
    problems.forEach { Text("${it.field}: ${it.message}", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
    FormRules.consentWarning(f)?.let { Text(it, color = MaterialTheme.colorScheme.tertiary, style = MaterialTheme.typography.bodySmall) }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(enabled = FormRules.canSend(f, clips.size, clips.sumOf { it.size }), onClick = { vm.send(b.batchId) }) { Text("Send to pipeline") }
        OutlinedButton(onClick = { vm.discardDraft(b.batchId); vm.selectedBatch.value = null }) { Text("Discard") }
    }
}

@Composable
private fun DancerFields(
    role: String, name: String, stature: Double?, consent: Consent,
    onName: (String) -> Unit, onStature: (Double?) -> Unit, onConsent: (Consent) -> Unit,
) {
    var st by remember(role) { mutableStateOf(stature?.toString() ?: "") }
    Text(role, style = MaterialTheme.typography.titleSmall)
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedTextField(name, onName, Modifier.weight(2f), singleLine = true, label = { Text("Name") })
        OutlinedTextField(st, { v -> st = v; onStature(v.replace(',', '.').toDoubleOrNull()) }, Modifier.weight(1f), singleLine = true,
            label = { Text("Height m") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(consent.cloudProcessing, { onConsent(consent.copy(cloudProcessing = it)) }); Text("cloud processing")
        Checkbox(consent.publication, { onConsent(consent.copy(publication = it)) }); Text("publication")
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
