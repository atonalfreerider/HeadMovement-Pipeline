package dev.hm.intake.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import dev.hm.intake.cloud.CloudJob
import dev.hm.intake.cloud.JobStatus
import kotlinx.coroutines.delay

private fun fmtSecs(s: Long): String = when {
    s < 0 -> "-"
    s < 3600 -> "%d:%02d".format(s / 60, s % 60)
    else -> "%d:%02d:%02d".format(s / 3600, (s / 60) % 60, s % 60)
}

/** Every cloud job (live and past) plus every pod on the account: nothing can hide. */
@Composable
fun JobsScreen(cloud: CloudViewModel) {
    val jobs by cloud.jobs.collectAsStateWithLifecycle()
    val pods by cloud.pods.collectAsStateWithLifecycle()
    val podsErr by cloud.podsError.collectAsStateWithLifecycle()
    val refreshing by cloud.refreshing.collectAsStateWithLifecycle()
    var open by remember { mutableStateOf<String?>(null) }
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    LaunchedEffect(lifecycle) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            var n = 0
            while (true) {
                if (n % 30 == 0) cloud.refreshJobs(sweep = n == 0)
                now = System.currentTimeMillis(); n++
                delay(1000)
            }
        }
    }
    val sorted = jobs.values.sortedWith(compareBy<CloudJob>({ !it.active }, { -it.createdMs }))
    open?.let { id -> jobs[id]?.let { JobDetail(it, now, cloud) { open = null }; return } }
    LazyColumn(Modifier.fillMaxSize()) {
        item {
            Row(Modifier.fillMaxWidth().padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Cloud jobs", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                OutlinedButton(enabled = !refreshing, onClick = { cloud.refreshJobs(true) }) { Text(if (refreshing) "Checking…" else "Refresh") }
            }
        }
        if (sorted.isEmpty()) item { Text("No cloud job yet. Make a batch in Send and tap Run in cloud.", Modifier.padding(16.dp)) }
        items(sorted, key = { it.jobId }) { j -> JobCard(j, now) { open = j.jobId } }
        item { HorizontalDivider(Modifier.padding(vertical = 8.dp)) }
        item {
            Text("Pods on your account", Modifier.padding(horizontal = 12.dp), style = MaterialTheme.typography.titleSmall)
            Text("hmjob-* pods are ClassCap's; the app deletes them when their job is over. Other pods are shown, never touched.",
                Modifier.padding(horizontal = 12.dp), style = MaterialTheme.typography.bodySmall)
            podsErr?.let { Text(it, Modifier.padding(12.dp), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
        }
        val ps = pods
        if (ps == null) item { Text("not listed yet (Refresh)", Modifier.padding(12.dp), style = MaterialTheme.typography.bodySmall) }
        else if (ps.isEmpty()) item { Text("No pods: nothing is running or billing.", Modifier.padding(12.dp)) }
        else items(ps, key = { "pod-" + it.id }) { p ->
            Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 3.dp)) {
                Text(p.name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium,
                    color = if (p.isJobPod) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.tertiary)
                Text("${p.status}  ${p.gpuCount}x ${p.gpuId?.removePrefix("NVIDIA ")?.removePrefix("GeForce ") ?: "cpu"}  $%.2f/h".format(p.costPerHr),
                    style = MaterialTheme.typography.bodySmall)
            }
        }
        item { Text(" ", Modifier.padding(16.dp)) }
    }
}

@Composable
private fun JobCard(j: CloudJob, now: Long, onOpen: () -> Unit) {
    val st = j.status
    Card(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp).clickable(onClick = onOpen)) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(j.title, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                StateChip(j.state)
            }
            Text("${j.jobId} · mono · ${j.input.name}", style = MaterialTheme.typography.bodySmall)
            JobProgress(j)
            Text(summary(j, now), style = MaterialTheme.typography.bodySmall)
            j.message?.let { Text(it, style = MaterialTheme.typography.bodySmall,
                color = if (j.state == "failed") MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant) }
            if (j.state == "done") Text("Class: " + when {
                j.shelf == "done" -> "on this phone (Classes)"
                j.shelf == "downloading" -> "downloading to the phone…"
                j.shelf.startsWith("failed") -> j.shelf
                else -> "waiting to download"
            }, style = MaterialTheme.typography.bodySmall)
            if (st == null && j.podId != null && !j.final) Text("waiting for the pod's first status (image pull can take a few minutes)", style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun StateChip(state: String) {
    val c = when (state) {
        "done" -> MaterialTheme.colorScheme.primary
        "failed" -> MaterialTheme.colorScheme.error
        "cancelled" -> MaterialTheme.colorScheme.outline
        else -> MaterialTheme.colorScheme.tertiary
    }
    Text(state, color = c, style = MaterialTheme.typography.labelLarge)
}

@Composable
private fun JobProgress(j: CloudJob) {
    val st = j.status
    when {
        j.state == "uploading" && j.input.bytes > 0 -> LinearProgressIndicator(progress = { j.uploadedBytes.toFloat() / j.input.bytes }, modifier = Modifier.fillMaxWidth())
        !j.final && st?.progress != null -> LinearProgressIndicator(progress = { st.progress.toFloat() }, modifier = Modifier.fillMaxWidth())
        !j.final -> LinearProgressIndicator(Modifier.fillMaxWidth())
    }
}

private fun summary(j: CloudJob, now: Long): String = buildString {
    val st = j.status
    if (j.state == "uploading") append("upload ${fmtBytes(j.uploadedBytes)} / ${fmtBytes(j.input.bytes)} · ")
    st?.step?.takeIf { !j.final }?.let { append("step $it · ") }
    st?.etaS?.takeIf { !j.final }?.let { append("ETA ${fmtSecs(it)} · ") }
    if (j.gpuCount > 0) append("${j.gpuCount}x ${j.gpuLabel ?: j.gpuId} · ")
    append("$%.2f".format(j.costActual ?: j.costSoFar)).append(if (j.costActual != null) " billed" else " so far").append(" / max $%.2f".format(j.maxUsd))
    j.hardCeil?.takeIf { !j.final }?.let { append(" · hard stop in ${fmtSecs(it - now / 1000)}") }
}

@Composable
private fun JobDetail(j: CloudJob, now: Long, cloud: CloudViewModel, onBack: () -> Unit) {
    var confirmCancel by remember { mutableStateOf(false) }
    val st = j.status
    LazyColumn(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onBack) { Text("< Jobs") }
                Text(j.title, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                StateChip(j.state)
            }
            Text("${j.jobId} · route mono (one view) · ${j.input.name} (${fmtBytes(j.input.bytes)})", style = MaterialTheme.typography.bodySmall)
            j.retryOf?.let { Text("retry of $it", style = MaterialTheme.typography.bodySmall) }
            JobProgress(j)
            Text(summary(j, now), style = MaterialTheme.typography.bodyMedium)
            Text("Pod: ${j.podId ?: "not created"}${if (j.podDeleted) " (deleted)" else ""} · $%.3f/h".format(j.priceHr), style = MaterialTheme.typography.bodySmall)
            Text("Estimate: %.0f min, $%.2f · max %d min".format(j.estMinutes, j.estUsd, j.maxMinutes), style = MaterialTheme.typography.bodySmall)
            j.message?.let { Text(it, color = if (j.state == "failed") MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface) }
            j.result?.let { r ->
                Text("Result: ${r.classId} v${r.version} (${r.tier}, ${fmtBytes(r.bytes)})", style = MaterialTheme.typography.bodyMedium)
                r.warnings.forEach { Text("! $it", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(vertical = 6.dp)) {
                if (!j.final) Button(onClick = { confirmCancel = true }) { Text("Cancel") }
                if (j.state == "uploading") OutlinedButton(onClick = { cloud.pauseUpload(j.jobId) }) { Text("Pause upload") }
                if (j.state == "uploading" || (j.state == "submitting" && j.podId == null)) OutlinedButton(onClick = { cloud.resumeUpload(j.jobId) }) { Text("Resume") }
                if (j.final && j.state != "done") OutlinedButton(onClick = { cloud.retry(j.jobId); onBack() }) { Text("Retry") }
                if (!j.active) TextButton(onClick = { cloud.forgetJob(j.jobId); onBack() }) { Text("Forget") }
            }
            HorizontalDivider()
            Text("Steps", style = MaterialTheme.typography.titleSmall)
        }
        val byName = st?.steps?.associateBy { it.name }.orEmpty()
        items(JobStatus.STEP_NAMES) { n ->
            val s = byName[n]
            Row(Modifier.fillMaxWidth()) {
                Text(n, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
                Text(s?.state ?: "-", Modifier.weight(1f), style = MaterialTheme.typography.bodySmall,
                    color = if (s?.state == "failed") MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
                Text(s?.progress?.let { "%d%%".format((it * 100).toInt()) } ?: "", Modifier.weight(0.5f), style = MaterialTheme.typography.bodySmall)
                Text(s?.etaS?.let { fmtSecs(it) } ?: s?.let { x -> if (x.started != null && x.ended != null && x.ended > 0) fmtSecs(x.ended - x.started) else "" } ?: "",
                    Modifier.weight(0.7f), style = MaterialTheme.typography.bodySmall)
            }
        }
        item {
            HorizontalDivider(Modifier.padding(vertical = 6.dp))
            Text("Log (last lines)", style = MaterialTheme.typography.titleSmall)
            val tail = st?.logTail.orEmpty()
            if (tail.isEmpty()) Text("no log yet", style = MaterialTheme.typography.bodySmall)
            tail.forEach { Text(it, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall) }
            Text(" ", Modifier.padding(12.dp))
        }
    }
    if (confirmCancel) AlertDialog(
        onDismissRequest = { confirmCancel = false },
        title = { Text("Cancel this job?") },
        text = { Text("The app writes a stop request and deletes the pod at once. Spend so far is not refunded; Retry later reuses the uploaded video.") },
        confirmButton = { TextButton(onClick = { confirmCancel = false; cloud.cancel(j.jobId) }) { Text("Cancel job") } },
        dismissButton = { TextButton(onClick = { confirmCancel = false }) { Text("Keep running") } },
    )
}
