package dev.hm.intake.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.cloud.CloudLimits

/** Settings -> Cloud: the three keys (owner types them; shown as last 4 only), vaulted PC credentials, Colab-first, Check, limits. */
@Composable
fun CloudSettingsSection(cloud: CloudViewModel) {
    val keys by cloud.keys.collectAsStateWithLifecycle()
    val vaulted by cloud.vaultedCreds.collectAsStateWithLifecycle()
    val colabFirst by cloud.colabFirstEnabled.collectAsStateWithLifecycle()
    val check by cloud.check.collectAsStateWithLifecycle()
    val checking by cloud.checking.collectAsStateWithLifecycle()
    val settings by cloud.settings.collectAsStateWithLifecycle()
    var rp by remember { mutableStateOf("") }
    var ak by remember { mutableStateOf("") }
    var sk by remember { mutableStateOf("") }
    var forget by remember { mutableStateOf(false) }
    var forgetVault by remember { mutableStateOf(false) }

    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("Cloud (Colab-first & Runpod)", style = MaterialTheme.typography.titleSmall)
        Text("Keys are stored encrypted with an Android Keystore key, shown only as their last 4 characters or fingerprints, and sent only to api.runpod.io and s3api-eu-ro-1.runpod.io.",
            style = MaterialTheme.typography.bodySmall)
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Credentials (PC bundle vault)", style = MaterialTheme.typography.labelLarge)
                if (vaulted.isEmpty()) {
                    Text("None provisioned yet. On the PC, run `python -m dancecap.credentials provision-phone` while connected via USB.",
                        style = MaterialTheme.typography.bodySmall)
                } else {
                    vaulted.forEach { c ->
                        Text("${c.name} (${c.kind}) · ${c.fingerprint} · ${c.status}" + (c.note?.let { " · $it" } ?: ""),
                            style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
                    }
                }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.weight(1f)) {
                        Text("Colab-first (CPU orchestrator)", style = MaterialTheme.typography.bodyMedium)
                        Text("Uses a cheap CPU orchestrator pod to run Colab G4/A100/L4 first, falling back to Runpod GPU.",
                            style = MaterialTheme.typography.bodySmall)
                    }
                    Switch(colabFirst, { cloud.setColabFirst(it) })
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { cloud.importProvisionedCredentials(explicit = true) }) { Text("Import now") }
                    if (vaulted.isNotEmpty()) TextButton(onClick = { forgetVault = true }) { Text("Forget vault") }
                }
            }
        }
        KeyField(rp, { rp = it }, "Runpod API key (now ${keys.runpod})")
        KeyField(ak, { ak = it }, "S3 access key, user_… (now ${keys.s3Access})")
        KeyField(sk, { sk = it }, "S3 secret, rps_… (now ${keys.s3Secret})")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(enabled = rp.isNotBlank() || ak.isNotBlank() || sk.isNotBlank(), onClick = {
                cloud.saveKeys(rp, ak, sk); rp = ""; ak = ""; sk = ""
            }) { Text("Save keys") }
            OutlinedButton(enabled = keys.complete && !checking, onClick = { cloud.runCheck() }) { Text(if (checking) "Checking…" else "Check") }
            TextButton(onClick = { forget = true }) { Text("Forget keys") }
        }
        Text(if (keys.checked) "Checked: Run in cloud is enabled." else "Not checked: Run in cloud stays off until all four checks are green.",
            style = MaterialTheme.typography.bodySmall,
            color = if (keys.checked) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error)
        check?.forEach { l ->
            Text((if (l.ok) "ok  " else "FAIL  ") + l.label + ": " + l.detail, style = MaterialTheme.typography.bodySmall,
                color = if (l.ok) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error)
        }
        LimitsEditor(settings.limits) { cloud.setLimits(it) }
        if (cloud.debuggable) DebugBases(settings.s3BaseOverride, settings.runpodBaseOverride) { a, b -> cloud.setDebugBases(a, b) }
    }
    if (forget) AlertDialog(
        onDismissRequest = { forget = false },
        title = { Text("Forget the cloud keys?") },
        text = { Text("They are wiped from this phone. If a key may have leaked, also revoke it in the Runpod console.") },
        confirmButton = { TextButton(onClick = { forget = false; cloud.forgetKeys() }) { Text("Forget") } },
        dismissButton = { TextButton(onClick = { forget = false }) { Text("Cancel") } },
    )
    if (forgetVault) AlertDialog(
        onDismissRequest = { forgetVault = false },
        title = { Text("Forget vaulted credentials?") },
        text = { Text("Wipes all Keystore-encrypted credentials imported from the PC bundle. Re-run `provision-phone` anytime to restore.") },
        confirmButton = { TextButton(onClick = { forgetVault = false; cloud.forgetVaultedCredentials() }) { Text("Forget") } },
        dismissButton = { TextButton(onClick = { forgetVault = false }) { Text("Cancel") } },
    )
}

@Composable
private fun KeyField(v: String, on: (String) -> Unit, label: String) = OutlinedTextField(
    v, on, Modifier.fillMaxWidth(), singleLine = true, label = { Text(label) },
    visualTransformation = PasswordVisualTransformation(),
    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password, autoCorrectEnabled = false),
)

/**
 * Max $ per job (blank = auto from the estimate, at most $15), max hours per job (blank = auto, at most 6), daily cap
 * (default $25). Lowering is immediate; raising a value needs typing the new number twice.
 */
@Composable
private fun LimitsEditor(cur: CloudLimits, onSave: (CloudLimits) -> Unit) {
    var usd by remember(cur) { mutableStateOf(cur.maxUsdPerJob?.toString() ?: "") }
    var hrs by remember(cur) { mutableStateOf(cur.maxHoursPerJob?.toString() ?: "") }
    var day by remember(cur) { mutableStateOf(cur.dailyCapUsd.toString()) }
    var again by remember(cur) { mutableStateOf("") }
    fun num(s: String) = s.replace(',', '.').trim().toDoubleOrNull()
    val nUsd = num(usd)?.coerceIn(0.5, CloudLimits.CEIL_USD_PER_JOB)
    val nHrs = num(hrs)?.coerceIn(0.25, CloudLimits.CEIL_HOURS)
    val nDay = num(day)?.coerceIn(0.5, 1000.0) ?: cur.dailyCapUsd
    // "raised" = more room than now (auto counts as the ceiling for per-job values)
    val raised = buildList {
        if ((nUsd ?: CloudLimits.CEIL_USD_PER_JOB) > (cur.maxUsdPerJob ?: CloudLimits.CEIL_USD_PER_JOB) + 1e-9) add(nUsd ?: CloudLimits.CEIL_USD_PER_JOB)
        if ((nHrs ?: CloudLimits.CEIL_HOURS) > (cur.maxHoursPerJob ?: CloudLimits.CEIL_HOURS) + 1e-9) add(nHrs ?: CloudLimits.CEIL_HOURS)
        if (nDay > cur.dailyCapUsd + 1e-9) add(nDay)
    }
    val againOk = raised.isEmpty() || (raised.size == 1 && num(again) == raised[0])
    Text("Limits", style = MaterialTheme.typography.labelLarge)
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedTextField(usd, { usd = it }, Modifier.weight(1f), singleLine = true, label = { Text("max $/job") }, placeholder = { Text("auto ≤15") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
        OutlinedTextField(hrs, { hrs = it }, Modifier.weight(1f), singleLine = true, label = { Text("max h/job") }, placeholder = { Text("auto ≤6") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
        OutlinedTextField(day, { day = it }, Modifier.weight(1f), singleLine = true, label = { Text("$/day") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
    }
    if (raised.isNotEmpty()) {
        OutlinedTextField(again, { again = it }, Modifier.fillMaxWidth(), singleLine = true,
            label = { Text(if (raised.size == 1) "Raising to ${raised[0]}: type it again" else "Raise one limit at a time") },
            isError = !againOk, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
    }
    OutlinedButton(enabled = againOk, onClick = { onSave(CloudLimits(nUsd, nHrs, nDay)); again = "" }) { Text("Save limits") }
}

@Composable
private fun DebugBases(s3: String, rp: String, onSave: (String, String) -> Unit) {
    var a by remember(s3) { mutableStateOf(s3) }
    var b by remember(rp) { mutableStateOf(rp) }
    Text("Debug build: fake endpoints (blank = the real ones)", style = MaterialTheme.typography.labelLarge)
    OutlinedTextField(a, { a = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("S3 base, e.g. http://127.0.0.1:9000") })
    OutlinedTextField(b, { b = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Runpod base, e.g. http://127.0.0.1:9001/v2") })
    OutlinedButton(onClick = { onSave(a, b) }) { Text("Save endpoints") }
}
