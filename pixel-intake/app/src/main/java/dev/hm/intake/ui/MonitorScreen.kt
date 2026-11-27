package dev.hm.intake.ui

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.webkit.WebView
import android.webkit.WebViewClient
import android.view.ViewGroup
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.collectAsStateWithLifecycle

@SuppressLint("SetJavaScriptEnabled")
@Composable
fun MonitorScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val state by vm.state.collectAsStateWithLifecycle()
    var url by remember { mutableStateOf(state.settings.monitorUrl) }
    var loaded by remember { mutableStateOf(state.settings.monitorUrl) }
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(url, { url = it }, Modifier.weight(1f), singleLine = true, label = { Text("Monitor URL") })
            TextButton(onClick = { loaded = url; vm.store.settings { it.copy(monitorUrl = url) } }) { Text("Go") }
            TextButton(onClick = {
                try { ctx.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(loaded))) } catch (_: Exception) { vm.say("no browser") }
            }) { Text("Chrome") }
        }
        AndroidView(
            factory = { c ->
                WebView(c).apply {
                    // MATCH_PARENT, not AndroidView's default wrap_content: with wrap_content the page's
                    // `html, body { height: 100% }` resolved to 0 px and the monitor rendered blank (Pixel 10, 2026-11-26)
                    layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                    settings.javaScriptEnabled = true
                    settings.domStorageEnabled = true
                    webViewClient = WebViewClient()
                    loadUrl(loaded)
                }
            },
            update = { w -> if (w.url != loaded && w.originalUrl != loaded) w.loadUrl(loaded) },
            modifier = Modifier.fillMaxWidth().weight(1f),
        )
    }
}
