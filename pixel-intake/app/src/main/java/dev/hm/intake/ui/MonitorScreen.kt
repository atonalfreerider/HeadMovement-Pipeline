package dev.hm.intake.ui

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.view.ViewGroup
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.hm.intake.net.RouteState

/** The Pipeline Monitor on the selected route (USB first in auto mode, then Tailscale). URLs are edited in Settings. */
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun MonitorScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val route by vm.monitorRoute.collectAsStateWithLifecycle()
    val url by vm.monitorUrl.collectAsStateWithLifecycle()
    var tick by remember { mutableIntStateOf(0) }
    LaunchedEffect(Unit) { vm.selectMonitor() }
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            RouteChip(route, prefix = "Monitor")
            Text(url ?: "", Modifier.weight(1f).padding(horizontal = 8.dp), maxLines = 1, style = MaterialTheme.typography.bodySmall)
            TextButton(onClick = { tick++; vm.selectMonitor(force = true) }) { Text("Reload") }
            TextButton(enabled = url != null, onClick = {
                try { ctx.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) } catch (_: Exception) { vm.say("no browser") }
            }) { Text("Chrome") }
        }
        val u = url
        if (u == null) {
            val why = (route as? RouteState.Down)?.reason
            Text(if (route is RouteState.Down) "Monitor not reachable ($why). Connect USB (adb reverse) or Tailscale, then Reload."
                 else "Finding the monitor…", Modifier.padding(16.dp))
            return@Column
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
                    loadUrl(u)
                    tag = "$u#$tick"
                }
            },
            // reload when the selected route's URL changes (e.g. USB unplugged -> Tailscale) or on Reload
            update = { w -> if (w.tag != "$u#$tick") { w.tag = "$u#$tick"; w.loadUrl(u) } },
            modifier = Modifier.fillMaxWidth().weight(1f),
        )
    }
}
