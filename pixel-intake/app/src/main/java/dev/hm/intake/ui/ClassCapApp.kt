package dev.hm.intake.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.TextButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController

enum class Tab(val route: String, val label: String, val glyph: String) {
    INBOX("inbox", "Inbox", "⇩"),
    TAKES("takes", "Takes", "☰"),
    SEND("send", "Send", "➤"),
    UPLOADS("uploads", "Uploads", "⇅"),
    CLASSES("classes", "Classes", "▣"),
    MONITOR("monitor", "Monitor", "◎"),
    SETTINGS("settings", "Settings", "✱"),
}

@Composable
fun ClassCapApp(vm: AppViewModel) {
    ClassCapTheme {
        val nav = rememberNavController()
        val snack = remember { SnackbarHostState() }
        val msg by vm.message.collectAsStateWithLifecycle()
        val busy by vm.busy.collectAsStateWithLifecycle()
        val online by vm.online.collectAsStateWithLifecycle()
        val pending by vm.pendingPair.collectAsStateWithLifecycle()
        pending?.let { p ->
            AlertDialog(
                onDismissRequest = { vm.confirmPair(false) },
                title = { Text("Pair with ${p.host}?") },
                text = {
                    Text(
                        "Videos, dancer names and consent will be uploaded to ${p.host} as \"${p.device}\"." +
                            (p.replaces?.let { "\nThis replaces the current pairing with $it." } ?: "") +
                            "\nOnly confirm if you just ran the pair command on your PC."
                    )
                },
                confirmButton = { TextButton(onClick = { vm.confirmPair(true) }) { Text("Pair") } },
                dismissButton = { TextButton(onClick = { vm.confirmPair(false) }) { Text("Cancel") } },
            )
        }
        LaunchedEffect(msg) {
            msg?.let { snack.showSnackbar(it); vm.message.value = null }
        }
        val entry by nav.currentBackStackEntryAsState()
        val current = entry?.destination?.route
        fun go(route: String) = nav.navigate(route) {
            popUpTo(nav.graph.findStartDestination().id) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
        Scaffold(
            snackbarHost = { SnackbarHost(snack) },
            bottomBar = {
                NavigationBar {
                    Tab.entries.forEach { t ->
                        NavigationBarItem(
                            selected = current == t.route, onClick = { go(t.route) },
                            icon = { Text(t.glyph) }, label = { Text(t.label, maxLines = 1, style = MaterialTheme.typography.labelSmall) },
                        )
                    }
                }
            },
        ) { pad ->
            Surface(Modifier.fillMaxSize().padding(pad)) {
                Column {
                    if (online == false) {
                        Surface(color = MaterialTheme.colorScheme.errorContainer, modifier = Modifier.fillMaxWidth()) {
                            Text("PC offline - uploads queued", Modifier.padding(8.dp), color = MaterialTheme.colorScheme.onErrorContainer)
                        }
                    }
                    busy?.let {
                        Text(it, Modifier.padding(horizontal = 12.dp, vertical = 4.dp), style = MaterialTheme.typography.bodySmall)
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                    }
                    NavHost(nav, startDestination = Tab.INBOX.route) {
                        composable(Tab.INBOX.route) { InboxScreen(vm) { go(Tab.SEND.route) } }
                        composable(Tab.TAKES.route) { TakesScreen(vm) { go(Tab.SEND.route) } }
                        composable(Tab.SEND.route) { SendScreen(vm) }
                        composable(Tab.UPLOADS.route) { UploadsScreen(vm) }
                        composable(Tab.CLASSES.route) { ClassesScreen(vm) }
                        composable(Tab.MONITOR.route) { MonitorScreen(vm) }
                        composable(Tab.SETTINGS.route) { SettingsScreen(vm) }
                    }
                }
            }
        }
    }
}
