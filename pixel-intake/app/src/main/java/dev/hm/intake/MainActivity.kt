package dev.hm.intake

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import dev.hm.intake.model.ReceivedVia
import dev.hm.intake.ui.AppViewModel
import dev.hm.intake.ui.ClassCapApp
import dev.hm.intake.work.Notifications

class MainActivity : ComponentActivity() {
    private val vm: AppViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        Notifications.ensureChannels(this)
        if (savedInstanceState == null) handle(intent)
        setContent { ClassCapApp(vm) }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    override fun onResume() {
        super.onResume()
        vm.rescan()
        vm.scanner.register { vm.rescan() }
        vm.healthPing()
    }

    override fun onPause() {
        vm.scanner.unregister()
        super.onPause()
    }

    private fun handle(intent: Intent?) {
        intent ?: return
        when (intent.action) {
            Intent.ACTION_SEND, Intent.ACTION_SEND_MULTIPLE -> {
                val uris = dev.hm.intake.media.ShareIntake(this, vm.store).urisFrom(intent)
                vm.importUris(uris, ReceivedVia.SHARE)
            }
            Intent.ACTION_VIEW -> intent.data?.takeIf { it.scheme == "hmintake" && it.host == "pair" }?.let {
                vm.requestPair(it.toString())
            }
        }
    }
}
