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
    private val cloud: dev.hm.intake.ui.CloudViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        Notifications.ensureChannels(this)
        if (savedInstanceState == null) handle(intent)
        dev.hm.intake.cloud.CloudHub.init(this)
        setContent { ClassCapApp(vm, cloud) }
        dev.hm.intake.work.CloudWork.schedulePeriodic(this)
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
        // import any credentials bundle pushed over adb into Keystore vault and wipe the plaintext file
        cloud.importProvisionedCredentials()
        // every job stays visible: resume the 30 s loop if any job needs the phone; sweep orphans on app start
        if (dev.hm.intake.cloud.CloudHub.repo.value.values.any { it.active }) dev.hm.intake.work.CloudWork.startMonitor(this)
        if (dev.hm.intake.cloud.CloudHub.effectiveKeys().complete) cloud.refreshJobs(sweep = true)
        // the headset server is on while a paired headset exists
        if (dev.hm.intake.headset.HeadsetHub.registry.active.isNotEmpty() && !dev.hm.intake.headset.HeadsetHub.state.value.running)
            dev.hm.intake.headset.HeadsetHub.startService(this)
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
