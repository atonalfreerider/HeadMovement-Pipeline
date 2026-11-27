package dev.hm.intake.net

import dev.hm.intake.model.Settings
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** What the route chips show. */
sealed class RouteState {
    object Unknown : RouteState()
    data class Up(val route: Route) : RouteState()
    data class Down(val reason: String) : RouteState()

    val chip: String get() = when (this) { Unknown -> "…"; is Up -> route.label; is Down -> "offline" }
}

/** Process-wide route selection shared by the UI and the upload worker (same process). */
object Routes {
    val selector = RouteSelector()

    private val _intake = MutableStateFlow<RouteState>(RouteState.Unknown)
    private val _monitor = MutableStateFlow<RouteState>(RouteState.Unknown)
    val intake: StateFlow<RouteState> = _intake.asStateFlow()
    val monitor: StateFlow<RouteState> = _monitor.asStateFlow()

    /** Blocking (probes up to 2 s per candidate): call off the main thread. */
    fun select(s: Settings, kind: RouteSelector.Kind = RouteSelector.Kind.INTAKE): RouteSelector.Selection {
        val sel = selector.select(s, kind)
        val st = sel.route?.let { RouteState.Up(it) } ?: RouteState.Down(sel.summary)
        if (kind == RouteSelector.Kind.INTAKE) _intake.value = st else _monitor.value = st
        return sel
    }

    fun invalidate(kind: RouteSelector.Kind? = null) = selector.invalidate(kind)

    /** Re-select after a failure on [current]; returns the new route or null when nothing answers. */
    fun reselect(s: Settings, kind: RouteSelector.Kind = RouteSelector.Kind.INTAKE): Route? {
        invalidate(kind)
        return select(s, kind).route
    }
}
