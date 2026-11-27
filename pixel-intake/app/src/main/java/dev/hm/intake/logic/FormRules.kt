package dev.hm.intake.logic

import dev.hm.intake.model.TakeForm
import java.time.LocalDate
import java.time.format.DateTimeFormatter

/** Mirrors dancecap intake.validate so the phone catches mistakes before upload. */
object FormRules {
    val TAKE_RE = Regex("^[a-z0-9][a-z0-9_]{0,47}$")
    val LEVELS = listOf("professional", "intermediate", "novice")
    val CATEGORIES = listOf("demo", "lesson", "jack_and_jill")
    const val STATURE_MIN = 1.2
    const val STATURE_MAX = 2.2
    const val MAX_CLIPS = 24
    const val MAX_TOTAL_BYTES = 64L * 1024 * 1024 * 1024

    data class Problem(val field: String, val message: String)

    fun defaultTake(date: LocalDate, existing: Collection<String>): String {
        val d = date.format(DateTimeFormatter.BASIC_ISO_DATE)
        var n = 1
        while ("class_${d}_$n" in existing) n++
        return "class_${d}_$n"
    }

    fun validate(form: TakeForm, clipCount: Int, totalBytes: Long): List<Problem> = buildList {
        if (!TAKE_RE.matches(form.take)) add(Problem("take", "lowercase letters, digits and _, start with a letter or digit, max 48"))
        if (form.leadName.isBlank()) add(Problem("dancers.lead.name", "name required"))
        if (form.followName.isBlank()) add(Problem("dancers.follow.name", "name required"))
        stature(form.leadStatureM)?.let { add(Problem("dancers.lead.stature_m", it)) }
        stature(form.followStatureM)?.let { add(Problem("dancers.follow.stature_m", it)) }
        if (form.level !in LEVELS) add(Problem("dance.level", "one of ${LEVELS.joinToString()}"))
        if (form.category !in CATEGORIES) add(Problem("dance.category", "one of ${CATEGORIES.joinToString()}"))
        form.date?.takeIf { it.isNotBlank() }?.let {
            if (runCatching { LocalDate.parse(it) }.isFailure) add(Problem("dance.date", "YYYY-MM-DD"))
        }
        if (form.confirmedBy.isBlank()) add(Problem("consent.confirmed_by", "who confirmed consent"))
        if (clipCount < 1) add(Problem("files", "at least 1 clip"))
        if (clipCount > MAX_CLIPS) add(Problem("files", "at most $MAX_CLIPS clips"))
        if (totalBytes > MAX_TOTAL_BYTES) add(Problem("files", "total over 64 GiB"))
    }

    private fun stature(v: Double?): String? = when {
        v == null -> "height in metres required"
        v < STATURE_MIN || v > STATURE_MAX -> "between $STATURE_MIN and $STATURE_MAX m"
        else -> null
    }

    /**
     * Send is blocked while neither dancer has agreed to cloud processing. The server would accept it, but every pod
     * step stays blocked, so the job cannot finish; the UI explains that instead of sending.
     */
    fun sendBlockedByConsent(form: TakeForm): Boolean =
        !form.consentLead.cloudProcessing && !form.consentFollow.cloudProcessing

    fun consentWarning(form: TakeForm): String? = when {
        sendBlockedByConsent(form) ->
            "Neither dancer agreed to cloud processing. The server would accept it, but pod steps stay blocked."
        !form.consentLead.cloudProcessing || !form.consentFollow.cloudProcessing ->
            "Only one dancer agreed to cloud processing; pod steps for the other stay blocked."
        else -> null
    }

    fun canSend(form: TakeForm, clipCount: Int, totalBytes: Long): Boolean =
        validate(form, clipCount, totalBytes).isEmpty() && !sendBlockedByConsent(form)
}
