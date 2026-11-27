package dev.hm.intake.logic

import dev.hm.intake.model.Consent
import dev.hm.intake.model.TakeForm
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate

class FormRulesTest {
    private val ok = TakeForm(
        take = "class_20261126_1", leadName = "A", leadStatureM = 1.8, followName = "B", followStatureM = 1.6,
        level = "novice", category = "lesson", consentLead = Consent(true), consentFollow = Consent(true), confirmedBy = "john",
    )

    private fun fields(f: TakeForm, n: Int = 2, bytes: Long = 1000) = FormRules.validate(f, n, bytes).map { it.field }

    @Test fun validForm() {
        assertEquals(emptyList<String>(), fields(ok))
        assertTrue(FormRules.canSend(ok, 2, 1000))
    }

    @Test fun takeRegex() {
        for (t in listOf("a", "0", "class_1", "a".repeat(48))) assertTrue(t, FormRules.TAKE_RE.matches(t))
        for (t in listOf("", "_a", "A", "a-b", "a b", "a".repeat(49))) assertFalse(t, FormRules.TAKE_RE.matches(t))
        assertEquals(listOf("take"), fields(ok.copy(take = "Bad")))
    }

    @Test fun defaultTake() {
        val d = LocalDate.of(2026, 11, 26)
        assertEquals("class_20261126_1", FormRules.defaultTake(d, emptyList()))
        assertEquals("class_20261126_3", FormRules.defaultTake(d, listOf("class_20261126_1", "class_20261126_2")))
        assertTrue(FormRules.TAKE_RE.matches(FormRules.defaultTake(d, emptyList())))
    }

    @Test fun stature() {
        assertEquals(emptyList<String>(), fields(ok.copy(leadStatureM = 1.2, followStatureM = 2.2)))
        assertEquals(listOf("dancers.lead.stature_m"), fields(ok.copy(leadStatureM = 1.19)))
        assertEquals(listOf("dancers.follow.stature_m"), fields(ok.copy(followStatureM = 2.21)))
        assertEquals(listOf("dancers.lead.stature_m"), fields(ok.copy(leadStatureM = null)))
    }

    @Test fun enumsAndNames() {
        assertEquals(listOf("dance.level"), fields(ok.copy(level = "beginner")))
        assertEquals(listOf("dance.category"), fields(ok.copy(category = "social")))
        assertEquals(listOf("dancers.lead.name"), fields(ok.copy(leadName = "  ")))
        assertEquals(listOf("dance.date"), fields(ok.copy(date = "26/11/2026")))
        assertEquals(emptyList<String>(), fields(ok.copy(date = "2026-11-26")))
        assertEquals(listOf("consent.confirmed_by"), fields(ok.copy(confirmedBy = "")))
    }

    @Test fun clipLimits() {
        assertEquals(listOf("files"), fields(ok, n = 0))
        assertEquals(emptyList<String>(), fields(ok, n = 24))
        assertEquals(listOf("files"), fields(ok, n = 25))
        assertEquals(emptyList<String>(), fields(ok, bytes = FormRules.MAX_TOTAL_BYTES))
        assertEquals(listOf("files"), fields(ok, bytes = FormRules.MAX_TOTAL_BYTES + 1))
    }

    @Test fun consentGate() {
        val none = ok.copy(consentLead = Consent(false), consentFollow = Consent(false))
        assertTrue(FormRules.sendBlockedByConsent(none))
        assertFalse(FormRules.canSend(none, 2, 1000))
        assertEquals(emptyList<String>(), fields(none))   // the server would accept it
        assertNotNull(FormRules.consentWarning(none))
        val one = ok.copy(consentFollow = Consent(false))
        assertTrue(FormRules.canSend(one, 2, 1000))
        assertNotNull(FormRules.consentWarning(one))
        assertNull(FormRules.consentWarning(ok))
    }
}
