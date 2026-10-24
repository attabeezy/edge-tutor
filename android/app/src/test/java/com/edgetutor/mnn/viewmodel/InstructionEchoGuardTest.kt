package com.edgetutor.mnn.viewmodel

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class InstructionEchoGuardTest {

    @Test
    fun detectsTheObservedDeviceEcho() {
        // Verbatim turn-3 output from the 2026-07-13 SM-A047F session.
        assertNotNull(
            InstructionEchoGuard.detect(
                "Determine whether the passage directly supports answering that " +
                    "question. Write your final answer below your solution.",
            ),
        )
    }

    @Test
    fun detectsOldRoutingPromptFragments() {
        assertNotNull(InstructionEchoGuard.detect("[TEXTBOOK] A derivative is a slope."))
        assertNotNull(InstructionEchoGuard.detect("Decide whether the textbook passage supports it."))
        assertNotNull(InstructionEchoGuard.detect("I will answer from general knowledge."))
    }

    @Test
    fun detectsCleanContractPromptFragments() {
        assertNotNull(InstructionEchoGuard.detect("Optional study passage: gravity pulls objects down."))
        assertNotNull(InstructionEchoGuard.detect("Student question: what is calculus?"))
        assertNotNull(InstructionEchoGuard.detect("Scaffold a stuck student toward the answer."))
        assertNotNull(InstructionEchoGuard.detect("Use it when relevant, otherwise ignore it silently."))
    }

    @Test
    fun detectsPassageMetaCommentary() {
        assertNotNull(InstructionEchoGuard.detect("According to the passage, derivatives measure change."))
        assertNotNull(InstructionEchoGuard.detect("The provided text says slopes matter."))
    }

    @Test
    fun allowsRealTutorAnswers() {
        assertNull(
            InstructionEchoGuard.detect(
                "Think of a derivative like a speedometer: it tells you how fast " +
                    "position changes at one instant. What does a car's speedometer " +
                    "read when the car is parked?",
            ),
        )
        assertNull(
            InstructionEchoGuard.detect(
                "Imagine slicing a curve into tiny straight pieces. How would you " +
                    "decide whether to multiply or divide here?",
            ),
        )
        assertNull(InstructionEchoGuard.detect(""))
    }

    @Test
    fun recoveryTextIsContractShaped() {
        val recovery = InstructionEchoGuard.recoveryText()
        assertEquals(1, recovery.count { it == '?' })
        assertTrue(recovery.trimEnd().endsWith("?"))
        assertNull(InstructionEchoGuard.detect(recovery))
    }

    @Test
    fun cleansTrailingRouteNarration() {
        assertEquals(
            "Tokyo is the capital of Japan.",
            InstructionEchoGuard.cleanAnswer("Tokyo is the capital of Japan. The answer is general."),
        )
        assertEquals("Unchanged text.", InstructionEchoGuard.cleanAnswer("Unchanged text."))
    }
}
