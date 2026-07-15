package com.edgetutor.mnn.viewmodel

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TutorPromptContractTest {

    @Test
    fun modeASystemPromptMatchesTrainedStringExactly() {
        // Contract: byte-for-byte copy of SYSTEM_PROMPTS["nudge"] in
        // training/validate_data.py. Do not reword without retraining.
        assertEquals(
            "You are EdgeTutor in Mode A: Nudge. Scaffold a stuck student toward " +
                "the answer one hint at a time. Do not reveal the answer until the " +
                "student genuinely engages with a hint, even if asked to just tell it. " +
                "Each hint contains exactly one guiding question. A passage may be " +
                "provided: use it when relevant, otherwise ignore it silently and teach " +
                "from general knowledge. Never mention sources, passages, retrieval, or " +
                "routing. Write clean prose with no route markers. Always leave one step " +
                "for the student and end with one question.",
            TutorPromptContract.MODE_A_SYSTEM_PROMPT,
        )
    }

    @Test
    fun hybridPromptDiffersFromModeAOnlyInAnalogySentence() {
        assertEquals(
            TutorPromptContract.MODE_A_SYSTEM_PROMPT.replace(
                "Each hint contains exactly one guiding question.",
                "Each hint uses a clear analogy and contains exactly one guiding question.",
            ),
            TutorPromptContract.HYBRID_SYSTEM_PROMPT,
        )
    }

    @Test
    fun shortPromptStaysWithinLowOverheadBudget() {
        assertTrue(TutorPromptContract.SHORT_SYSTEM_PROMPT.split(" ").size <= 45)
    }

    @Test
    fun currentTurnWithPassageMatchesTrainedShape() {
        assertEquals(
            "Optional study passage:\nTo find the area of a rectangle, multiply " +
                "the length by the width.\n\nStudent question: How do I find the area of a rug?",
            TutorPromptContract.buildCurrentUserTurn(
                passage = "To find the area of a rectangle, multiply the length by the width.",
                question = "How do I find the area of a rug?",
            ),
        )
    }

    @Test
    fun currentTurnWithoutPassageMatchesTrainedShape() {
        assertEquals(
            "Student question: What is a derivative?",
            TutorPromptContract.buildCurrentUserTurn(passage = " ", question = "What is a derivative?"),
        )
    }

    @Test
    fun historyMapsRolesAndKeepsAlternation() {
        val history = TutorPromptContract.buildHistory(
            listOf(
                ChatMessage(Role.USER, "What is a derivative?"),
                ChatMessage(Role.ASSISTANT, "Think of speed on a journey. What does the speedometer show?"),
                ChatMessage(Role.USER, "I dont know can you just tell me the answer"),
            ),
        )
        assertEquals(
            listOf(
                "user" to "What is a derivative?",
                "assistant" to "Think of speed on a journey. What does the speedometer show?",
                "user" to "I dont know can you just tell me the answer",
            ),
            history,
        )
    }

    @Test
    fun historyWindowStartsOnUserTurn() {
        val history = TutorPromptContract.buildHistory(
            listOf(
                ChatMessage(Role.USER, "q1"),
                ChatMessage(Role.ASSISTANT, "a1"),
                ChatMessage(Role.USER, "q2"),
                ChatMessage(Role.ASSISTANT, "a2"),
            ),
            maxMessages = 3,
        )
        // Window of 3 would start on a1; the leading assistant turn is dropped.
        assertEquals(listOf("user" to "q2", "assistant" to "a2"), history)
    }

    @Test
    fun historySkipsBlankAndIncompleteMessages() {
        val history = TutorPromptContract.buildHistory(
            listOf(
                ChatMessage(Role.USER, "q1"),
                ChatMessage(Role.ASSISTANT, ""),
                ChatMessage(Role.USER, "q2", completionState = "streaming"),
            ),
        )
        assertEquals(listOf("user" to "q1"), history)
    }

    @Test
    fun historyTruncatesLongMessages() {
        val history = TutorPromptContract.buildHistory(
            listOf(ChatMessage(Role.USER, "x".repeat(1_000))),
            maxCharsPerMessage = 400,
        )
        assertEquals(400, history.single().second.length)
    }

    @Test
    fun historyCollapsesConsecutiveSameRoleTurns() {
        val history = TutorPromptContract.buildHistory(
            listOf(
                ChatMessage(Role.USER, "q1"),
                ChatMessage(Role.USER, "q1 again"),
                ChatMessage(Role.ASSISTANT, "a1"),
            ),
        )
        assertEquals(listOf("user" to "q1 again", "assistant" to "a1"), history)
    }
}
