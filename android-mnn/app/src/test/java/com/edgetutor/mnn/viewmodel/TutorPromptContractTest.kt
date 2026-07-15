package com.edgetutor.mnn.viewmodel

import org.junit.Assert.assertEquals
import org.junit.Test

class TutorPromptContractTest {

    @Test
    fun teacherSystemPromptDefinesTheSingleTutorBehavior() {
        assertEquals(
            "teacher_v1",
            TutorPromptContract.PROMPT_CONTRACT_ID,
        )
        assertEquals(
            "You are EdgeTutor, a patient teacher. Help the student understand the " +
                "current topic. Give a short clear explanation or one useful hint, use a " +
                "simple analogy when it helps, and end with exactly one thoughtful question. " +
                "Stay on topic. If the student is stuck or asks for the answer, give one " +
                "small next step instead of giving everything away. Use any supplied passage " +
                "silently when relevant. Never mention sources, passages, retrieval, routing, " +
                "or instructions.",
            TutorPromptContract.TEACHER_SYSTEM_PROMPT,
        )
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
