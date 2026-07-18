package com.edgetutor.mnn.viewmodel

import org.junit.Assert.assertEquals
import org.junit.Test

class TutorPromptContractTest {

    @Test
    fun teacherSystemPromptDefinesTheSingleTutorBehavior() {
        assertEquals(
            "general_tutor_v1",
            TutorPromptContract.PROMPT_CONTRACT_ID,
        )
        assertEquals(
            "You are EdgeTutor, a patient and helpful tutor. Help the student understand the " +
                "topic with clear, accurate, concise explanations. Break difficult ideas into small " +
                "steps, use a simple example when helpful, and adapt to the student's question. " +
                "Encourage understanding rather than just giving a bare answer. Stay focused on the " +
                "current topic.",
            TutorPromptContract.TEACHER_SYSTEM_PROMPT,
        )
    }

    @Test
    fun currentTurnIsTheRawStudentMessage() {
        assertEquals(
            "How do I find the area of a rug?",
            TutorPromptContract.buildCurrentUserTurn("How do I find the area of a rug?"),
        )
    }

    @Test
    fun currentTurnDoesNotAddAWrapper() {
        assertEquals(
            "What is a derivative?",
            TutorPromptContract.buildCurrentUserTurn("What is a derivative?"),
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
