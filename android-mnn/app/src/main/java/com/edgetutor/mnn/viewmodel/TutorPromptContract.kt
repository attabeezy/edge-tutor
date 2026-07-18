package com.edgetutor.mnn.viewmodel

/**
 * Minimal general-tutor prompt contract used for the no-retrieval baseline.
 */
object TutorPromptContract {

    /** The single teaching contract used by the app. */
    const val TEACHER_SYSTEM_PROMPT =
        "You are EdgeTutor, a patient and helpful tutor. Help the student understand the " +
            "topic with clear, accurate, concise explanations. Break difficult ideas into small " +
            "steps, use a simple example when helpful, and adapt to the student's question. " +
            "Encourage understanding rather than just giving a bare answer. Stay focused on the " +
            "current topic."

    const val PROMPT_CONTRACT_ID = "general_tutor_v1"

    /** Caps replayed history so prefill stays bounded on target hardware. */
    const val MAX_HISTORY_MESSAGES = 6
    const val MAX_HISTORY_CHARS_PER_MESSAGE = 400

    /**
     * The baseline sends the student's raw message without retrieval wrappers.
     */
    fun buildCurrentUserTurn(question: String): String = question

    /**
     * Prior turns as explicit (role, content) pairs: raw student text and the
     * assistant's visible answers, windowed to the most recent messages and
     * trimmed so the window starts on a user turn.
     */
    fun buildHistory(
        prior: List<ChatMessage>,
        maxMessages: Int = MAX_HISTORY_MESSAGES,
        maxCharsPerMessage: Int = MAX_HISTORY_CHARS_PER_MESSAGE,
    ): List<Pair<String, String>> {
        val turns = prior
            .filter { it.text.isNotBlank() && it.completionState == "complete" }
            .map { message ->
                val role = if (message.role == Role.USER) "user" else "assistant"
                role to message.text.take(maxCharsPerMessage)
            }
        val window = turns.takeLast(maxMessages).toMutableList()
        while (window.isNotEmpty() && window.first().first != "user") {
            window.removeAt(0)
        }
        return dropRepeatedRoles(window)
    }

    /** Keeps strict user/assistant alternation, keeping the latest of any run. */
    private fun dropRepeatedRoles(window: List<Pair<String, String>>): List<Pair<String, String>> {
        val result = mutableListOf<Pair<String, String>>()
        for (turn in window) {
            if (result.isNotEmpty() && result.last().first == turn.first) {
                result[result.lastIndex] = turn
            } else {
                result.add(turn)
            }
        }
        return result
    }
}
