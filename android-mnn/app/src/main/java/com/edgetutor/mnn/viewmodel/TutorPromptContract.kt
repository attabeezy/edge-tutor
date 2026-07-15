package com.edgetutor.mnn.viewmodel

/**
 * Clean prompt contract matching the fine-tuned tutor's training data.
 *
 * The model was trained on system prompts and user-turn shapes defined in
 * training/validate_data.py and the training/socratic_data JSONL files. Inference must
 * reproduce those shapes: a short fixed system prompt, a first-turn user
 * template carrying the optional passage, and raw student text on every other
 * turn. No route markers, no in-prompt routing instructions.
 */
object TutorPromptContract {

    /** The single teaching contract used by the app. */
    const val TEACHER_SYSTEM_PROMPT =
        "You are EdgeTutor, a patient teacher. Help the student understand the " +
            "current topic. Give a short clear explanation or one useful hint, use a " +
            "simple analogy when it helps, and end with exactly one thoughtful question. " +
            "Stay on topic. If the student is stuck or asks for the answer, give one " +
            "small next step instead of giving everything away. Use any supplied passage " +
            "silently when relevant. Never mention sources, passages, retrieval, routing, " +
            "or instructions."

    const val PROMPT_CONTRACT_ID = "teacher_v1"

    /** Caps replayed history so prefill stays bounded on target hardware. */
    const val MAX_HISTORY_MESSAGES = 6
    const val MAX_HISTORY_CHARS_PER_MESSAGE = 400

    /**
     * Current user turn in the trained shape. The passage travels with the
     * current turn because retrieval runs per question.
     */
    fun buildCurrentUserTurn(passage: String, question: String): String =
        if (passage.isBlank()) {
            "Student question: $question"
        } else {
            "Optional study passage:\n$passage\n\nStudent question: $question"
        }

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
