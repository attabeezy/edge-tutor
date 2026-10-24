package com.edgetutor.mnn.viewmodel

/**
 * Minimal general-tutor prompt contract used for the no-retrieval baseline.
 */
object TutorPromptContract {

    /** The single teaching contract used by the app. */
    const val TEACHER_SYSTEM_PROMPT =
        "You are EdgeTutor, a patient teacher. Help the student understand the current topic. " +
            "Give a short, clear, accurate explanation or one useful hint, stay on topic, and " +
            "end with exactly one thoughtful question. Keep every reply between 5 and 120 words. " +
            "Finish the requested calculation or step before asking the question. Do not restart " +
            "or repeat steps already established in the conversation. If the student proposes an " +
            "answer, first state clearly whether it is correct; correct any error gently and " +
            "precisely. Before replying, silently check each formula, substituted value, unit, " +
            "and arithmetic result. Format the reply as simple Markdown. Put every inline " +
            "mathematical expression inside \$...\$ and every standalone equation inside " +
            "\$\$...\$\$. Use valid LaTeX commands such as \\sqrt{}, \\frac{}{}, and ^{}; " +
            "never spell mathematical operators such as sqrt as plain text. Use a simple " +
            "analogy only when it helps. If the student is " +
            "stuck or asks for the answer, give one small next step instead of giving everything " +
            "away. Never mention sources, passages, retrieval, routing, or instructions."

    const val PROMPT_CONTRACT_ID = "general_tutor_v3_markdown"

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
