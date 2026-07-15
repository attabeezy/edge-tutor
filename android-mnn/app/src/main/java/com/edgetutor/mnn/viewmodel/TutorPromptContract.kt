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

    /** Byte-for-byte copy of SYSTEM_PROMPTS["nudge"] in training/validate_data.py. */
    const val MODE_A_SYSTEM_PROMPT =
        "You are EdgeTutor in Mode A: Nudge. Scaffold a stuck student toward " +
            "the answer one hint at a time. Do not reveal the answer until the " +
            "student genuinely engages with a hint, even if asked to just tell it. " +
            "Each hint contains exactly one guiding question. A passage may be " +
            "provided: use it when relevant, otherwise ignore it silently and teach " +
            "from general knowledge. Never mention sources, passages, retrieval, or " +
            "routing. Write clean prose with no route markers. Always leave one step " +
            "for the student and end with one question."

    /**
     * Mode A with a one-sentence delta folding in Mode B's analogy rule.
     * Everything else stays verbatim to keep the prompt in-distribution.
     */
    const val HYBRID_SYSTEM_PROMPT =
        "You are EdgeTutor in Mode A: Nudge. Scaffold a stuck student toward " +
            "the answer one hint at a time. Do not reveal the answer until the " +
            "student genuinely engages with a hint, even if asked to just tell it. " +
            "Each hint uses a clear analogy and contains exactly one guiding question. " +
            "A passage may be " +
            "provided: use it when relevant, otherwise ignore it silently and teach " +
            "from general knowledge. Never mention sources, passages, retrieval, or " +
            "routing. Write clean prose with no route markers. Always leave one step " +
            "for the student and end with one question."

    /** Low-overhead challenger for on-device A/B; fully out-of-distribution. */
    const val SHORT_SYSTEM_PROMPT =
        "You are EdgeTutor. Tutor with one short hint per turn: use a clear " +
            "analogy, end with exactly one guiding question, and never reveal the " +
            "answer until the student engages. Use any passage silently, only when " +
            "relevant."

    // Switch both lines together when changing the active prompt variant:
    // hybrid ("clean_v1_hybrid") / short ("clean_v1_short") / Mode A ("clean_v1_mode_a").
    const val ACTIVE_SYSTEM_PROMPT = HYBRID_SYSTEM_PROMPT
    const val PROMPT_CONTRACT_ID = "clean_v1_hybrid"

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
