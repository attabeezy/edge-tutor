package com.edgetutor.mnn.viewmodel

/**
 * Safety net for instruction-echo failures: the model regurgitating prompt
 * instructions (old routing contract or the clean contract's own text) instead
 * of tutoring. Observed on-device 2026-07-13 under student pushback.
 *
 * Patterns are high-precision literal phrases only. A single hit replaces the
 * whole answer, which matches the training contract: any passage/routing
 * meta-commentary is a rejected response.
 */
object InstructionEchoGuard {

    private val ECHO_PHRASES = listOf(
        // Old marker-routing prompt.
        "decide whether the passage",
        "decide whether the textbook",
        "route marker",
        "directly supports answering",
        "[textbook]",
        "[general]",
        "write your final answer",
        "answer from general knowledge",
        // Clean contract system prompt / user template.
        "optional study passage",
        "student question:",
        "never mention sources",
        "scaffold a stuck student",
        "ignore it silently",
        "write clean prose",
    )

    /** Mirrors META_PASSAGE_RE in src/edge_tutor/training/validate_data.py. */
    private val PASSAGE_META = Regex(
        pattern = """\b(?:provided|retrieved|optional|study|textbook)\s+(?:passage|source|context|text)\b""" +
            """|\baccording to (?:the|this) (?:passage|source|context)\b""",
        option = RegexOption.IGNORE_CASE,
    )

    private val TRAILING_ROUTE_NARRATION = Regex(
        pattern = """(?i)\s*The answer is general\.?\s*$""",
    )

    /** Returns the matched pattern (for telemetry) or null when the text is clean. */
    fun detect(text: String): String? {
        val lower = text.lowercase()
        ECHO_PHRASES.firstOrNull { it in lower }?.let { return it }
        return PASSAGE_META.find(text)?.value
    }

    /** Contract-shaped withhold reply used when an echo is detected. */
    fun recoveryText(): String =
        "Let's take this one small step at a time. Which part of the last hint feels unclear?"

    /** Strips legacy trailing route narration if the model regresses to it. */
    fun cleanAnswer(text: String): String =
        text.replace(TRAILING_ROUTE_NARRATION, "").trimEnd()
}
