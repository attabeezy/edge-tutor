package com.edgetutor.mnn.llm

import com.google.gson.JsonParser

object MnnThinkingPolicy {
    const val disabledConfigJson =
        """{"temperature":0.6,"jinja":{"context":{"enable_thinking":false}}}"""

    const val enabledConfigJson =
        """{"jinja":{"context":{"enable_thinking":true}}}"""

    fun isDisabled(effectiveConfigJson: String): Boolean =
        runCatching {
            !JsonParser.parseString(effectiveConfigJson)
                .asJsonObject
                .getAsJsonObject("jinja")
                .getAsJsonObject("context")
                .get("enable_thinking")
                .asBoolean
        }.getOrDefault(false)

    fun isHiddenOnlyAnswer(visibleAnswer: String, capturedThinking: String): Boolean =
        visibleAnswer.isBlank() && capturedThinking.isNotBlank()
}
