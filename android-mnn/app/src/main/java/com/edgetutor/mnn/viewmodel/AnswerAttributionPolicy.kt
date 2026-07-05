package com.edgetutor.mnn.viewmodel

object AnswerAttributionPolicy {
    fun isGeneralKnowledgeAnswer(route: QueryRoute): Boolean =
        route != QueryRoute.TEXTBOOK
}