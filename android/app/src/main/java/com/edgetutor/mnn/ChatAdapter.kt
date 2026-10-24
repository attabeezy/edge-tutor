package com.edgetutor.mnn

import android.net.Uri
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.core.view.isVisible
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.edgetutor.mnn.databinding.ItemMessageAssistantBinding
import com.edgetutor.mnn.databinding.ItemMessageUserBinding
import com.edgetutor.mnn.ui.AssistantTextRenderer
import com.edgetutor.mnn.viewmodel.ChatMessage
import com.edgetutor.mnn.viewmodel.GenerationProgressText
import com.edgetutor.mnn.viewmodel.Role
import java.io.File

class ChatAdapter : ListAdapter<ChatMessage, RecyclerView.ViewHolder>(Diff) {
    /** Message ids whose retrieved-chunks (sources) box is expanded. Collapsed by default. */
    private val expandedSources = mutableSetOf<Long>()

    override fun getItemViewType(position: Int) =
        if (getItem(position).role == Role.USER) USER else ASSISTANT

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
        val inflater = LayoutInflater.from(parent.context)
        return if (viewType == USER) {
            UserHolder(ItemMessageUserBinding.inflate(inflater, parent, false))
        } else {
            AssistantHolder(ItemMessageAssistantBinding.inflate(inflater, parent, false))
        }
    }

    override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
        when (holder) {
            is UserHolder -> holder.bind(getItem(position))
            is AssistantHolder -> holder.bind(getItem(position))
        }
    }

    override fun onBindViewHolder(
        holder: RecyclerView.ViewHolder,
        position: Int,
        payloads: MutableList<Any>,
    ) {
        if (holder is AssistantHolder && payloads.isNotEmpty()) {
            val assistantPayloads = payloads.filterIsInstance<AssistantPayload>()
            if (assistantPayloads.isEmpty()) {
                super.onBindViewHolder(holder, position, payloads)
                return
            }
            val changes = assistantPayloads.fold(AssistantPayload()) {
                accumulated, payload -> accumulated + payload
            }
            holder.bindPartial(getItem(position), changes)
        } else {
            super.onBindViewHolder(holder, position, payloads)
        }
    }

    class UserHolder(private val binding: ItemMessageUserBinding) : RecyclerView.ViewHolder(binding.root) {
        fun bind(item: ChatMessage) = with(binding) {
            message.text = item.text
            image.isVisible = item.imagePath != null
            item.imagePath?.let {
                image.setImageURI(Uri.fromFile(File(it)))
                image.setOnClickListener { _ -> FullScreenImageDialog.show(image.context, it) }
            }
        }
    }

    inner class AssistantHolder(private val binding: ItemMessageAssistantBinding) : RecyclerView.ViewHolder(binding.root) {
        private val textRenderer = AssistantTextRenderer(binding.message)

        fun bind(item: ChatMessage) = with(binding) {
            bindGeneration(item)
            textRenderer.render(item)
            bindThinking(item)
            bindSources(item)
            bindMetrics(item)
        }

        fun bindPartial(item: ChatMessage, payload: AssistantPayload) {
            if (payload.text || payload.completion) textRenderer.render(item)
            if (payload.progress || payload.completion) bindGeneration(item)
            if (payload.thinking) bindThinking(item)
            if (payload.sources) bindSources(item)
            if (payload.metrics) bindMetrics(item)
        }

        private fun bindGeneration(item: ChatMessage) = with(binding) {
            val terminalStatus = when (item.completionState) {
                "stopped" -> "Generation stopped"
                "error" -> "Couldn’t generate response"
                "truncated" -> "Response reached its limit — ask me to continue"
                else -> null
            }
            generationStatusGroup.isVisible = item.generationProgress != null || terminalStatus != null
            generationSpinner.isVisible = item.generationProgress != null
            generationStatus.text = item.generationProgress?.let(GenerationProgressText::format)
                ?: terminalStatus.orEmpty()
        }

        private fun bindThinking(item: ChatMessage) = with(binding) {
            thinkingGroup.isVisible = !item.thinking.isNullOrBlank()
            thinking.text = item.thinking
            thinkingHeader.setOnClickListener {
                thinking.visibility = if (thinking.isVisible) View.GONE else View.VISIBLE
                thinkingHeader.text = if (thinking.isVisible) "Thinking Process  ▾" else "Thinking Process  ▸"
            }
        }

        private fun bindSources(item: ChatMessage) = with(binding) {
            val hasSources = item.sources.isNotEmpty()
            sourcesHeader.isVisible = hasSources
            sources.text = item.sources.joinToString("\n\n") { "Textbook source\n$it" }
            val expanded = item.id in expandedSources
            sources.isVisible = hasSources && expanded
            sourcesHeader.text = if (expanded) "Hide sources  ▾" else "Show sources  ▸"
            sourcesHeader.setOnClickListener {
                if (item.id in expandedSources) expandedSources.remove(item.id)
                else expandedSources.add(item.id)
                bindingAdapterPosition.takeIf { it != RecyclerView.NO_POSITION }?.let(::notifyItemChanged)
            }
        }

        private fun bindMetrics(item: ChatMessage) = with(binding) {
            metrics.isVisible = item.metricsText != null
            metrics.text = item.metricsText
        }
    }

    private object Diff : DiffUtil.ItemCallback<ChatMessage>() {
        override fun areItemsTheSame(old: ChatMessage, new: ChatMessage) = old.id == new.id
        override fun areContentsTheSame(old: ChatMessage, new: ChatMessage) = old == new

        override fun getChangePayload(old: ChatMessage, new: ChatMessage): Any? {
            if (old.role != Role.ASSISTANT || new.role != Role.ASSISTANT) return null
            if (old.imagePath != new.imagePath) return null
            return AssistantPayload(
                text = old.text != new.text,
                completion = old.completionState != new.completionState,
                progress = old.generationProgress != new.generationProgress,
                thinking = old.thinking != new.thinking,
                sources = old.sources != new.sources,
                metrics = old.metricsText != new.metricsText,
            )
        }
    }

    data class AssistantPayload(
        val text: Boolean = false,
        val completion: Boolean = false,
        val progress: Boolean = false,
        val thinking: Boolean = false,
        val sources: Boolean = false,
        val metrics: Boolean = false,
    ) {
        operator fun plus(other: AssistantPayload) = AssistantPayload(
            text || other.text,
            completion || other.completion,
            progress || other.progress,
            thinking || other.thinking,
            sources || other.sources,
            metrics || other.metrics,
        )
    }

    private companion object {
        const val USER = 1
        const val ASSISTANT = 2
    }
}
