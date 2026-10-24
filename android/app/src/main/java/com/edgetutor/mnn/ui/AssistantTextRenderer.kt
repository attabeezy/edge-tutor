package com.edgetutor.mnn.ui

import android.text.Spanned
import android.widget.TextView
import androidx.core.view.isVisible
import com.edgetutor.mnn.R
import com.edgetutor.mnn.viewmodel.ChatMessage
import io.noties.markwon.AbstractMarkwonPlugin
import io.noties.markwon.Markwon
import io.noties.markwon.core.MarkwonTheme
import io.noties.markwon.ext.latex.JLatexMathPlugin
import io.noties.markwon.ext.tables.TablePlugin
import io.noties.markwon.inlineparser.MarkwonInlineParserPlugin

/** Owns rich-text rendering and per-holder render caching for assistant text. */
class AssistantTextRenderer(private val view: TextView) {
    private var renderedMessageId: Long? = null
    private var renderedMarkdown: String? = null
    private var selectable: Boolean? = null

    private val markwon = Markwon.builder(view.context)
        .usePlugin(object : AbstractMarkwonPlugin() {
            override fun configureTheme(builder: MarkwonTheme.Builder) {
                val resources = view.resources
                builder
                    .blockMargin(resources.getDimensionPixelSize(R.dimen.markdown_block_margin))
                    .bulletWidth(resources.getDimensionPixelSize(R.dimen.markdown_bullet_width))
                    .codeBlockMargin(resources.getDimensionPixelSize(R.dimen.markdown_code_margin))
                    .codeBackgroundColor(view.context.getColor(R.color.markdown_code_background))
                    .codeTextColor(view.context.getColor(R.color.markdown_code_text))
            }
        })
        .usePlugin(MarkwonInlineParserPlugin.create { it.addInlineProcessor(LatexInlineProcessor()) })
        .usePlugin(TablePlugin.create(view.context))
        .usePlugin(JLatexMathPlugin.create(view.textSize, view.textSize) { it.inlinesEnabled(true) })
        .build()

    fun render(item: ChatMessage) {
        val streaming = item.completionState == "streaming"
        setSelectable(!streaming)
        view.isVisible = item.text.isNotEmpty()
        if (item.text.isEmpty()) {
            clear(item.id)
            return
        }

        val markdown = StreamingMarkdownFormatter.prepare(item.text, streaming)
        if (renderedMessageId == item.id && renderedMarkdown == markdown) return

        renderedMessageId = item.id
        renderedMarkdown = markdown
        markwon.setParsedMarkdown(view, markwon.toMarkdown(markdown))
        val rendered = view.text
        if (rendered is Spanned) {
            view.text = rendered.withSafeLatexLineMetrics {
                view.width - view.paddingLeft - view.paddingRight
            }
        }
    }

    private fun clear(messageId: Long) {
        renderedMessageId = messageId
        renderedMarkdown = ""
        if (view.text.isNotEmpty()) view.text = ""
    }

    private fun setSelectable(value: Boolean) {
        if (selectable == value) return
        selectable = value
        view.setTextIsSelectable(value)
    }
}
