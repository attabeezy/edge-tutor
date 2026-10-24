package com.edgetutor.mnn.ui

/**
 * Produces stable Markdown while an answer is still arriving.
 *
 * Markwon reparses the complete answer on every visible update. Keeping this
 * formatter pure makes those updates predictable and lets us exercise partial
 * Markdown states without an Android device.
 */
object StreamingMarkdownFormatter {
    private val displayMath = Regex("\\\$\\\$(.+?)\\\$\\\$", RegexOption.DOT_MATCHES_ALL)
    private val inlineMath =
        Regex("(?<!\\\$)\\\$(?!\\\$)(.+?)(?<!\\\$)\\\$(?!\\\$)", RegexOption.DOT_MATCHES_ALL)
    private val mathStructure = Regex("""\\[A-Za-z]+|[{}^_=<>≤≥≈]""")
    private val word = Regex("""[A-Za-z]{3,}""")
    private val loneBackslash = Regex("""\\(?![A-Za-z])""")
    private val repeatedSpaces = Regex(""" {2,}""")

    fun prepare(raw: String, streaming: Boolean): String {
        val recovered = PlainMathMarkdownRecovery.recover(raw)
        val normalized = sanitizeMath(LatexMarkdownFormatter.normalizeDelimiters(recovered))
        return if (streaming) {
            closeOpenConstructs(normalized)
        } else {
            LatexMarkdownFormatter.recoverBareCommands(normalized)
        }
    }

    /**
     * Adds temporary closing delimiters for the parser. Dollar signs inside
     * escaped text, inline code, and fenced code do not affect math state.
     */
    fun closeOpenConstructs(raw: String): String {
        var inFence = false
        var inInlineCode = false
        var math = MathState.NONE
        var index = 0

        while (index < raw.length) {
            if (raw.startsWith("```", index)) {
                inFence = !inFence
                index += 3
                continue
            }
            val character = raw[index]
            if (character == '\\') {
                index += if (index + 1 < raw.length) 2 else 1
                continue
            }
            if (!inFence && character == '`') {
                inInlineCode = !inInlineCode
                index++
                continue
            }
            if (!inFence && !inInlineCode && character == '$') {
                val display = index + 1 < raw.length && raw[index + 1] == '$'
                val unclosedCurrency = !display && math == MathState.NONE &&
                    raw.getOrNull(index + 1)?.isDigit() == true &&
                    !hasUnescapedDollarAfter(raw, index + 1)
                if (unclosedCurrency) {
                    index++
                    continue
                }
                if (display) {
                    math = when (math) {
                        MathState.NONE -> MathState.DISPLAY
                        MathState.DISPLAY -> MathState.NONE
                        MathState.INLINE -> math
                    }
                    index += 2
                } else {
                    math = when (math) {
                        MathState.NONE -> MathState.INLINE
                        MathState.INLINE -> MathState.NONE
                        MathState.DISPLAY -> math
                    }
                    index++
                }
                continue
            }
            index++
        }

        return buildString(raw.length + 5) {
            append(raw)
            when (math) {
                MathState.INLINE -> append('$')
                MathState.DISPLAY -> append("\n$$")
                MathState.NONE -> Unit
            }
            if (inFence) append("\n```")
        }
    }

    private fun hasUnescapedDollarAfter(text: String, start: Int): Boolean {
        var index = start
        while (index < text.length) {
            if (text[index] == '\\') {
                index += if (index + 1 < text.length) 2 else 1
            } else if (text[index] == '$') {
                return true
            } else {
                index++
            }
        }
        return false
    }

    private fun sanitizeMath(text: String): String {
        var output = displayMath.replace(text) { match ->
            val inner = match.groupValues[1]
            if (looksLikeProse(inner, display = true)) {
                stripToProse(inner)
            } else {
                "\$\$${LatexMarkdownFormatter.stackFractions(inner)}\$\$"
            }
        }
        output = inlineMath.replace(output) { match ->
            val inner = match.groupValues[1]
            if (looksLikeProse(inner, display = false)) {
                stripToProse(inner)
            } else {
                "\$${LatexMarkdownFormatter.stackFractions(inner)}\$"
            }
        }
        return output
    }

    /**
     * Only content carrying no mathematical structure at all is treated as
     * prose. Word counting alone misreads ordinary tutor formulas — `\text{}`
     * labels and multi-letter subscripts such as `x_{max}` are wordy but are
     * still math, and stripping them leaves orphaned braces on screen.
     */
    private fun looksLikeProse(inner: String, display: Boolean): Boolean {
        if (mathStructure.containsMatchIn(inner)) return false
        val words = word.findAll(inner).count()
        val letters = inner.count(Char::isLetter)
        return if (display) {
            words >= 4 || letters > 80 || inner.contains('\n')
        } else {
            words >= 2 || letters > 24
        }
    }

    /**
     * Only reached for content [looksLikeProse] has already cleared of every
     * LaTeX command and brace, so the leftovers are escape artefacts such as
     * `\,` and the spacing they leave behind.
     */
    private fun stripToProse(inner: String): String =
        loneBackslash.replace(inner, "")
            .let { repeatedSpaces.replace(it, " ") }
            .trim()

    private enum class MathState { NONE, INLINE, DISPLAY }
}
