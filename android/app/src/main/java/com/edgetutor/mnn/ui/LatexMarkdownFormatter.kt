package com.edgetutor.mnn.ui

/** Normalizes common model-emitted LaTeX into delimiters understood by Markwon. */
object LatexMarkdownFormatter {
    private val bareFraction =
        Regex("""(?<![$\\])\\frac\{[^{}\n]+\}\{[^{}\n]+\}""")
    private val bareLargeOperator = Regex(
        """(?<![$\\])\\(?:nabla|int|sum)\b(?:\s+\\(?:cdot|mathbf\{[^}\n]+\})|\s+[A-Za-z0-9_^{}]+){0,4}""",
    )

    // Operands a solidus may join. Multi-letter runs are excluded so unit
    // strings such as `m/s` are never restyled as a stacked fraction.
    private const val FRACTION_TERM =
        "(?:\\d+(?:\\.\\d+)?|[A-Za-z](?:_\\{?[A-Za-z0-9]{1,4}\\}?)?)"
    private val solidusFraction =
        Regex("(?<![\\w}/\\\\])($FRACTION_TERM)\\s*/\\s*($FRACTION_TERM)(?![\\w{/])")

    /**
     * Rewrites `a/b` as `\frac{a}{b}` so fractions stack the way a textbook
     * prints them. Intended for the inside of a math region only — the caller
     * is responsible for not handing it prose.
     *
     * Chains such as `1/2/3` are left alone: the lookarounds refuse an operand
     * that touches another solidus, so an ambiguous grouping is never invented.
     */
    fun stackFractions(math: String): String =
        solidusFraction.replace(math) { "\\frac{${it.groupValues[1]}}{${it.groupValues[2]}}" }

    fun normalizeDelimiters(raw: String): String = raw
        .replace("\\(", "$")
        .replace("\\)", "$")
        .replace("\\[", "$$")
        .replace("\\]", "$$")

    /** Adds delimiters only to prose regions; commands already inside math stay untouched. */
    fun recoverBareCommands(raw: String): String {
        val out = StringBuilder(raw.length)
        var segmentStart = 0
        var index = 0
        var openDelimiter: String? = null
        while (index < raw.length) {
            if (raw[index] != '$' || (index > 0 && raw[index - 1] == '\\')) {
                index++
                continue
            }
            val delimiter = if (index + 1 < raw.length && raw[index + 1] == '$') "$$" else "$"
            if (openDelimiter == null) {
                out.append(recoverInProse(raw.substring(segmentStart, index)))
                out.append(delimiter)
                openDelimiter = delimiter
                index += delimiter.length
                segmentStart = index
            } else if (delimiter == openDelimiter) {
                out.append(raw.substring(segmentStart, index))
                out.append(delimiter)
                openDelimiter = null
                index += delimiter.length
                segmentStart = index
            } else {
                index += delimiter.length
            }
        }
        val remainder = raw.substring(segmentStart)
        out.append(if (openDelimiter == null) recoverInProse(remainder) else remainder)
        return out.toString()
    }

    private fun recoverInProse(text: String): String = text
        .let { bareFraction.replace(it) { match -> "$${match.value}$" } }
        .let { bareLargeOperator.replace(it) { match -> "$${match.value.trim()}$" } }
}
