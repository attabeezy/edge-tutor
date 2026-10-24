package com.edgetutor.mnn.ui

/**
 * Recovers equation clauses emitted as plain text by small local models.
 *
 * This intentionally targets narrow, high-confidence shapes: an equation after
 * a colon, or a standalone equation line. Prose containing a number, currency,
 * a URL, or a ratio is left alone.
 */
object PlainMathMarkdownRecovery {
    private val longWord = Regex("""[A-Za-z]{3,}""")
    private val compactSqrt = Regex("""\bsqrt\s*([A-Za-z0-9.]+)""", RegexOption.IGNORE_CASE)

    // A term is a number (optionally carrying one variable letter) or a single
    // variable with a short subscript. Multi-letter words can never match, which
    // is what keeps ordinary prose containing "=" out of the equation path.
    private const val TERM = "(?:\\d+(?:\\.\\d+)?[A-Za-z]?|[A-Za-z](?:_\\{?[A-Za-z0-9]{1,4}\\}?)?)"
    private const val SIDE = "$TERM(?:\\s*[-+*/^]\\s*$TERM)*"
    private val inlineEquation = Regex("(?<!\\w)$SIDE\\s*=\\s*$SIDE(?!\\w)")

    // Digits on both sides only, so `m/s` and `x/y` stay prose. An operand may
    // not touch a second solidus, which refuses `12/25/2025`. A two-part date
    // is indistinguishable from a fraction by shape alone; the caller's
    // "sentence already contains math" guard is what keeps one out of reach.
    // The trailing guard rejects a decimal continuation (`1/2.5`) but still
    // allows a fraction that ends a sentence (`2/12.`).
    private val bareFraction = Regex("(?<![\\w./])\\d+\\s*/\\s*\\d+(?![\\w/])(?!\\.\\d)")

    fun recover(raw: String): String = raw.lineSequence()
        .joinToString("\n", transform = ::recoverLine)

    private fun recoverLine(line: String): String {
        if (line.isBlank()) return line
        // A line the model already delimited still tends to leave its opening
        // equation as prose, so the prose either side of the math is recovered
        // rather than the whole line being skipped.
        val recovered = if ('$' in line) line else recoverClauses(line)
        val withEquations = mapProse(recovered, ::wrapEquations)
        // Bare fractions are only recovered in a sentence that already carries
        // math. That keeps a date or a ratio in ordinary prose out of reach
        // while still making `3/12` match the equation printed beside it.
        if ('$' !in withEquations) return withEquations
        return mapProse(withEquations, ::wrapFractions)
    }

    private fun recoverClauses(line: String): String {
        val output = StringBuilder(line.length + 16)
        var cursor = 0
        var recoveredClause = false
        while (cursor < line.length) {
            val colon = line.indexOf(':', cursor)
            if (colon < 0) break
            val clauseStart = colon + 1 + line.substring(colon + 1).takeWhile(Char::isWhitespace).length
            val clauseEnd = findClauseEnd(line, clauseStart)
            val candidate = line.substring(clauseStart, clauseEnd).trimEnd()
            if (looksLikeEquation(candidate)) {
                output.append(line, cursor, clauseStart)
                output.append(delimit(toLatex(candidate)))
                cursor = clauseEnd - (line.substring(clauseStart, clauseEnd).length - candidate.length)
                recoveredClause = true
            } else {
                output.append(line, cursor, colon + 1)
                cursor = colon + 1
            }
        }
        if (recoveredClause) {
            output.append(line, cursor, line.length)
            return output.toString()
        }

        val trimmed = line.trim()
        return if (looksLikeStandaloneEquation(trimmed)) {
            val leading = line.takeWhile(Char::isWhitespace)
            val trailing = line.takeLastWhile(Char::isWhitespace)
            leading + delimit(toLatex(trimmed)) + trailing
        } else {
            line
        }
    }

    /**
     * Applies [transform] to the prose regions of [line], leaving any region
     * the model already delimited untouched. Lines whose delimiters do not pair
     * up are left alone entirely — a lone `$` is far more likely to be a price
     * than an unclosed formula.
     */
    private fun mapProse(line: String, transform: (String) -> String): String {
        if ("$$" in line) return line
        val delimiters = unescapedDollars(line)
        if (delimiters.size % 2 != 0) return line

        val output = StringBuilder(line.length + 16)
        var cursor = 0
        var index = 0
        while (index < delimiters.size) {
            val open = delimiters[index]
            val close = delimiters[index + 1]
            output.append(transform(line.substring(cursor, open)))
            output.append(line, open, close + 1)
            cursor = close + 1
            index += 2
        }
        output.append(transform(line.substring(cursor)))
        return output.toString()
    }

    private fun unescapedDollars(line: String): List<Int> {
        val positions = mutableListOf<Int>()
        var index = 0
        while (index < line.length) {
            when {
                line[index] == '\\' -> index += 2
                line[index] == '$' -> { positions.add(index); index++ }
                else -> index++
            }
        }
        return positions
    }

    private fun wrapEquations(prose: String): String {
        if ('=' !in prose || "://" in prose) return prose
        return inlineEquation.replace(prose) { "$${it.value}$" }
    }

    private fun wrapFractions(prose: String): String {
        if ('/' !in prose || "://" in prose) return prose
        return bareFraction.replace(prose) { "$${it.value}$" }
    }

    private fun findClauseEnd(line: String, start: Int): Int {
        var depth = 0
        var index = start
        while (index < line.length) {
            when (line[index]) {
                '(' -> depth++
                ')' -> if (depth > 0) depth--
                '.' -> {
                    val decimalPoint = line.getOrNull(index - 1)?.isDigit() == true &&
                        line.getOrNull(index + 1)?.isDigit() == true
                    if (depth == 0 && !decimalPoint) return index
                }
            }
            index++
        }
        return line.length
    }

    private fun looksLikeEquation(text: String): Boolean {
        if (text.isBlank() || text.contains("://")) return false
        val proseProbe = text.replace("sqrt", "", ignoreCase = true)
        return hasEquationOperator(text) && longWord.findAll(proseProbe).count() <= 1 &&
            mathCharacterRatio(text) >= 0.45
    }

    private fun looksLikeStandaloneEquation(text: String): Boolean {
        if (!looksLikeEquation(text)) return false
        if (longWord.findAll(text.replace("sqrt", "", ignoreCase = true)).count() > 1) return false
        return text.firstOrNull()?.let { it.isDigit() || it.isLetter() || it == '(' || it == '-' } == true
    }

    private fun hasEquationOperator(text: String): Boolean =
        '=' in text || '~' in text || '≈' in text || '≤' in text || '≥' in text ||
            " < " in text || " > " in text

    private fun mathCharacterRatio(text: String): Double {
        val significant = text.count { !it.isWhitespace() }
        if (significant == 0) return 0.0
        val mathematical = text.count {
            it.isDigit() || it in "=~≈≤≥<>+-−*/^_()[]{}.," || it.isLetter()
        }
        return mathematical.toDouble() / significant
    }

    private fun toLatex(plain: String): String {
        var output = replaceParenthesizedSquareRoots(plain)
        output = compactSqrt.replace(output) { match -> "\\sqrt{${match.groupValues[1]}}" }
        output = output
            .replace("+/−", "\\pm ")
            .replace("+/-", "\\pm ")
            .replace("±", "\\pm ")
            .replace(Regex("""\s*[~≈]\s*""")) { " \\approx " }
            .replace(Regex("""\s*≤\s*""")) { " \\le " }
            .replace(Regex("""\s*≥\s*""")) { " \\ge " }
        return output.trim()
    }

    private fun replaceParenthesizedSquareRoots(text: String): String {
        val output = StringBuilder(text.length + 8)
        var cursor = 0
        while (cursor < text.length) {
            val start = text.indexOf("sqrt(", cursor, ignoreCase = true)
            if (start < 0) {
                output.append(text, cursor, text.length)
                break
            }
            output.append(text, cursor, start)
            var depth = 1
            var end = start + 5
            while (end < text.length && depth > 0) {
                when (text[end]) {
                    '(' -> depth++
                    ')' -> depth--
                }
                end++
            }
            if (depth != 0) {
                output.append(text, start, text.length)
                break
            }
            val radicand = text.substring(start + 5, end - 1)
            output.append("\\sqrt{").append(radicand).append('}')
            cursor = end
        }
        return output.toString()
    }

    private fun delimit(latex: String): String =
        if (latex.length > DISPLAY_THRESHOLD) "\n\n$$$latex$$\n\n" else "$$latex$"

    private const val DISPLAY_THRESHOLD = 48
}
