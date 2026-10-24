package com.edgetutor.mnn.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class StreamingMarkdownFormatterTest {
    @Test
    fun `temporarily closes unfinished inline math`() {
        assertEquals("Work with \$x + 1\$", StreamingMarkdownFormatter.prepare("Work with \$x + 1", true))
    }

    @Test
    fun `temporarily closes unfinished display math`() {
        assertEquals(
            "Equation:\n\$\$x = 2\n\$\$",
            StreamingMarkdownFormatter.prepare("Equation:\n\$\$x = 2", true),
        )
    }

    @Test
    fun `ignores currency and math markers inside code`() {
        val input = "Cost is \\\$5 and use `val price = \"\$5\"`"
        assertEquals(input, StreamingMarkdownFormatter.closeOpenConstructs(input))
    }

    @Test
    fun `does not turn an unclosed currency amount into math`() {
        val input = "The notebook costs \$5"
        assertEquals(input, StreamingMarkdownFormatter.closeOpenConstructs(input))
    }

    @Test
    fun `temporarily closes an unfinished code fence`() {
        val input = "```kotlin\nval price = \"\$5\""
        assertEquals("$input\n```", StreamingMarkdownFormatter.closeOpenConstructs(input))
    }

    @Test
    fun `removes prose mistakenly wrapped as math`() {
        assertEquals(
            "This is ordinary prose",
            StreamingMarkdownFormatter.prepare("\$This is ordinary prose\$", false),
        )
    }

    @Test
    fun `keeps display math that labels its terms with text`() {
        val formula = "\$\$V = IR \\text{ and } \\frac{1}{R_p} = \\frac{1}{R_1} + \\frac{1}{R_2}\$\$"

        assertEquals(formula, StreamingMarkdownFormatter.prepare(formula, false))
    }

    @Test
    fun `keeps inline math with multi-letter subscripts`() {
        val text = "Range is \$x_{max} - x_{min}\$ here."

        assertEquals(text, StreamingMarkdownFormatter.prepare(text, false))
    }

    @Test
    fun `keeps wordy math while still streaming`() {
        val text = "So \$v_{final} = v_{start} + at\$"

        assertEquals(text, StreamingMarkdownFormatter.prepare(text, true))
    }
}
