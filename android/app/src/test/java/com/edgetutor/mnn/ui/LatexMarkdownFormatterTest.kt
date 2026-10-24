package com.edgetutor.mnn.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class LatexMarkdownFormatterTest {
    @Test
    fun `normalizes parenthesis and bracket delimiters`() {
        assertEquals(
            "Use \$x + 1\$ then \$\$y = 2\$\$.",
            LatexMarkdownFormatter.normalizeDelimiters("Use \\(x + 1\\) then \\[y = 2\\]."),
        )
    }

    @Test
    fun `recovers bare fractions from model output`() {
        assertEquals(
            "R = $\\frac{1}{4}$ + $\\frac{1}{6}$",
            LatexMarkdownFormatter.recoverBareCommands("R = \\frac{1}{4} + \\frac{1}{6}"),
        )
    }

    @Test
    fun `does not wrap an already delimited fraction twice`() {
        assertEquals(
            "R = $\\frac{1}{4}$",
            LatexMarkdownFormatter.recoverBareCommands("R = $\\frac{1}{4}$"),
        )
    }

    @Test
    fun `stacks a solidus fraction`() {
        assertEquals(
            "\\frac{3}{12} + \\frac{2}{12} = \\frac{5}{12}",
            LatexMarkdownFormatter.stackFractions("3/12 + 2/12 = 5/12"),
        )
    }

    @Test
    fun `stacks a reciprocal with a variable denominator`() {
        assertEquals(
            "\\frac{1}{R} = \\frac{1}{100} + \\frac{1}{50}",
            LatexMarkdownFormatter.stackFractions("1/R = 1/100 + 1/50"),
        )
    }

    @Test
    fun `leaves ambiguous solidus chains alone`() {
        assertEquals("1/2/3", LatexMarkdownFormatter.stackFractions("1/2/3"))
    }

    @Test
    fun `leaves an existing frac command alone`() {
        val formula = "\\frac{1}{4} + \\frac{1}{6}"
        assertEquals(formula, LatexMarkdownFormatter.stackFractions(formula))
    }

    @Test
    fun `does not insert inline delimiters inside display math`() {
        val formula = "\$\$V = IR \\text{ and } \\frac{1}{R_p} = \\frac{1}{R_1} + \\frac{1}{R_2}\$\$"

        assertEquals(formula, LatexMarkdownFormatter.recoverBareCommands(formula))
    }
}
