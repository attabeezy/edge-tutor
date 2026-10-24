package com.edgetutor.mnn.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class PlainMathMarkdownRecoveryTest {
    @Test
    fun `recovers a quadratic formula after a prose label`() {
        assertEquals(
            "Use the formula: \$x = (-b \\sqrt{b - 4ac}) / (2a)\$.",
            PlainMathMarkdownRecovery.recover(
                "Use the formula: x = (-b sqrt(b - 4ac)) / (2a).",
            ),
        )
    }

    @Test
    fun `recovers compact roots and approximations`() {
        assertEquals(
            "Check: \$x = (-3 + \\sqrt{17}) / 4 \\approx 0.29\$.",
            PlainMathMarkdownRecovery.recover("Check: x = (-3 + sqrt17) / 4 ~ 0.29."),
        )
    }

    @Test
    fun `recovers a standalone equation line`() {
        assertEquals("\$2x + 3 = 7\$", PlainMathMarkdownRecovery.recover("2x + 3 = 7"))
    }

    @Test
    fun `leaves ordinary prose currency ratios and urls alone`() {
        val text = "Remember: this costs \$5. The ratio is 2:1. Visit https://example.com."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }

    @Test
    fun `leaves existing markdown math untouched`() {
        val text = "Use \$x = \\frac{-b}{2a}\$."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }

    @Test
    fun `recovers a mid-sentence equation on a line that already has math`() {
        assertEquals(
            "Solve \$2x + 3 = 7\$ by subtracting 3 from both sides: \$2x = 7 - 3\$.",
            PlainMathMarkdownRecovery.recover(
                "Solve 2x + 3 = 7 by subtracting 3 from both sides: \$2x = 7 - 3\$.",
            ),
        )
    }

    @Test
    fun `recovers every equation in a sentence`() {
        assertEquals(
            "Since \$a = 2\$ and \$b = 3\$, add them.",
            PlainMathMarkdownRecovery.recover("Since a = 2 and b = 3, add them."),
        )
    }

    @Test
    fun `leaves prose containing an equals sign alone`() {
        val text = "In this notation success = progress over time."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }

    @Test
    fun `leaves query strings in urls alone`() {
        val text = "Open https://example.com/search?q=2 for more."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }

    @Test
    fun `recovers bare fractions beside recovered math`() {
        assertEquals(
            "Multiply to get \$3/12\$ and \$2/12\$. Add: \$3/12 + 2/12 = 5/12\$.",
            PlainMathMarkdownRecovery.recover(
                "Multiply to get 3/12 and 2/12. Add: 3/12 + 2/12 = 5/12.",
            ),
        )
    }

    @Test
    fun `leaves bare fractions alone in a sentence without math`() {
        val text = "Read pages 3/12 of the chapter tonight."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }

    @Test
    fun `leaves units and full dates alone beside math`() {
        assertEquals(
            "Speed m/s on 12/25/2025 when \$x = 2\$.",
            PlainMathMarkdownRecovery.recover("Speed m/s on 12/25/2025 when x = 2."),
        )
    }

    @Test
    fun `leaves a decimal continuation alone beside math`() {
        assertEquals(
            "Scale by 1/2.5 when \$x = 2\$.",
            PlainMathMarkdownRecovery.recover("Scale by 1/2.5 when x = 2."),
        )
    }

    @Test
    fun `leaves an unpaired dollar line alone`() {
        val text = "The book costs \$5 and x = 2 here."
        assertEquals(text, PlainMathMarkdownRecovery.recover(text))
    }
}
