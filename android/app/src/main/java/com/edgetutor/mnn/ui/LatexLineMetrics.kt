package com.edgetutor.mnn.ui

import android.graphics.Canvas
import android.graphics.Paint
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ReplacementSpan
import io.noties.markwon.ext.latex.JLatexAsyncDrawableSpan

/**
 * Corrects the placement and width of LaTeX spans produced by the Markwon fork
 * (`com.github.Juude.Markwon:ext-latex:v4.6.2-mnnchat.1`).
 *
 * Two defects are repaired, both verified against the published bytecode.
 *
 * **Vertical placement.** `JLatexInlineAsyncDrawableSpan.getSize` measures a
 * formula as `half = bounds.bottom / 2; ascent = -half; descent = half;
 * top = ascent; bottom = 0`. The span is constructed with `ALIGN_CENTER`, and
 * `AsyncDrawableSpan.draw` centres the drawable on `(top + bottom) / 2` of the
 * line box — which those metrics place exactly on the text baseline. Ordinary
 * glyphs sit almost entirely *above* the baseline, so a baseline-centred
 * formula reads as sunken next to its own sentence. Centring instead on the
 * text's optical middle, `(ascent + descent) / 2`, lines the two up. The stray
 * `bottom = 0` is corrected in passing.
 *
 * **Width.** `JLatexMathPlugin$InlineImageSizeResolver` only compares the
 * formula against `getLastKnownCanvasWidth()`, which is not the TextView's
 * content width, so a formula wider than the line is never scaled down. A
 * `ReplacementSpan` cannot wrap, so the overflow is silently clipped. Measuring
 * against the real content width and scaling to fit keeps the whole formula on
 * screen.
 *
 * Both repairs are no-ops for formulas that already measure correctly, so a
 * fixed upstream would simply fall through.
 */
private class LineSafeLatexSpan(
    private val delegate: JLatexAsyncDrawableSpan,
    private val availableWidth: () -> Int,
) : ReplacementSpan() {

    override fun getSize(
        paint: Paint,
        text: CharSequence,
        start: Int,
        end: Int,
        fm: Paint.FontMetricsInt?,
    ): Int {
        val measured = measure(paint, text, start, end)
            ?: return delegate.getSize(paint, text, start, end, fm)

        if (fm != null) {
            val half = measured.scaledHeight / 2
            fm.ascent = measured.center - half
            fm.descent = measured.center + half
            fm.top = fm.ascent
            fm.bottom = fm.descent
        }
        return measured.width
    }

    override fun draw(
        canvas: Canvas,
        text: CharSequence,
        start: Int,
        end: Int,
        x: Float,
        top: Int,
        y: Int,
        bottom: Int,
        paint: Paint,
    ) {
        val measured = measure(paint, text, start, end)
        if (measured == null) {
            delegate.draw(canvas, text, start, end, x, top, y, bottom, paint)
            return
        }

        // The delegate centres on the midpoint of the box it is handed, so the
        // box is rebuilt around the optical centre rather than the baseline.
        val centre = y + measured.center
        val half = measured.naturalHeight / 2
        if (measured.scale == 1f) {
            delegate.draw(canvas, text, start, end, x, centre - half, y, centre + half, paint)
            return
        }

        // Scaling about the left edge and the centre keeps the formula anchored
        // where the layout reserved space for it.
        val saved = canvas.save()
        canvas.scale(measured.scale, measured.scale, x, centre.toFloat())
        delegate.draw(canvas, text, start, end, x, centre - half, y, centre + half, paint)
        canvas.restoreToCount(saved)
    }

    /** Returns null until the drawable has a result and can report real bounds. */
    private fun measure(paint: Paint, text: CharSequence, start: Int, end: Int): Measured? {
        val probe = Paint.FontMetricsInt()
        val natural = delegate.getSize(paint, text, start, end, probe)
        val naturalHeight = probe.descent - probe.ascent
        if (naturalHeight <= 0 || natural <= 0) return null

        val limit = availableWidth()
        val scale = if (limit > 0 && natural > limit) limit.toFloat() / natural else 1f
        val textMetrics = paint.fontMetricsInt
        return Measured(
            width = if (scale < 1f) limit else natural,
            naturalHeight = naturalHeight,
            scaledHeight = (naturalHeight * scale).toInt(),
            center = (textMetrics.ascent + textMetrics.descent) / 2,
            scale = scale,
        )
    }

    private class Measured(
        val width: Int,
        val naturalHeight: Int,
        val scaledHeight: Int,
        /** Offset from the baseline to the text's optical middle; negative. */
        val center: Int,
        val scale: Float,
    )
}

/**
 * Returns [this] with every LaTeX span wrapped so formulas align with the text
 * around them and stay within [contentWidth]. Text without math is returned
 * as-is.
 *
 * [contentWidth] is read lazily because spans are measured during layout, by
 * which time the host TextView knows its width.
 */
fun Spanned.withSafeLatexLineMetrics(contentWidth: () -> Int): Spanned {
    if (getSpans(0, length, JLatexAsyncDrawableSpan::class.java).isEmpty()) return this
    val out = SpannableStringBuilder(this)
    for (span in out.getSpans(0, out.length, JLatexAsyncDrawableSpan::class.java)) {
        val start = out.getSpanStart(span)
        val end = out.getSpanEnd(span)
        val flags = out.getSpanFlags(span)
        out.removeSpan(span)
        out.setSpan(LineSafeLatexSpan(span, contentWidth), start, end, flags)
    }
    return out
}
