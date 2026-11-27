package com.boxdim.ai

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.max
import kotlin.math.min

/**
 * Custom hardware-accelerated Material 3 dark overlay for drawing:
 *   - Neutral dashed outlines & labels for unselected objects
 *   - Accent outline + 8-corner 3D wireframe + attached L/W/H dimension pill for selected object
 */
class BoxOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var volumetricDivisor: Float = 5000f

    var frameOutput: TrackerFrameOutput? = null
        set(value) {
            field = value
            postInvalidateOnAnimation()
        }

    var imageWidth: Int = 720
    var imageHeight: Int = 1280

    var onTapNormalized: ((Float, Float) -> Unit)? = null

    private fun getContentRect(): RectF {
        val vw = width.toFloat().coerceAtLeast(1f)
        val vh = height.toFloat().coerceAtLeast(1f)
        val iw = imageWidth.toFloat().coerceAtLeast(1f)
        val ih = imageHeight.toFloat().coerceAtLeast(1f)
        val scale = min(vw / iw, vh / ih)
        val cw = iw * scale
        val ch = ih * scale
        val left = (vw - cw) * 0.5f
        val top = (vh - ch) * 0.5f
        return RectF(left, top, left + cw, top + ch)
    }

    private val neutralPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
        pathEffect = DashPathEffect(floatArrayOf(14f, 10f), 0f)
    }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val wireframePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val cornerDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.WHITE
    }
    private val pillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val pillBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
    }
    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }
    private val dimTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_UP && width > 0 && height > 0) {
            val cr = getContentRect()
            val nx = ((event.x - cr.left) / cr.width()).coerceIn(0f, 1f)
            val ny = ((event.y - cr.top) / cr.height()).coerceIn(0f, 1f)
            onTapNormalized?.invoke(nx, ny)
            return true
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val out = frameOutput ?: return
        val cr = getContentRect()
        val ox = cr.left; val oy = cr.top; val w = cr.width(); val h = cr.height()
        val hasSelected = out.selectedTrack != null

        // Draw unselected objects first (dimmed when another object is selected)
        for (tr in out.tracks) {
            if (tr.trackId == out.selectedTrack?.trackId) continue
            val rect = RectF(
                ox + tr.boxNorm.left * w,
                oy + tr.boxNorm.top * h,
                ox + tr.boxNorm.right * w,
                oy + tr.boxNorm.bottom * h
            )
            neutralPaint.color = if (hasSelected) Color.argb(70, 255, 255, 255) else Color.argb(190, 255, 255, 255)
            canvas.drawRoundRect(rect, 18f, 18f, neutralPaint)

            pillBgPaint.color = if (hasSelected) Color.argb(110, 15, 19, 26) else Color.argb(195, 15, 19, 26)
            labelTextPaint.alpha = if (hasSelected) 120 else 255
            val labelW = labelTextPaint.measureText(tr.category) + 28f
            val tagRect = RectF(rect.left, max(24f, rect.top - 52f), rect.left + labelW, max(70f, rect.top - 6f))
            canvas.drawRoundRect(tagRect, 14f, 14f, pillBgPaint)
            canvas.drawText(tr.category, tagRect.left + 14f, tagRect.bottom - 12f, labelTextPaint)
        }

        // Draw selected object: accent outline + 8-corner 3D wireframe + attached dimensions card
        val sel = out.selectedTrack ?: return
        val accentColor = if (sel.state == MeasureState.LOCKED) Color.rgb(52, 211, 153) else Color.rgb(34, 211, 238)
        val selRect = RectF(
            ox + sel.boxNorm.left * w,
            oy + sel.boxNorm.top * h,
            ox + sel.boxNorm.right * w,
            oy + sel.boxNorm.bottom * h
        )
        accentPaint.color = accentColor
        canvas.drawRoundRect(selRect, 20f, 20f, accentPaint)

        val corners = sel.cornersFullNorm
        if (corners != null) {
            wireframePaint.color = accentColor
            for (edge in GeometrySolver3D.EDGES_12) {
                val a = corners[edge[0]]
                val b = corners[edge[1]]
                canvas.drawLine(ox + a[0] * w, oy + a[1] * h, ox + b[0] * w, oy + b[1] * h, wireframePaint)
            }
            for (pt in corners) {
                canvas.drawCircle(ox + pt[0] * w, oy + pt[1] * h, 8f, cornerDotPaint)
            }
        }

        val dims = sel.lockedDimsCm ?: sel.dimsEmaCm
        if (dims != null) {
            val volKg = (dims[0] * dims[1] * dims[2]) / volumetricDivisor.coerceAtLeast(100f)
            val cardW = 300f
            val cardH = 186f
            val cx = max(24f, min(width - cardW - 24f, selRect.left))
            val cy = max(180f, selRect.top - cardH - 18f)
            val cardRect = RectF(cx, cy, cx + cardW, cy + cardH)
            pillBgPaint.color = Color.argb(225, 13, 17, 24)
            pillBorderPaint.color = accentColor
            canvas.drawRoundRect(cardRect, 22f, 22f, pillBgPaint)
            canvas.drawRoundRect(cardRect, 22f, 22f, pillBorderPaint)

            canvas.drawText("L  %.1f cm".format(dims[0]), cx + 24f, cy + 44f, dimTextPaint)
            canvas.drawText("W %.1f cm".format(dims[1]), cx + 24f, cy + 84f, dimTextPaint)
            canvas.drawText("H  %.1f cm".format(dims[2]), cx + 24f, cy + 124f, dimTextPaint)
            canvas.drawText("Vol %.2f kg".format(volKg), cx + 24f, cy + 166f, labelTextPaint)
        }
    }
}
