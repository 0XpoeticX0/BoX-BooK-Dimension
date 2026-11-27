package com.boxdim.ar

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import com.boxdim.ai.GeometrySolver3D
import com.boxdim.ai.MeasureState
import com.boxdim.ai.ReconstructionMode
import com.boxdim.ai.ScaleSource
import kotlin.math.max
import kotlin.math.min

/**
 * Light-Neutral Material 3 AR Canvas Overlay supporting BOTH:
 *   - Mode A (Quick 3D Single-View F4): displays immediate 3D wireframe + proportions
 *     (or Depth/Reference cm) and explicitly distinguishes monocular scale ambiguity.
 *   - Mode B (ARCore Multi-View F3): displays world-anchored metric 3D cuboid & cm badge.
 */
class ArMeasureOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var volumetricDivisor: Float = 5000f

    var frameState: ArFrameRenderState? = null
        set(value) {
            field = value
            postInvalidateOnAnimation()
        }

    var liveProjectedCorners: Array<FloatArray>? = null
        set(value) {
            field = value
            postInvalidateOnAnimation()
        }

    var onTapViewNormalized: ((Float, Float) -> Unit)? = null

    private val cobalt = Color.rgb(37, 99, 235)
    private val emerald = Color.rgb(5, 150, 105)
    private val slateIndigo = Color.rgb(79, 70, 229)
    private val graphite = Color.rgb(30, 36, 43)

    private val unselectedStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
        color = Color.argb(210, 255, 255, 255)
        pathEffect = DashPathEffect(floatArrayOf(12f, 10f), 0f)
    }

    private val unselectedTagBg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(235, 250, 249, 246)
    }

    private val unselectedTagBorder = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f
        color = Color.rgb(218, 215, 206)
    }

    private val unselectedText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = graphite
        textSize = 33f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val wirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val faceFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val vertexOuterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val vertexInnerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.WHITE
    }

    private val cardBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(244, 255, 255, 255)
    }

    private val cardBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    private val cardDimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = graphite
        textSize = 35f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val cardSubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 25f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_UP && width > 0 && height > 0) {
            val nx = (event.x / width.toFloat()).coerceIn(0f, 1f)
            val ny = (event.y / height.toFloat()).coerceIn(0f, 1f)
            onTapViewNormalized?.invoke(nx, ny)
            return true
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val st = frameState ?: return
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val hasSelected = st.selectedTrack != null

        // 1. Unselected objects
        for (tr in st.tracks) {
            if (tr.trackId == st.selectedTrack?.trackId) continue
            val r = tr.boxViewNorm
            val left = r.left * w
            val top = r.top * h
            val right = r.right * w
            val bottom = r.bottom * h

            unselectedStroke.alpha = if (hasSelected) 85 else 210
            canvas.drawRoundRect(left, top, right, bottom, 18f, 18f, unselectedStroke)

            if (!hasSelected) {
                val label = tr.category
                val tw = unselectedText.measureText(label)
                val pillRect = RectF(left, max(10f, top - 52f), left + tw + 30f, max(54f, top - 8f))
                canvas.drawRoundRect(pillRect, 22f, 22f, unselectedTagBg)
                canvas.drawRoundRect(pillRect, 22f, 22f, unselectedTagBorder)
                canvas.drawText(label, pillRect.left + 15f, pillRect.bottom - 12f, unselectedText)
            }
        }

        // 2. Selected 3D Wireframe (Mode A Quick 3D or Mode B AR Multi-View)
        val sel = st.selectedTrack ?: return
        val isMultiView = sel.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3 && sel.reconstruction3D != null
        val accent = when {
            isMultiView && sel.state == MeasureState.LOCKED -> emerald
            isMultiView -> cobalt
            else -> slateIndigo
        }

        val corners = liveProjectedCorners ?: sel.cornersViewNorm
        if (corners != null && corners.size == 8) {
            val facePath = Path().apply {
                moveTo(corners[0][0] * w, corners[0][1] * h)
                lineTo(corners[1][0] * w, corners[1][1] * h)
                lineTo(corners[3][0] * w, corners[3][1] * h)
                lineTo(corners[2][0] * w, corners[2][1] * h)
                close()
            }
            faceFillPaint.color = Color.argb(26, Color.red(accent), Color.green(accent), Color.blue(accent))
            canvas.drawPath(facePath, faceFillPaint)

            wirePaint.color = accent
            for (edge in GeometrySolver3D.EDGES_12) {
                val p1 = corners[edge[0]]
                val p2 = corners[edge[1]]
                canvas.drawLine(p1[0] * w, p1[1] * h, p2[0] * w, p2[1] * h, wirePaint)
            }

            vertexOuterPaint.color = accent
            for (c in 0 until 8) {
                val px = corners[c][0] * w
                val py = corners[c][1] * h
                canvas.drawCircle(px, py, 9f, vertexOuterPaint)
                canvas.drawCircle(px, py, 4.5f, vertexInnerPaint)
            }
        }

        var minX = sel.boxViewNorm.left * w
        var minY = sel.boxViewNorm.top * h
        var maxX = sel.boxViewNorm.right * w
        var maxY = sel.boxViewNorm.bottom * h
        if (corners != null && corners.size == 8) {
            minX = corners.minOf { it[0] * w }.coerceIn(12f, w - 12f)
            maxX = corners.maxOf { it[0] * w }.coerceIn(12f, w - 12f)
            minY = corners.minOf { it[1] * h }.coerceIn(12f, h - 12f)
            maxY = corners.maxOf { it[1] * h }.coerceIn(12f, h - 12f)
        }

        val sv = sel.singleViewRecon
        val stateBadge: String
        val primaryText: String

        fun fmtWithVolKg(d: FloatArray, prefix: String = ""): String {
            val volKg = (d[0] * d[1] * d[2]) / volumetricDivisor.coerceAtLeast(100f)
            return String.format("%s%.1f×%.1f×%.1f cm · %s%.2f kg", prefix, d[0], d[1], d[2], prefix, volKg)
        }

        if (isMultiView) {
            val dims = sel.lockedDimsCm ?: sel.dimsEmaCm
            stateBadge = if (sel.state == MeasureState.LOCKED) {
                "${sel.category.uppercase()} · MEASURED (${sel.views.size} VIEWS)"
            } else {
                "${sel.category.uppercase()} · AR MULTI-VIEW (${sel.views.size}/4)"
            }
            primaryText = if (dims != null) {
                fmtWithVolKg(dims)
            } else {
                "${sel.category} · Refining metric 3D..."
            }
        } else if (sv != null) {
            when (sv.scaleSource) {
                ScaleSource.USER_REFERENCE_DIM -> {
                    stateBadge = "${sel.category.uppercase()} · REFERENCE-SCALED"
                    primaryText = fmtWithVolKg(sv.dimsCm!!)
                }
                ScaleSource.ARCORE_DEPTH_API -> {
                    stateBadge = "${sel.category.uppercase()} · DEPTH-ESTIMATED"
                    primaryText = fmtWithVolKg(sv.dimsCm!!, "~")
                }
                ScaleSource.CATEGORY_PRIOR_ESTIMATE -> {
                    stateBadge = "${sel.category.uppercase()} · CATEGORY-ESTIMATED"
                    primaryText = fmtWithVolKg(sv.dimsCm!!, "~")
                }
                else -> {
                    val ar = sv.aspectRatios
                    stateBadge = "${sel.category.uppercase()} · SCALE-UNCERTAIN (1 VIEW)"
                    primaryText = String.format("Ratio %.2f : %.2f : %.2f", ar[0], ar[1], ar[2])
                }
            }
        } else {
            stateBadge = "${sel.category.uppercase()} · INITIALIZING 3D"
            primaryText = "${sel.category} · Solving geometry..."
        }

        val cardW = max(cardDimPaint.measureText(primaryText), cardSubPaint.measureText(stateBadge)) + 44f
        val cardH = 98f
        val cx = ((minX + maxX) * 0.5f - cardW * 0.5f).coerceIn(20f, w - cardW - 20f)
        val cy = if (minY > 210f) minY - cardH - 18f else min(h - cardH - 150f, maxY + 18f)
        val cardRect = RectF(cx, cy, cx + cardW, cy + cardH)

        cardBorderPaint.color = accent
        canvas.drawRoundRect(cardRect, 24f, 24f, cardBgPaint)
        canvas.drawRoundRect(cardRect, 24f, 24f, cardBorderPaint)

        cardSubPaint.color = accent
        canvas.drawText(stateBadge, cardRect.left + 22f, cardRect.top + 36f, cardSubPaint)
        canvas.drawText(primaryText, cardRect.left + 22f, cardRect.top + 78f, cardDimPaint)
    }
}
