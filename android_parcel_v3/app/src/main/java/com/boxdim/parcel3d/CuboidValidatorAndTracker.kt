package com.boxdim.parcel3d

import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class ResultState(val displayLabel: String) {
    MEASURING("Measuring"),
    MEASUREMENT_SUCCESSFUL("Measurement successful"),
    LOW_CONFIDENCE_RESCAN("Low confidence — rescan required"),
    METRIC_CALIBRATION_REQUIRED("Metric calibration required"),
    UNSUPPORTED_GEOMETRY("Unsupported object geometry")
}

enum class QualityFlag(val isHardRejection: Boolean) {
    TRUNCATED_OBJECT(true),
    BLUR(true),
    LOW_DETECTION_CONFIDENCE(false),
    LOW_CORNER_CONFIDENCE(true),
    INVALID_CUBOID(true),
    HIGH_REPROJECTION_ERROR(true),
    LOW_BASELINE(true),
    VIO_FAILURE(true),
    SCALE_UNAVAILABLE(false),
    OBJECT_LOST(true)
}

data class ParcelMeasurementResult(
    val id: String,
    val timestampMs: Long,
    val method: String, // "Method A (Multi-View VIO)" or "Method B (Single-View)"
    val resultState: ResultState,
    val cornersPx: Array<FloatArray>,
    val visProb: FloatArray,
    val detectionConf: Float,
    val visMean: Float,
    val cornerLocalizationConf: Float = 0f,
    val metricScaleConfidence: Float = 0f,
    val edgeSupportMean: Float = 0f,
    val lengthCm: Float?,
    val widthCm: Float?,
    val heightCm: Float?,
    val volumeCm3: Float?,
    val volumetricWeightKg: Float?,
    val volumetricDivisor: Int = 5000,
    val actualWeightKg: Float? = null,
    val aspectRatios: FloatArray? = null,
    val vertices3dMeters: Array<FloatArray>? = null,
    val scaleSource: String = "UNAVAILABLE",
    val isReferenceScaled: Boolean = false,
    val referenceDimCm: Float? = null,
    val referenceAxisLabel: String? = null,
    val cameraDistanceCm: Float? = null,
    val cameraDistanceMethod: String = "SCALE_UNAVAILABLE",
    val cameraDistanceIsMetric: Boolean = false,
    val cameraDistanceConf: Float = 0f,
    val unscaledCenterDistM: Float? = null,
    val unscaledLengthCm: Float? = null,
    val baselineMeters: Float,
    val targetBaselineMeters: Float = 0.08f,
    val validKeyframes: Int = 0,
    val reprojectionResidualPx: Float,
    val qualityFlags: List<QualityFlag>,
    val accepted: Boolean,
    val rejectionReason: String? = null,
    val inferenceMs: Float
) {
    fun toJsonString(): String {
        val flagsJson = qualityFlags.joinToString(",") { "\"${it.name}\"" }
        val ratiosJson = aspectRatios?.joinToString(",") { "%.3f".format(it) } ?: ""
        return """
            {
              "id": "$id",
              "timestamp_ms": $timestampMs,
              "measurement_method": "$method",
              "measurement_status": "${resultState.name}",
              "accepted": $accepted,
              "rejection_reason": ${rejectionReason?.let { "\"$it\"" } ?: "null"},
              "scale_source": "$scaleSource",
              "scale_confidence": ${"%.4f".format(metricScaleConfidence)},
              "is_reference_scaled": $isReferenceScaled,
              "reference_dimension_cm": ${referenceDimCm?.let { "%.2f".format(it) } ?: "null"},
              "reference_axis": ${referenceAxisLabel?.let { "\"$it\"" } ?: "null"},
              "detection_confidence": ${"%.4f".format(detectionConf)},
              "corner_visibility_mean": ${"%.4f".format(visMean)},
              "corner_confidence": ${"%.4f".format(cornerLocalizationConf)},
              "edge_support": ${"%.4f".format(edgeSupportMean)},
              "length_cm": ${lengthCm?.let { "%.2f".format(it) } ?: "null"},
              "width_cm": ${widthCm?.let { "%.2f".format(it) } ?: "null"},
              "height_cm": ${heightCm?.let { "%.2f".format(it) } ?: "null"},
              "aspect_ratios": [$ratiosJson],
              "volume_cm3": ${volumeCm3?.let { "%.1f".format(it) } ?: "null"},
              "volumetric_divisor": $volumetricDivisor,
              "volumetric_weight_kg": ${volumetricWeightKg?.let { "%.3f".format(it) } ?: "null"},
              "actual_weight_kg": ${actualWeightKg?.let { "%.3f".format(it) } ?: "null"},
              "camera_distance_cm": ${cameraDistanceCm?.let { "%.1f".format(it) } ?: "null"},
              "camera_distance_method": "$cameraDistanceMethod",
              "camera_distance_is_metric": $cameraDistanceIsMetric,
              "baseline_m": ${"%.4f".format(baselineMeters)},
              "target_baseline_m": ${"%.4f".format(targetBaselineMeters)},
              "valid_keyframes": $validKeyframes,
              "reprojection_error_px": ${"%.2f".format(reprojectionResidualPx)},
              "quality_flags": [$flagsJson]
            }
        """.trimIndent()
    }
}

object CuboidTopology {
    val EDGES_12 = arrayOf(
        intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7),
        intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(4, 6), intArrayOf(5, 7),
        intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5), intArrayOf(6, 7)
    )
    val L_PAIRS = arrayOf(intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7))
    val W_PAIRS = arrayOf(intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(4, 6), intArrayOf(5, 7))
    val H_PAIRS = arrayOf(intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5), intArrayOf(6, 7))
    val FACES = arrayOf(
        intArrayOf(0, 1, 3, 2), intArrayOf(4, 5, 7, 6), intArrayOf(0, 1, 5, 4),
        intArrayOf(2, 3, 7, 6), intArrayOf(0, 2, 6, 4), intArrayOf(1, 3, 7, 5)
    )

    // 24 proper SO(3) cuboid corner-index permutations for temporal identity stabilization
    val SYMMETRY_PERMS_24: Array<IntArray> by lazy { buildPerms24() }

    private fun buildPerms24(): Array<IntArray> {
        val verts = Array(8) { v ->
            intArrayOf(if ((v and 4) != 0) 1 else -1, if ((v and 2) != 0) 1 else -1, if ((v and 1) != 0) 1 else -1)
        }
        fun findIdx(c: IntArray): Int = verts.indexOfFirst { it[0] == c[0] && it[1] == c[1] && it[2] == c[2] }
        val perms = mutableListOf<IntArray>()
        val axisOrders = arrayOf(
            intArrayOf(0, 1, 2), intArrayOf(0, 2, 1), intArrayOf(1, 0, 2),
            intArrayOf(1, 2, 0), intArrayOf(2, 0, 1), intArrayOf(2, 1, 0)
        )
        for (ao in axisOrders) {
            for (s0 in intArrayOf(-1, 1)) for (s1 in intArrayOf(-1, 1)) for (s2 in intArrayOf(-1, 1)) {
                val r = Array(3) { IntArray(3) }
                r[0][ao[0]] = s0; r[1][ao[1]] = s1; r[2][ao[2]] = s2
                val det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
                    r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
                    r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
                if (det != 1) continue
                val p = IntArray(8) { v ->
                    val nv = intArrayOf(
                        r[0][0] * verts[v][0] + r[0][1] * verts[v][1] + r[0][2] * verts[v][2],
                        r[1][0] * verts[v][0] + r[1][1] * verts[v][1] + r[1][2] * verts[v][2],
                        r[2][0] * verts[v][0] + r[2][1] * verts[v][1] + r[2][2] * verts[v][2]
                    )
                    findIdx(nv)
                }
                perms.add(p)
            }
        }
        return perms.toTypedArray()
    }

    private fun segIntersect(p1: FloatArray, p2: FloatArray, p3: FloatArray, p4: FloatArray): Boolean {
        fun ccw(a: FloatArray, b: FloatArray, c: FloatArray) =
            (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
        return ccw(p1, p3, p4) != ccw(p2, p3, p4) && ccw(p1, p2, p3) != ccw(p1, p2, p4)
    }

    fun isValidCuboid2D(corners: Array<FloatArray>): Boolean {
        if (corners.size != 8) return false
        for (c in corners) if (!c[0].isFinite() || !c[1].isFinite()) return false
        for (f in FACES) {
            if (segIntersect(corners[f[0]], corners[f[1]], corners[f[2]], corners[f[3]]) ||
                segIntersect(corners[f[1]], corners[f[2]], corners[f[3]], corners[f[0]])
            ) return false
        }
        // Require at least 2 of the 3 cuboid axes to have non-degenerate (>4px) edges (handles thin/foreshortened faces)
        var nonDegenerateAxes = 0
        for (pairs in arrayOf(L_PAIRS, W_PAIRS, H_PAIRS)) {
            var sumLen = 0f
            for (i in 0 until 4) {
                val vx = corners[pairs[i][1]][0] - corners[pairs[i][0]][0]
                val vy = corners[pairs[i][1]][1] - corners[pairs[i][0]][1]
                sumLen += hypot(vx, vy)
            }
            if (sumLen / 4f >= 4f) nonDegenerateAxes++
        }
        return nonDegenerateAxes >= 2
    }

    /** Returns minimum cosine alignment [0..1] across the 3 parallel edge groups (L, W, H). */
    fun parallelEdgeConsistency(corners: Array<FloatArray>): Float {
        if (corners.size != 8) return 0f
        var minAlign = 1f
        for (pairs in arrayOf(L_PAIRS, W_PAIRS, H_PAIRS)) {
            var mx = 0f; var my = 0f
            val dx = FloatArray(4); val dy = FloatArray(4)
            for (i in 0 until 4) {
                val vx = corners[pairs[i][1]][0] - corners[pairs[i][0]][0]
                val vy = corners[pairs[i][1]][1] - corners[pairs[i][0]][1]
                val n = hypot(vx, vy)
                if (n < 1f) return 0f
                dx[i] = vx / n; dy[i] = vy / n
                mx += dx[i]; my += dy[i]
            }
            val mn = hypot(mx, my)
            if (mn < 1e-4f) return 0f
            val ux = mx / mn; val uy = my / mn
            for (i in 0 until 4) {
                val align = dx[i] * ux + dy[i] * uy
                if (align < minAlign) minAlign = align
            }
        }
        return minAlign.coerceIn(0f, 1f)
    }

    fun stabilizeTemporalIdentity(curr: Array<FloatArray>, prev: Array<FloatArray>?): Array<FloatArray> {
        if (prev == null) return curr
        var bestPerm = SYMMETRY_PERMS_24[0]
        var bestCost = Float.MAX_VALUE
        for (p in SYMMETRY_PERMS_24) {
            var cost = 0f
            for (k in 0 until 8) {
                cost += hypot(curr[p[k]][0] - prev[k][0], curr[p[k]][1] - prev[k][1])
            }
            if (cost < bestCost) {
                bestCost = cost
                bestPerm = p
            }
        }
        return Array(8) { k -> curr[bestPerm[k]].copyOf() }
    }

    fun estimateBlurVariance(bmp: Bitmap, box: RectF): Float {
        val x1 = max(0, box.left.toInt())
        val y1 = max(0, box.top.toInt())
        val x2 = min(bmp.width, box.right.toInt())
        val y2 = min(bmp.height, box.bottom.toInt())
        if (x2 - x1 < 16 || y2 - y1 < 16) return 0f
        val stepX = max(1, (x2 - x1) / 48)
        val stepY = max(1, (y2 - y1) / 48)
        val vals = mutableListOf<Float>()
        var y = y1 + stepY
        while (y < y2 - stepY) {
            var x = x1 + stepX
            while (x < x2 - stepX) {
                val c = bmp.getPixel(x, y) and 0xFF
                val l = bmp.getPixel(x - stepX, y) and 0xFF
                val r = bmp.getPixel(x + stepX, y) and 0xFF
                val u = bmp.getPixel(x, y - stepY) and 0xFF
                val d = bmp.getPixel(x, y + stepY) and 0xFF
                vals.add((4 * c - l - r - u - d).toFloat())
                x += stepX
            }
            y += stepY
        }
        if (vals.isEmpty()) return 0f
        val mean = vals.average().toFloat()
        return vals.map { (it - mean) * (it - mean) }.average().toFloat()
    }
}
