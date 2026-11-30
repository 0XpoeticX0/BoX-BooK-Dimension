package com.boxdim.parcel3d

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.*

data class ViewObservation(
    val cornersNorm: Array<FloatArray>,  // [8][2] full-frame normalized (from Session 6 Spatial DSNT)
    val visProbs: FloatArray,            // [8]
    val rotMat: FloatArray,              // [9] R_cw (Camera from World)
    val transVec: FloatArray? = null,    // [3] t_cw from VIO (meters)
    val timestampNs: Long = 0L
)

data class ReconstructionResult3D(
    val dimsCm: FloatArray,                 // sorted [L, W, H] in cm
    val vertices3dMeters: Array<FloatArray>,// [8][3] fitted rigid cuboid vertices in world space
    val center3dMeters: FloatArray,         // [3] world centroid
    val reprojectionErrorPx: Float,         // multi-view 2D RMSE in pixels
    val scaleIsUncertain: Boolean = true
)

/**
 * Native Kotlin multi-view 3D reconstruction & rigid-cuboid optimizer
 * matching Candidate 3 (`min_views = 2`, confidence-weighted DLT triangulation +
 * Gram-Schmidt orthogonal rigid-cuboid fitting preserving Objectron 8-corner topology).
 * Uses synchronized VIO poses (K, R_cw, t_cw) whenever available.
 */
object GeometrySolver3D {

    val EDGES_12 = arrayOf(
        intArrayOf(0, 1), intArrayOf(1, 3), intArrayOf(3, 2), intArrayOf(2, 0),
        intArrayOf(4, 5), intArrayOf(5, 7), intArrayOf(7, 6), intArrayOf(6, 4),
        intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7)
    )

    private val UNIT_8 = arrayOf(
        doubleArrayOf(-0.5, -0.5, -0.5),
        doubleArrayOf(-0.5, -0.5,  0.5),
        doubleArrayOf(-0.5,  0.5, -0.5),
        doubleArrayOf(-0.5,  0.5,  0.5),
        doubleArrayOf( 0.5, -0.5, -0.5),
        doubleArrayOf( 0.5, -0.5,  0.5),
        doubleArrayOf( 0.5,  0.5, -0.5),
        doubleArrayOf( 0.5,  0.5,  0.5)
    )

    fun computeBlurVariance(bitmap: Bitmap): Float {
        val w = 160
        val h = max(80, (bitmap.height * w) / max(1, bitmap.width))
        val small = Bitmap.createScaledBitmap(bitmap, w, h, true)
        val px = IntArray(w * h)
        small.getPixels(px, 0, w, 0, 0, w, h)
        if (small !== bitmap) small.recycle()

        val gray = FloatArray(w * h)
        for (i in px.indices) {
            val c = px[i]
            gray[i] = 0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)
        }
        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val idx = y * w + x
                val lap = 4.0 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w]
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        val mean = sum / max(1, count)
        return (sumSq / max(1, count) - mean * mean).toFloat()
    }

    /** Stage 7: Project reconstructed world-space 8 vertices into current camera normalized coordinates. */
    fun projectWorldVerticesToNorm(
        vertsWorld: Array<FloatArray>,
        R_cw: FloatArray,
        t_cw: FloatArray,
        K: CalibratedIntrinsics
    ): Array<FloatArray>? {
        if (vertsWorld.size != 8) return null
        val out = Array(8) { FloatArray(2) }
        for (i in 0 until 8) {
            val X = vertsWorld[i][0]; val Y = vertsWorld[i][1]; val Z = vertsWorld[i][2]
            val xc = R_cw[0] * X + R_cw[1] * Y + R_cw[2] * Z + t_cw[0]
            val yc = R_cw[3] * X + R_cw[4] * Y + R_cw[5] * Z + t_cw[1]
            val zc = R_cw[6] * X + R_cw[7] * Y + R_cw[8] * Z + t_cw[2]
            if (zc <= 0.05f) return null
            out[i][0] = ((K.fx * xc / zc + K.cx) / K.imgW.toFloat()).coerceIn(-0.5f, 1.5f)
            out[i][1] = ((K.fy * yc / zc + K.cy) / K.imgH.toFloat()).coerceIn(-0.5f, 1.5f)
        }
        return out
    }

    /** Stage 6: Reconstruct rigid 3D cuboid from synchronized VIO poses P_i = K [R_cw | t_cw]. */
    fun reconstructWithVioPoses(
        views: List<ViewObservation>,
        K: CalibratedIntrinsics,
        scaleIsUncertain: Boolean
    ): ReconstructionResult3D? {
        if (views.size < 2) return null

        val projMats = Array(views.size) { DoubleArray(12) }
        val camCenters = Array(views.size) { DoubleArray(3) }
        val Kfx = K.fx.toDouble(); val Kfy = K.fy.toDouble()
        val Kcx = K.cx.toDouble(); val Kcy = K.cy.toDouble()

        for (v in views.indices) {
            val R = views[v].rotMat
            val t = views[v].transVec ?: floatArrayOf(0f, 0f, 0f)
            projMats[v][0] = Kfx * R[0] + Kcx * R[6]
            projMats[v][1] = Kfx * R[1] + Kcx * R[7]
            projMats[v][2] = Kfx * R[2] + Kcx * R[8]
            projMats[v][3] = Kfx * t[0] + Kcx * t[2]
            projMats[v][4] = Kfy * R[3] + Kcy * R[6]
            projMats[v][5] = Kfy * R[4] + Kcy * R[7]
            projMats[v][6] = Kfy * R[5] + Kcy * R[8]
            projMats[v][7] = Kfy * t[1] + Kcy * t[2]
            projMats[v][8] = R[6].toDouble(); projMats[v][9] = R[7].toDouble(); projMats[v][10] = R[8].toDouble(); projMats[v][11] = t[2].toDouble()

            camCenters[v] = doubleArrayOf(
                -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]).toDouble(),
                -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]).toDouble(),
                -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]).toDouble()
            )
        }

        var maxBase = 0.0
        for (i in camCenters.indices) {
            for (j in i + 1 until camCenters.size) {
                val b = sqrt(
                    (camCenters[i][0] - camCenters[j][0]).pow(2) +
                    (camCenters[i][1] - camCenters[j][1]).pow(2) +
                    (camCenters[i][2] - camCenters[j][2]).pow(2)
                )
                if (b > maxBase) maxBase = b
            }
        }
        if (maxBase < 0.025) return null

        // Confidence-weighted DLT triangulation for all 8 vertices in VIO world coordinates
        val pts3d = Array(8) { DoubleArray(3) }
        for (c in 0 until 8) {
            val ata = Array(4) { DoubleArray(4) }
            for (v in views.indices) {
                val u = views[v].cornersNorm[c][0].toDouble() * K.imgW
                val vv = views[v].cornersNorm[c][1].toDouble() * K.imgH
                val w = max(0.05, views[v].visProbs[c].toDouble())
                val P = projMats[v]
                val r1 = doubleArrayOf(w * (u * P[8] - P[0]), w * (u * P[9] - P[1]), w * (u * P[10] - P[2]), w * (u * P[11] - P[3]))
                val r2 = doubleArrayOf(w * (vv * P[8] - P[4]), w * (vv * P[9] - P[5]), w * (vv * P[10] - P[6]), w * (vv * P[11] - P[7]))
                for (i in 0 until 4) for (j in 0 until 4) ata[i][j] += r1[i] * r1[j] + r2[i] * r2[j]
            }
            val B = Array(3) { i -> DoubleArray(3) { j -> ata[i][j] } }
            val rhs = DoubleArray(3) { i -> -ata[i][3] }
            pts3d[c] = solve3x3(B, rhs) ?: return null
        }

        val center = DoubleArray(3)
        for (c in 0 until 8) {
            center[0] += pts3d[c][0]; center[1] += pts3d[c][1]; center[2] += pts3d[c][2]
        }
        center[0] /= 8.0; center[1] /= 8.0; center[2] /= 8.0

        val lPairs = arrayOf(intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7))
        val wPairs = arrayOf(intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(4, 6), intArrayOf(5, 7))
        val hPairs = arrayOf(intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5), intArrayOf(6, 7))

        val axX = normalize(meanVec(pts3d, lPairs))
        val rawY = meanVec(pts3d, wPairs)
        val projXY = dot(rawY, axX)
        val axY = normalize(doubleArrayOf(rawY[0] - projXY * axX[0], rawY[1] - projXY * axX[1], rawY[2] - projXY * axX[2]))
        val axZ = normalize(cross(axX, axY))

        val sx = max(0.008, medianProjSpan(pts3d, lPairs, axX))
        val sy = max(0.008, medianProjSpan(pts3d, wPairs, axY))
        val sz = max(0.008, medianProjSpan(pts3d, hPairs, axZ))

        val sortedCm = floatArrayOf((sx * 100.0).toFloat(), (sy * 100.0).toFloat(), (sz * 100.0).toFloat()).sortedArrayDescending()
        if (sortedCm[0] < 3.0f || sortedCm[0] > 180.0f || sortedCm[2] < 0.8f) return null

        val fittedVerts = Array(8) { i ->
            val u = UNIT_8[i]
            floatArrayOf(
                (center[0] + u[0] * sx * axX[0] + u[1] * sy * axY[0] + u[2] * sz * axZ[0]).toFloat(),
                (center[1] + u[0] * sx * axX[1] + u[1] * sy * axY[1] + u[2] * sz * axZ[1]).toFloat(),
                (center[2] + u[0] * sx * axX[2] + u[1] * sy * axY[2] + u[2] * sz * axZ[2]).toFloat()
            )
        }

        var sqSum = 0.0
        var nPts = 0
        for (v in views.indices) {
            val P = projMats[v]
            for (c in 0 until 8) {
                val X = fittedVerts[c][0].toDouble(); val Y = fittedVerts[c][1].toDouble(); val Z = fittedVerts[c][2].toDouble()
                val px = P[0] * X + P[1] * Y + P[2] * Z + P[3]
                val py = P[4] * X + P[5] * Y + P[6] * Z + P[7]
                val pw = P[8] * X + P[9] * Y + P[10] * Z + P[11]
                if (abs(pw) > 1e-6) {
                    val du = (px / pw) - views[v].cornersNorm[c][0].toDouble() * K.imgW
                    val dv = (py / pw) - views[v].cornersNorm[c][1].toDouble() * K.imgH
                    sqSum += du * du + dv * dv
                    nPts++
                }
            }
        }
        val rmsePx = sqrt(sqSum / max(1, nPts)).toFloat()

        return ReconstructionResult3D(
            dimsCm = sortedCm,
            vertices3dMeters = fittedVerts,
            center3dMeters = floatArrayOf(center[0].toFloat(), center[1].toFloat(), center[2].toFloat()),
            reprojectionErrorPx = rmsePx,
            scaleIsUncertain = scaleIsUncertain
        )
    }

    private fun meanVec(pts: Array<DoubleArray>, pairs: Array<IntArray>): DoubleArray {
        val out = doubleArrayOf(0.0, 0.0, 0.0)
        for (p in pairs) {
            out[0] += pts[p[1]][0] - pts[p[0]][0]
            out[1] += pts[p[1]][1] - pts[p[0]][1]
            out[2] += pts[p[1]][2] - pts[p[0]][2]
        }
        out[0] /= pairs.size; out[1] /= pairs.size; out[2] /= pairs.size
        return out
    }

    private fun medianProjSpan(pts: Array<DoubleArray>, pairs: Array<IntArray>, axis: DoubleArray): Double {
        val spans = pairs.map { p ->
            abs(
                (pts[p[1]][0] - pts[p[0]][0]) * axis[0] +
                (pts[p[1]][1] - pts[p[0]][1]) * axis[1] +
                (pts[p[1]][2] - pts[p[0]][2]) * axis[2]
            )
        }.sorted()
        return 0.5 * (spans[1] + spans[2])
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    private fun cross(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    )

    private fun normalize(v: DoubleArray): DoubleArray {
        val n = sqrt(dot(v, v))
        return if (n > 1e-8) doubleArrayOf(v[0] / n, v[1] / n, v[2] / n) else doubleArrayOf(1.0, 0.0, 0.0)
    }

    private fun solve3x3(A: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        val M = Array(3) { i -> doubleArrayOf(A[i][0], A[i][1], A[i][2], b[i]) }
        for (i in 0 until 3) {
            M[i][i] += 1e-6
            var piv = i
            for (r in i + 1 until 3) if (abs(M[r][i]) > abs(M[piv][i])) piv = r
            val tmp = M[i]; M[i] = M[piv]; M[piv] = tmp
            if (abs(M[i][i]) < 1e-9) return null
            val div = M[i][i]
            for (c in i until 4) M[i][c] /= div
            for (r in 0 until 3) {
                if (r == i) continue
                val f = M[r][i]
                for (c in i until 4) M[r][c] -= f * M[i][c]
            }
        }
        return doubleArrayOf(M[0][3], M[1][3], M[2][3])
    }
}

