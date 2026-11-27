package com.boxdim.ai

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.*

class SingleViewSolver3DTest {

    private fun rotEuler(rx: Double, ry: Double, rz: Double): Array<DoubleArray> {
        val cx = cos(rx); val sx = sin(rx)
        val cy = cos(ry); val sy = sin(ry)
        val cz = cos(rz); val sz = sin(rz)
        val rxm = arrayOf(doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, cx, -sx), doubleArrayOf(0.0, sx, cx))
        val rym = arrayOf(doubleArrayOf(cy, 0.0, sy), doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(-sy, 0.0, cy))
        val rzm = arrayOf(doubleArrayOf(cz, -sz, 0.0), doubleArrayOf(sz, cz, 0.0), doubleArrayOf(0.0, 0.0, 1.0))
        fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>) = Array(3) { r ->
            DoubleArray(3) { c -> a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] }
        }
        return mul(rzm, mul(rym, rxm))
    }

    private fun projectSyntheticCuboid(
        K: CalibratedIntrinsics,
        L: Double,
        W: Double,
        H: Double,
        R: Array<DoubleArray>,
        t: DoubleArray
    ): Array<FloatArray> {
        val unit8 = arrayOf(
            doubleArrayOf(-0.5, -0.5, -0.5), doubleArrayOf(-0.5, -0.5,  0.5),
            doubleArrayOf(-0.5,  0.5, -0.5), doubleArrayOf(-0.5,  0.5,  0.5),
            doubleArrayOf( 0.5, -0.5, -0.5), doubleArrayOf( 0.5, -0.5,  0.5),
            doubleArrayOf( 0.5,  0.5, -0.5), doubleArrayOf( 0.5,  0.5,  0.5)
        )
        return Array(8) { i ->
            val sx = unit8[i][0] * L; val sy = unit8[i][1] * W; val sz = unit8[i][2] * H
            val x = t[0] + R[0][0] * sx + R[0][1] * sy + R[0][2] * sz
            val y = t[1] + R[1][0] * sx + R[1][1] * sy + R[1][2] * sz
            val z = t[2] + R[2][0] * sx + R[2][1] * sy + R[2][2] * sz
            floatArrayOf(((K.fx * x / z + K.cx) / K.imgW).toFloat(), ((K.fy * y / z + K.cy) / K.imgH).toFloat())
        }
    }

    private fun testIntrinsics() = CalibratedIntrinsics(
        fx = 1200f, fy = 1200f, cx = 540f, cy = 1200f,
        distortion = FloatArray(5), imgW = 1080, imgH = 2400,
        sensorOrientationDeg = 90, timestampSourceRealtime = true,
        principalPointNominalFallback = false, sourceDescription = "Test"
    )

    @Test
    fun testCerealBox_SingleViewProportionsDepthReferenceAndVolumetricWeight() {
        val K = testIntrinsics()
        // Ground-truth Cereal Box: 28.0 x 20.0 x 7.0 cm -> Volume = 3920 cm³, VolWt(/5000) = 0.784 kg
        val gtL = 28.0f; val gtW = 20.0f; val gtH = 7.0f
        val gtVol = gtL * gtW * gtH
        val gtKg5000 = gtVol / 5000f

        val R = rotEuler(0.42, -0.55, 0.18)
        val t = doubleArrayOf(0.04, -0.02, 0.72)
        val cornersNorm = projectSyntheticCuboid(K, gtL / 100.0, gtW / 100.0, gtH / 100.0, R, t)
        val vis = FloatArray(8) { 0.96f }

        // 1. Uncalibrated Single-View (scale uncertain -> null metric metrics, never fabricates cm/kg)
        val resUncertain = SingleViewSolver3D.reconstructFromSingleView(cornersNorm, vis, K, "Cereal Box")!!
        assertTrue(resUncertain.scaleIsUncertain)
        assertEquals(ScaleSource.CATEGORY_PRIOR_UNCERTAIN, resUncertain.scaleSource)
        assertNull(resUncertain.dimsCm)
        assertNull(SingleViewSolver3D.computeVolumetricMetrics(resUncertain.dimsCm, 5000f))
        assertTrue("Reproj RMSE=${resUncertain.reprojectionErrorPx}", resUncertain.reprojectionErrorPx < 2.5f)
        assertEquals(1.0f, resUncertain.aspectRatios[0], 0.01f)
        assertEquals(gtW / gtL, resUncertain.aspectRatios[1], 0.06f)
        assertEquals(gtH / gtL, resUncertain.aspectRatios[2], 0.05f)

        // Check SO(3) orthogonality
        val rMat = resUncertain.rotationObj3x3
        val dot01 = rMat[0] * rMat[1] + rMat[3] * rMat[4] + rMat[6] * rMat[7]
        val dot02 = rMat[0] * rMat[2] + rMat[3] * rMat[5] + rMat[6] * rMat[8]
        val dot12 = rMat[1] * rMat[2] + rMat[4] * rMat[5] + rMat[7] * rMat[8]
        assertTrue(abs(dot01) < 1e-4f && abs(dot02) < 1e-4f && abs(dot12) < 1e-4f)

        // 2. Reference-scaled on L axis (28.0 cm) -> verify dimensions, volume error, vol-weight error & custom divisors
        val resCal = SingleViewSolver3D.applyUserReferenceLength(resUncertain, gtL)
        assertFalse(resCal.scaleIsUncertain)
        assertEquals(ScaleSource.USER_REFERENCE_DIM, resCal.scaleSource)
        val m5000 = SingleViewSolver3D.computeVolumetricMetrics(resCal.dimsCm, 5000f)!!
        assertEquals(gtL, m5000.lengthCm, 0.1f)
        assertEquals(gtW, m5000.widthCm, 1.5f)
        assertEquals(gtH, m5000.heightCm, 1.5f)
        assertTrue("Cereal volume rel err=${abs(m5000.volumeCm3 - gtVol) / gtVol}", abs(m5000.volumeCm3 - gtVol) / gtVol < 0.15f)
        assertTrue("Cereal volWt err=${abs(m5000.volWeightKg - gtKg5000)} kg", abs(m5000.volWeightKg - gtKg5000) < 0.12f)

        val m6000 = SingleViewSolver3D.computeVolumetricMetrics(resCal.dimsCm, 6000f)!!
        assertEquals(m5000.volumeCm3 / 6000f, m6000.volWeightKg, 1e-4f)

        // 3. Depth-estimated scale (ARCore Depth API distance ~0.68m front face)
        val resDepth = SingleViewSolver3D.reconstructFromSingleView(
            cornersNorm, vis, K, "Cereal Box", arDepthMeters = 0.65f
        )!!
        assertEquals(ScaleSource.ARCORE_DEPTH_API, resDepth.scaleSource)
        val mDepth = SingleViewSolver3D.computeVolumetricMetrics(resDepth.dimsCm, 5000f)!!
        assertTrue(mDepth.volumeCm3 > 1000f && mDepth.volWeightKg > 0.2f)
    }

    @Test
    fun testBook_SingleViewReferenceAndCategoryEstimateVolumetricMath() {
        val K = testIntrinsics()
        // Ground-truth Hardcover Book: 24.0 x 16.5 x 3.2 cm -> Volume = 1267.2 cm³, VolWt(/5000) = 0.2534 kg
        val gtL = 24.0f; val gtW = 16.5f; val gtH = 3.2f
        val gtVol = gtL * gtW * gtH
        val gtKg = gtVol / 5000f

        val R = rotEuler(0.65, -0.40, 0.28)
        val t = doubleArrayOf(-0.03, 0.02, 0.58)
        val cornersNorm = projectSyntheticCuboid(K, gtL / 100.0, gtW / 100.0, gtH / 100.0, R, t)
        val vis = FloatArray(8) { 0.94f }

        val resUncertain = SingleViewSolver3D.reconstructFromSingleView(cornersNorm, vis, K, "Book")!!
        assertEquals(ScaleSource.CATEGORY_PRIOR_UNCERTAIN, resUncertain.scaleSource)
        assertNull(resUncertain.dimsCm)

        // Axis W reference scaling (user knows book width = 16.5 cm)
        val resCalByWidth = SingleViewSolver3D.applyUserReferenceOnAxis(resUncertain, gtW, axisIndex = 1)
        assertEquals(ScaleSource.USER_REFERENCE_DIM, resCalByWidth.scaleSource)
        val mBook = SingleViewSolver3D.computeVolumetricMetrics(resCalByWidth.dimsCm, 5000f)!!
        assertEquals(gtL, mBook.lengthCm, 2.0f)
        assertEquals(gtW, mBook.widthCm, 0.2f)
        assertEquals(gtH, mBook.heightCm, 1.0f)
        assertTrue("Book volume rel err=${abs(mBook.volumeCm3 - gtVol) / gtVol}", abs(mBook.volumeCm3 - gtVol) / gtVol < 0.22f)
        assertTrue("Book volWt err=${abs(mBook.volWeightKg - gtKg)} kg", abs(mBook.volWeightKg - gtKg) < 0.06f)

        // Category-estimated explicit mode (retains scaleIsUncertain = true!)
        val resCatEst = SingleViewSolver3D.applyCategoryPriorEstimate(resUncertain)
        assertEquals(ScaleSource.CATEGORY_PRIOR_ESTIMATE, resCatEst.scaleSource)
        assertTrue(resCatEst.scaleIsUncertain)
        val mCat = SingleViewSolver3D.computeVolumetricMetrics(resCatEst.dimsCm, 4000f)!!
        assertEquals(22.5f, mCat.lengthCm, 0.1f)
        assertEquals(mCat.volumeCm3 / 4000f, mCat.volWeightKg, 1e-4f)
    }
}
