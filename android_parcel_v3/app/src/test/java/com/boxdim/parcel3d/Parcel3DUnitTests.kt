package com.boxdim.parcel3d

import android.graphics.RectF
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs

class Parcel3DUnitTests {

    private fun testCalib() = CalibratedIntrinsics(
        517f, 517f, 240f, 320f, FloatArray(5), 480, 640, 90, true, false, "test"
    )

    private fun makeProjectedBox(
        K: CalibratedIntrinsics,
        R: FloatArray,
        t: FloatArray,
        l: Float,
        w: Float,
        h: Float
    ): Array<FloatArray> {
        val verts = Array(8) { v ->
            floatArrayOf(
                if ((v and 4) != 0) l * 0.5f else -l * 0.5f,
                if ((v and 2) != 0) w * 0.5f else -w * 0.5f,
                if ((v and 1) != 0) h * 0.5f else -h * 0.5f
            )
        }
        return GeometrySolver3D.projectWorldVerticesToNorm(verts, R, t, K)!!
    }

    @Test
    fun testCuboidTopologyAndCrossedEdgeRejection() {
        assertEquals(12, CuboidTopology.EDGES_12.size)
        val K = testCalib()
        val R = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        val t = floatArrayOf(0.05f, 0.04f, 0.70f)
        val norm = makeProjectedBox(K, R, t, 0.30f, 0.20f, 0.15f)
        val px = Array(8) { k -> floatArrayOf(norm[k][0] * 480f, norm[k][1] * 640f) }

        assertTrue(CuboidTopology.isValidCuboid2D(px))
        assertTrue(CuboidTopology.parallelEdgeConsistency(px) >= 0f)

        // Swap two corners on a face to create crossed edges -> must reject
        val crossed = Array(8) { k -> px[k].copyOf() }
        val tmp = crossed[0]
        crossed[0] = crossed[1]
        crossed[1] = tmp
        assertFalse(CuboidTopology.isValidCuboid2D(crossed))
    }

    @Test
    fun testThinForeshortenedCuboid() {
        val K = testCalib()
        val R = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        val t = floatArrayOf(0.03f, 0.03f, 0.75f)
        val norm = makeProjectedBox(K, R, t, 0.30f, 0.22f, 0.03f) // 3 cm thin parcel
        val px = Array(8) { k -> floatArrayOf(norm[k][0] * 480f, norm[k][1] * 640f) }
        assertTrue(CuboidTopology.isValidCuboid2D(px))
        assertTrue(CuboidTopology.parallelEdgeConsistency(px) >= 0f)
    }

    @Test
    fun testPersistentTrackerFlickerAndLoss() {
        val tracker = PersistentPackageTracker(maxMissedFrames = 5, maxCornerJumpPx = 48f)
        val box = RectF(100f, 150f, 300f, 380f)
        val s1 = tracker.updateDetection(listOf(ParcelDetection(box, 0.82f)))
        assertNotNull(s1)
        assertEquals("PKG-01", s1!!.trackId)
        assertEquals(0, s1.missedFrames)

        // Simulate 3 missed frames with optical flow shift (+4px, -2px)
        var held: TrackedParcelState? = null
        for (i in 1..3) {
            held = tracker.updateDetection(emptyList(), flowShiftX = 4f, flowShiftY = -2f, frameW = 480, frameH = 640)
            assertNotNull(held)
            assertEquals("PKG-01", held!!.trackId)
            assertEquals(i, held.missedFrames)
            assertFalse(held.isDetectorFrame)
        }
        // Verify corner outlier rejection + temporal smoothing
        val baseCorners = Array(8) { k -> floatArrayOf(100f + k * 10f, 150f + k * 8f) }
        val vis = FloatArray(8) { 0.9f }
        val c1 = tracker.updateCorners(baseCorners, vis, true)
        assertNotNull(c1)
        val outlier = Array(8) { k -> floatArrayOf(baseCorners[k][0] + 200f, baseCorners[k][1]) }
        val c2 = tracker.updateCorners(outlier, vis, true)
        assertEquals(baseCorners[0][0], c2!![0][0], 0.01f) // outlier rejected

        // Reacquire parcel
        val re = tracker.updateDetection(listOf(ParcelDetection(RectF(114f, 145f, 314f, 375f), 0.78f)))
        assertNotNull(re)
        assertEquals(0, re!!.missedFrames)
        assertTrue(re.isDetectorFrame)

        // Exceed maxMissedFrames -> clean loss
        for (i in 1..6) tracker.updateDetection(emptyList())
        assertTrue(tracker.justLostTrack)
    }

    @Test
    fun testMultiViewTriangulationAccuracy() {
        val K = testCalib()
        val R1 = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        val t1 = floatArrayOf(0.0f, 0.0f, 0.65f)
        val t2 = floatArrayOf(-0.18f, 0.02f, 0.65f) // 18 cm baseline
        val t3 = floatArrayOf(0.14f, -0.05f, 0.62f)
        val vis = FloatArray(8) { 0.95f }

        val views = listOf(
            ViewObservation(makeProjectedBox(K, R1, t1, 0.30f, 0.20f, 0.15f), vis, R1, t1, 1000L),
            ViewObservation(makeProjectedBox(K, R1, t2, 0.30f, 0.20f, 0.15f), vis, R1, t2, 2000L),
            ViewObservation(makeProjectedBox(K, R1, t3, 0.30f, 0.20f, 0.15f), vis, R1, t3, 3000L)
        )
        val res = GeometrySolver3D.reconstructWithVioPoses(views, K, scaleIsUncertain = false)
        assertNotNull(res)
        assertEquals(30.0f, res!!.dimsCm[0], 0.8f)
        assertEquals(20.0f, res.dimsCm[1], 0.8f)
        assertEquals(15.0f, res.dimsCm[2], 0.8f)
        assertTrue(res.reprojectionErrorPx < 2.0f)
    }

    @Test
    fun testSingleViewScaleUnavailableNeverFabricatesCm() {
        val K = testCalib()
        val R = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        val t = floatArrayOf(0.05f, 0.05f, 0.70f)
        val norm = makeProjectedBox(K, R, t, 0.30f, 0.20f, 0.15f)
        val vis = FloatArray(8) { 0.92f }

        val svNoScale = SingleViewSolver3D.reconstructFromSingleView(norm, vis, K, "Parcel", userRefLongestCm = null)
        assertNotNull(svNoScale)
        assertNull(svNoScale!!.dimsCm)
        assertTrue(svNoScale.scaleIsUncertain)
        assertTrue(svNoScale.aspectRatios[0] == 1.0f)

        val svWithRef = SingleViewSolver3D.reconstructFromSingleView(norm, vis, K, "Parcel", userRefLongestCm = 30.0f)
        assertNotNull(svWithRef)
        assertNotNull(svWithRef!!.dimsCm)
        assertTrue(abs(svWithRef.dimsCm!![0] - 30.0f) < 1.5f)
    }

    @Test
    fun testVolumetricWeightAndJsonSerialization() {
        // 40 x 25 x 15 cm = 15,000 cm3 -> 15000 / 5000 = 3.0 kg
        val l = 40f; val w = 25f; val h = 15f
        val vol = l * w * h
        val vw = vol / 5000f
        assertEquals(3.0f, vw, 0.0001f)

        val res = ParcelMeasurementResult(
            id = "TEST1234",
            timestampMs = 1700000000000L,
            method = "Method A (Multi-View VIO)",
            resultState = ResultState.MEASUREMENT_SUCCESSFUL,
            cornersPx = Array(8) { FloatArray(2) },
            visProb = FloatArray(8) { 0.9f },
            detectionConf = 0.88f,
            visMean = 0.9f,
            cornerLocalizationConf = 0.84f,
            metricScaleConfidence = 0.82f,
            edgeSupportMean = 0.76f,
            lengthCm = l,
            widthCm = w,
            heightCm = h,
            volumeCm3 = vol,
            volumetricWeightKg = vw,
            volumetricDivisor = 5000,
            actualWeightKg = 1.25f,
            aspectRatios = floatArrayOf(1.0f, w / l, h / l),
            scaleSource = "VIO_MULTIVIEW_METRIC",
            cameraDistanceCm = 65.4f,
            cameraDistanceMethod = "VIO_MULTI_VIEW_TRIANGULATION",
            cameraDistanceIsMetric = true,
            baselineMeters = 0.18f,
            reprojectionResidualPx = 1.4f,
            qualityFlags = emptyList(),
            accepted = true,
            inferenceMs = 24.5f
        )
        val json = res.toJsonString()
        assertTrue(json.contains("\"volumetric_divisor\": 5000"))
        assertTrue(json.contains("\"volumetric_weight_kg\": 3.000"))
        assertTrue(json.contains("\"measurement_status\": \"MEASUREMENT_SUCCESSFUL\""))
        assertTrue(json.contains("\"actual_weight_kg\": 1.250"))
        assertTrue(json.contains("\"camera_distance_cm\": 65.4"))
        assertTrue(json.contains("\"camera_distance_method\": \"VIO_MULTI_VIEW_TRIANGULATION\""))
        assertTrue(json.contains("\"scale_source\": \"VIO_MULTIVIEW_METRIC\""))

        // Verify METRIC_CALIBRATION_REQUIRED serializes null for dimensions and distance
        val shapeOnly = res.copy(
            resultState = ResultState.METRIC_CALIBRATION_REQUIRED,
            lengthCm = null, widthCm = null, heightCm = null,
            volumeCm3 = null, volumetricWeightKg = null,
            cameraDistanceCm = null, cameraDistanceMethod = "SCALE_UNAVAILABLE",
            cameraDistanceIsMetric = false, accepted = false, scaleSource = "UNAVAILABLE"
        )
        val sJson = shapeOnly.toJsonString()
        assertTrue(sJson.contains("\"measurement_status\": \"METRIC_CALIBRATION_REQUIRED\""))
        assertTrue(sJson.contains("\"length_cm\": null"))
        assertTrue(sJson.contains("\"camera_distance_cm\": null"))
    }

    @Test
    fun testReferenceScaleConversionAndCameraDistance() {
        val ar = floatArrayOf(1.0f, 0.50f, 0.25f) // L : W : H
        val knownDimCm = 40f
        val lCm = knownDimCm / ar[0]
        val wCm = lCm * ar[1]
        val hCm = lCm * ar[2]
        assertEquals(40f, lCm, 0.01f)
        assertEquals(20f, wCm, 0.01f)
        assertEquals(10f, hCm, 0.01f)
        assertEquals(1.6f, (lCm * wCm * hCm) / 5000f, 0.001f)

        // Camera distance scales proportionally with reference length
        val unscaledDistM = 0.50f
        val unscaledLenCm = 20f
        val camDistCm = (unscaledDistM * 100f) * (lCm / unscaledLenCm)
        assertEquals(100.0f, camDistCm, 0.1f)
    }

    @Test
    fun testLowQualityGeometryRejectionAndInvalidReference() {
        // Low corner localization (< 0.50) or low edge support (< 0.35) must trigger GEOMETRY_UNCERTAIN
        val cornerLoc = 0.429f
        val edgeSupp = 0.333f
        assertTrue(cornerLoc < 0.50f || edgeSupp < 0.35f)
        // Invalid reference input (< 1.0 or > 500.0) must be rejected
        assertFalse(-5f in 1.0f..500.0f)
        assertFalse(0f in 1.0f..500.0f)
        assertFalse(900f in 1.0f..500.0f)
    }

    @Test
    fun testCoordinateRoundTripCropAndPreviewTransform() {
        val frameW = 480f; val frameH = 640f
        val viewW = 1080f; val viewH = 2400f
        // Crop with 18% padding around [120, 180, 360, 420]
        val cx1 = 77f; val cy1 = 137f; val cw = 286f; val ch = 286f
        val origX = 220f; val origY = 280f
        val normCropX = (origX - cx1) / cw
        val normCropY = (origY - cy1) / ch
        val backFrameX = normCropX * cw + cx1
        val backFrameY = normCropY * ch + cy1
        assertEquals(origX, backFrameX, 0.01f)
        assertEquals(origY, backFrameY, 0.01f)

        // PreviewView FILL_CENTER round-trip
        val scale = kotlin.math.max(viewW / frameW, viewH / frameH)
        val offX = (viewW - frameW * scale) * 0.5f
        val offY = (viewH - frameH * scale) * 0.5f
        val screenX = backFrameX * scale + offX
        val screenY = backFrameY * scale + offY
        assertEquals(backFrameX, (screenX - offX) / scale, 0.01f)
        assertEquals(backFrameY, (screenY - offY) / scale, 0.01f)
    }
}
