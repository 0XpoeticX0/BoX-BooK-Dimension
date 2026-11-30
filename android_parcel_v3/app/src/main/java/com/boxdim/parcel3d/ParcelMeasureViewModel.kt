package com.boxdim.parcel3d

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.util.UUID
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

enum class AppScreen {
    HOME,
    METHOD_A_MULTIVIEW,
    METHOD_B_SINGLEVIEW,
    RESULTS_3D,
    CALIBRATION,
    HISTORY,
    SETTINGS_ABOUT
}

data class LiveOverlayState(
    val frameWidth: Int = 480,
    val frameHeight: Int = 640,
    val rotationDeg: Int = 0,
    val trackId: String? = null,
    val trackMissedFrames: Int = 0,
    val detectionBox: RectF? = null,
    val detectionConf: Float = 0f,
    val cropRect: Rect? = null,
    val cornersPx: Array<FloatArray>? = null,
    val rawCornersPx: Array<FloatArray>? = null,
    val visProb: FloatArray? = null,
    val edgeEvidence: EdgeEvidenceResult? = null,
    val topoValid: Boolean = false,
    val qualityFlags: List<QualityFlag> = emptyList(),
    val vioBaselineM: Float = 0f,
    val vioKeyframes: Int = 0,
    val vioStationary: Boolean = false,
    val vioFalseBaseline: Boolean = false,
    val vioObjectMoved: Boolean = false,
    val yoloMs: Float = 0f,
    val cornerMs: Float = 0f,
    val edgeMs: Float = 0f,
    val blurScore: Float = 0f,
    val parallelConsistency: Float = 1f,
    val rejectionReason: String? = null,
    val guidanceText: String = "Point camera at a rectangular parcel"
)

data class AppSettings(
    val detConfThresh: Float = 0.25f,
    val minCornerVis: Float = 0.35f,
    val minBlurVar: Float = 25.0f,
    val minBaselineM: Float = 0.08f,
    val volumetricDivisor: Int = 5000,
    val singleViewRefDistanceCm: Float? = null // null = scale unavailable unless user enters reference
)

class ParcelMeasureViewModel(app: Application) : AndroidViewModel(app) {
    private val ctx = app.applicationContext
    private var engine: ParcelOnnxEngine? = null
    private val historyDb = MeasurementHistoryDb(ctx)
    private val camCalib = CameraCalibration(ctx)
    private val vio = VisualInertialOdometry(maxKeyframes = 6)
    private val imuSync = ImuSynchronizer(ctx)

    private val _screen = MutableStateFlow(AppScreen.HOME)
    val screen: StateFlow<AppScreen> = _screen.asStateFlow()

    private val _live = MutableStateFlow(LiveOverlayState())
    val live: StateFlow<LiveOverlayState> = _live.asStateFlow()

    private val _lastResult = MutableStateFlow<ParcelMeasurementResult?>(null)
    val lastResult: StateFlow<ParcelMeasurementResult?> = _lastResult.asStateFlow()

    private val _history = MutableStateFlow<List<SavedMeasurement>>(emptyList())
    val history: StateFlow<List<SavedMeasurement>> = _history.asStateFlow()

    private val _calibration = MutableStateFlow<CalibratedIntrinsics?>(null)
    val calibration: StateFlow<CalibratedIntrinsics?> = _calibration.asStateFlow()

    private val _settings = MutableStateFlow(AppSettings())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private val _isPaused = MutableStateFlow(false)
    val isPaused: StateFlow<Boolean> = _isPaused.asStateFlow()

    private val _isScanningA = MutableStateFlow(false)
    val isScanningA: StateFlow<Boolean> = _isScanningA.asStateFlow()

    private val _diagnosticMode = MutableStateFlow(false)
    val diagnosticMode: StateFlow<Boolean> = _diagnosticMode.asStateFlow()

    private val _diagCropBitmap = MutableStateFlow<Bitmap?>(null)
    val diagCropBitmap: StateFlow<Bitmap?> = _diagCropBitmap.asStateFlow()

    private val _isModelReady = MutableStateFlow(false)
    val isModelReady: StateFlow<Boolean> = _isModelReady.asStateFlow()

    private val _statusBanner = MutableStateFlow<String?>(null)
    val statusBanner: StateFlow<String?> = _statusBanner.asStateFlow()

    private var prevCornersPx: Array<FloatArray>? = null
    private val tracker = PersistentPackageTracker(maxMissedFrames = 5, maxCornerJumpPx = 48f)
    private val multiViewSamples = mutableListOf<Pair<VioKeyframe, Array<FloatArray>>>()
    private var lastFrameTsNs = 0L

    init {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                engine = ParcelOnnxEngine(ctx)
                _isModelReady.value = true
                _calibration.value = camCalib.getIntrinsicsForUprightFrame(480, 640)
                _history.value = historyDb.listRecent()
            } catch (e: Exception) {
                _statusBanner.value = "Init error: ${e.message}"
            }
        }
    }

    fun navigate(to: AppScreen) {
        _screen.value = to
        if (to == AppScreen.METHOD_A_MULTIVIEW) {
            vio.reset()
            multiViewSamples.clear()
            tracker.reset()
            prevCornersPx = null
            imuSync.start()
        } else if (to == AppScreen.METHOD_B_SINGLEVIEW) {
            tracker.reset()
            prevCornersPx = null
        } else {
            tracker.reset()
            prevCornersPx = null
            imuSync.stop()
        }
        if (to == AppScreen.HISTORY) {
            viewModelScope.launch(Dispatchers.IO) { _history.value = historyDb.listRecent() }
        }
    }

    fun togglePause() {
        _isPaused.value = !_isPaused.value
    }

    fun toggleDiagnosticMode() {
        _diagnosticMode.value = !_diagnosticMode.value
    }

    fun startMethodAScan() {
        vio.reset()
        multiViewSamples.clear()
        tracker.reset()
        prevCornersPx = null
        _isScanningA.value = true
        _isPaused.value = false
    }

    fun resetScan() {
        vio.reset()
        multiViewSamples.clear()
        tracker.reset()
        prevCornersPx = null
        _isScanningA.value = false
        _live.value = LiveOverlayState()
    }

    fun updateSettings(newS: AppSettings) {
        _settings.value = newS
    }

    fun updateActualWeightKg(kg: Float?) {
        _lastResult.value = _lastResult.value?.copy(actualWeightKg = kg)
    }

    /** Continue Method A scan without resetting VIO keyframes or accumulated samples. */
    fun resumeMethodAScan() {
        _isScanningA.value = true
        _isPaused.value = false
        _screen.value = AppScreen.METHOD_A_MULTIVIEW
        imuSync.start()
    }

    /** Method B: optional scale update only if a verified physical reference is explicitly applied programmatically. */
    fun clearLastResult() {
        _lastResult.value = null
    }

    fun recalibrateCamera() {
        viewModelScope.launch(Dispatchers.IO) {
            _calibration.value = camCalib.getIntrinsicsForUprightFrame(480, 640)
            _statusBanner.value = "Camera intrinsics refreshed from Camera2 sensor."
        }
    }

    fun processCameraFrame(uprightBitmap: Bitmap, timestampNs: Long, rotationDeg: Int = 90) {
        val eng = engine ?: return
        if (_isPaused.value) return
        val s = _settings.value
        val calib = _calibration.value ?: camCalib.getIntrinsicsForUprightFrame(uprightBitmap.width, uprightBitmap.height).also {
            _calibration.value = it
        }

        // 1. Run YOLO11n parcel detection + persistent package tracking + full-frame blur
        val (dets, yoloMs) = eng.detectParcels(uprightBitmap, s.detConfThresh)
        val tracked = tracker.updateDetection(dets, 0f, 0f, uprightBitmap.width, uprightBitmap.height)
        val blurQuick = ImageEdgeEvidence.estimateFrameBlurVariance(uprightBitmap)

        // 2. Run custom VIO whenever Method A is active (starts immediately on screen open)
        var vioRes: VioFrameResult? = null
        if (_screen.value == AppScreen.METHOD_A_MULTIVIEW) {
            val imuQuery = imuSync.getSynchronizedPose(timestampNs)
            val boxNorm = tracked?.boxPx?.let { b ->
                RectF(b.left / uprightBitmap.width, b.top / uprightBitmap.height, b.right / uprightBitmap.width, b.bottom / uprightBitmap.height)
            }
            vioRes = vio.processFrame(
                uprightBitmap = uprightBitmap,
                frameTsNs = timestampNs,
                KFull = calib,
                imuPose = imuQuery,
                isBlurry = blurQuick < s.minBlurVar,
                selectedBoxNorm = boxNorm
            )
        }

        if (tracked == null) {
            prevCornersPx = null
            _diagCropBitmap.value = null
            val baselineM = computeVioBaselineMeters()
            val lostFlags = if (tracker.justLostTrack) listOf(QualityFlag.OBJECT_LOST) else emptyList()
            val lostMsg = if (tracker.justLostTrack) "Object lost — point camera back at parcel" else "No rectangular parcel detected"
            Log.i(
                "Parcel3D_Diag",
                "NO_DET ts=${timestampNs / 1_000_000}ms rot=$rotationDeg frame=${uprightBitmap.width}x${uprightBitmap.height} " +
                    "maxRawYolo=${"%.3f".format(eng.lastMaxRawYoloConf)} blur=${"%.1f".format(blurQuick)} " +
                    "yoloMs=${"%.1f".format(yoloMs)} vioKF=${vio.keyframes.size} base=${"%.3f".format(baselineM)}m lost=${tracker.justLostTrack}"
            )
            _live.value = LiveOverlayState(
                frameWidth = uprightBitmap.width,
                frameHeight = uprightBitmap.height,
                rotationDeg = rotationDeg,
                qualityFlags = lostFlags,
                yoloMs = yoloMs,
                blurScore = blurQuick,
                vioBaselineM = baselineM,
                vioKeyframes = vio.keyframes.size,
                vioStationary = vioRes?.isStationaryZupt ?: false,
                guidanceText = lostMsg
            )
            return
        }

        // 3. Run V1 8-corner geometry + Sobel local corner refinement + persistent temporal stabilization
        val diagOn = _diagnosticMode.value
        val pred = eng.predictCorners(uprightBitmap, tracked.boxPx, keepCropBitmap = diagOn)
        pred.cropBitmap224?.let { _diagCropBitmap.value = it }
        val refined = ImageEdgeEvidence.refineCornersWithEdges(uprightBitmap, pred.cornersPx, pred.visProb, radiusPx = 8)
        val topoRaw = CuboidTopology.isValidCuboid2D(refined)
        val stabilized = tracker.updateCorners(refined, pred.visProb, topoRaw) ?: refined
        val topoOk = CuboidTopology.isValidCuboid2D(stabilized)
        if (topoOk) prevCornersPx = stabilized

        // 4. Image-based Edge Evidence (Sobel directional gradient along all 12 edges)
        val edgeEvid = ImageEdgeEvidence.evaluate(uprightBitmap, stabilized, pred.visProb)

        // 5. Evaluate quality gates
        val flags = mutableListOf<QualityFlag>()
        val blurVar = blurQuick
        val parCons = CuboidTopology.parallelEdgeConsistency(stabilized)
        if (blurVar < s.minBlurVar) flags.add(QualityFlag.BLUR)
        if (tracked.confidence < s.detConfThresh) flags.add(QualityFlag.LOW_DETECTION_CONFIDENCE)
        if (tracked.boxPx.left <= 4f || tracked.boxPx.top <= 4f ||
            tracked.boxPx.right >= uprightBitmap.width - 4f || tracked.boxPx.bottom >= uprightBitmap.height - 4f
        ) flags.add(QualityFlag.TRUNCATED_OBJECT)
        if (pred.visMean < s.minCornerVis) flags.add(QualityFlag.LOW_CORNER_CONFIDENCE)
        if (!topoOk) flags.add(QualityFlag.INVALID_CUBOID)
        if (vioRes?.falseBaselineRejected == true || vioRes?.objectMovedIndependently == true) {
            flags.add(QualityFlag.VIO_FAILURE)
        }

        val baselineM = computeVioBaselineMeters()
        val rawStr = (0 until 8).joinToString(" ") { k ->
            "R$k=(${"%.0f".format(pred.cornersPx[k][0])},${"%.0f".format(pred.cornersPx[k][1])}:v=${"%.2f".format(pred.visProb[k])})"
        }
        val stabStr = (0 until 8).joinToString(" ") { k ->
            "C$k=(${"%.0f".format(stabilized[k][0])},${"%.0f".format(stabilized[k][1])})"
        }
        Log.i(
            "Parcel3D_Diag",
            "TRACK=${tracked.trackId} miss=${tracked.missedFrames} ts=${timestampNs / 1_000_000}ms rot=$rotationDeg " +
                "frame=${uprightBitmap.width}x${uprightBitmap.height} yolo=${"%.2f".format(tracked.confidence)} " +
                "maxRaw=${"%.3f".format(eng.lastMaxRawYoloConf)} box=${tracked.boxPx.toShortString()} " +
                "crop=${pred.cropRect.toShortString()} topo=$topoOk par=${"%.2f".format(parCons)} edgeSupp=${"%.2f".format(edgeEvid.meanVisibleSupport)} " +
                "blur=${"%.1f".format(blurVar)} vioKF=${vio.keyframes.size} base=${"%.3f".format(baselineM)}m " +
                "lat=(Y:${"%.1f".format(yoloMs)},V1:${"%.1f".format(pred.latencyMs)},E:${"%.1f".format(edgeEvid.latencyMs)})ms " +
                "$rawStr | $stabStr"
        )

        if (_screen.value == AppScreen.METHOD_A_MULTIVIEW && vioRes != null) {
            if (vioRes.keyframeAccepted && topoOk && flags.none { it.isHardRejection }) {
                vio.keyframes.lastOrNull()?.let { kf ->
                    multiViewSamples.add(kf to stabilized)
                }
            }
        }

        val rejReason = if (!topoOk) "Crossed or inverted cuboid edges rejected" else flags.firstOrNull { it.isHardRejection }?.name
        val guidance = when {
            flags.contains(QualityFlag.INVALID_CUBOID) -> "Adjust angle — crossed or distorted cuboid rejected"
            flags.contains(QualityFlag.BLUR) -> "Hold steady — image blur too high"
            flags.contains(QualityFlag.TRUNCATED_OBJECT) -> "Step back — parcel clipped at frame edge"
            flags.contains(QualityFlag.VIO_FAILURE) -> "VIO reset — move camera smoothly without moving parcel"
            _screen.value == AppScreen.METHOD_A_MULTIVIEW && baselineM < s.minBaselineM ->
                "Move slowly around parcel (${"%.1f".format(baselineM * 100f)} / ${"%.0f".format(s.minBaselineM * 100f)} cm)"
            else -> "Ready • Corner conf ${"%.0f".format(pred.visMean * 100f)}% • Edge evid ${"%.0f".format(edgeEvid.meanVisibleSupport * 100f)}%"
        }

        _live.value = LiveOverlayState(
            frameWidth = uprightBitmap.width,
            frameHeight = uprightBitmap.height,
            rotationDeg = rotationDeg,
            trackId = tracked.trackId,
            trackMissedFrames = tracked.missedFrames,
            detectionBox = tracked.boxPx,
            detectionConf = tracked.confidence,
            cropRect = pred.cropRect,
            cornersPx = if (topoOk) stabilized else null,
            rawCornersPx = pred.cornersPx,
            visProb = pred.visProb,
            edgeEvidence = edgeEvid,
            topoValid = topoOk,
            qualityFlags = flags,
            vioBaselineM = baselineM,
            vioKeyframes = vio.keyframes.size,
            vioStationary = vioRes?.isStationaryZupt ?: false,
            vioFalseBaseline = vioRes?.falseBaselineRejected ?: false,
            vioObjectMoved = vioRes?.objectMovedIndependently ?: false,
            yoloMs = yoloMs,
            cornerMs = pred.latencyMs,
            edgeMs = edgeEvid.latencyMs,
            blurScore = blurVar,
            parallelConsistency = parCons,
            rejectionReason = rejReason,
            guidanceText = guidance
        )
        lastFrameTsNs = timestampNs
    }

    fun captureMeasurement(isMethodA: Boolean) {
        val st = _live.value
        val s = _settings.value
        val calib = _calibration.value
        val corners = st.cornersPx ?: Array(8) { FloatArray(2) }
        val visArr = st.visProb ?: FloatArray(8)
        val flags = st.qualityFlags.toMutableList()
        val baselineM = if (isMethodA) st.vioBaselineM else 0f

        var lenCm: Float? = null
        var widCm: Float? = null
        var hgtCm: Float? = null
        var residualPx = 0f
        var aspectRatios: FloatArray? = null
        var vertices3d: Array<FloatArray>? = null
        var scaleSource = "UNAVAILABLE"
        var camDistCm: Float? = null
        var camDistMethod = "SCALE_UNAVAILABLE"
        var camDistIsMetric = false
        var unscaledCenterDistM: Float? = null
        var unscaledLengthCm: Float? = null

        val fw = st.frameWidth.coerceAtLeast(1).toFloat()
        val fh = st.frameHeight.coerceAtLeast(1).toFloat()

        if (isMethodA) {
            if (st.vioFalseBaseline || st.vioObjectMoved) {
                flags.add(QualityFlag.VIO_FAILURE)
                flags.add(QualityFlag.SCALE_UNAVAILABLE)
            } else if (baselineM < s.minBaselineM || vio.keyframes.size < 2 || multiViewSamples.size < 2) {
                if (!flags.contains(QualityFlag.LOW_BASELINE)) flags.add(QualityFlag.LOW_BASELINE)
                flags.add(QualityFlag.SCALE_UNAVAILABLE)
            } else if (st.topoValid && calib != null) {
                val views = multiViewSamples.map { (kf, cPx) ->
                    val norm = Array(8) { k -> floatArrayOf(cPx[k][0] / fw, cPx[k][1] / fh) }
                    ViewObservation(norm, visArr, kf.rotCamFromWorld, kf.transCamMeters, kf.timestampNs)
                }
                val recon = GeometrySolver3D.reconstructWithVioPoses(views, calib, scaleIsUncertain = false)
                if (recon != null) {
                    lenCm = recon.dimsCm[0]
                    widCm = recon.dimsCm[1]
                    hgtCm = recon.dimsCm[2]
                    residualPx = recon.reprojectionErrorPx
                    vertices3d = recon.vertices3dMeters
                    scaleSource = if (recon.scaleIsUncertain) "VIO_MULTIVIEW_UNCERTAIN" else "VIO_MULTIVIEW_METRIC"
                    aspectRatios = floatArrayOf(1f, widCm / max(1f, lenCm), hgtCm / max(1f, lenCm))
                    val lastObs = views.last()
                    val tCw = lastObs.transVec
                    if (tCw != null) {
                        val R = lastObs.rotMat
                        val c = recon.center3dMeters
                        val px = R[0] * c[0] + R[1] * c[1] + R[2] * c[2] + tCw[0]
                        val py = R[3] * c[0] + R[4] * c[1] + R[5] * c[2] + tCw[1]
                        val pz = R[6] * c[0] + R[7] * c[1] + R[8] * c[2] + tCw[2]
                        camDistCm = kotlin.math.sqrt(px * px + py * py + pz * pz) * 100f
                        camDistMethod = "VIO_MULTI_VIEW_TRIANGULATION"
                        camDistIsMetric = !recon.scaleIsUncertain
                    }
                    if (residualPx > 14f) flags.add(QualityFlag.HIGH_REPROJECTION_ERROR)
                } else {
                    flags.add(QualityFlag.VIO_FAILURE)
                    flags.add(QualityFlag.SCALE_UNAVAILABLE)
                }
            } else {
                flags.add(QualityFlag.SCALE_UNAVAILABLE)
            }
        } else {
            val norm = Array(8) { k -> floatArrayOf(corners[k][0] / fw, corners[k][1] / fh) }
            val sv = if (calib != null && st.topoValid) {
                SingleViewSolver3D.reconstructFromSingleView(
                    cornersNorm = norm,
                    visProbs = visArr,
                    K = calib,
                    category = "Parcel",
                    userRefLongestCm = s.singleViewRefDistanceCm
                )
            } else null

            if (sv != null) {
                aspectRatios = sv.aspectRatios
                vertices3d = sv.vertices3dMeters
                residualPx = sv.reprojectionErrorPx
                scaleSource = sv.scaleSource.name
                val c = sv.center3dMeters
                unscaledCenterDistM = kotlin.math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
                unscaledLengthCm = sv.priorRefDimsCm.getOrNull(0)
                if (sv.reprojectionErrorPx > 16f) flags.add(QualityFlag.HIGH_REPROJECTION_ERROR)
                if (sv.dimsCm != null) {
                    lenCm = sv.dimsCm[0]
                    widCm = sv.dimsCm[1]
                    hgtCm = sv.dimsCm[2]
                    if (unscaledCenterDistM != null && unscaledLengthCm != null && unscaledLengthCm > 1e-3f) {
                        camDistCm = (unscaledCenterDistM * 100f) * (lenCm / unscaledLengthCm)
                        camDistMethod = "SINGLE_VIEW_PINHOLE_REFERENCE"
                        camDistIsMetric = true
                    }
                } else {
                    flags.add(QualityFlag.SCALE_UNAVAILABLE)
                }
            } else {
                flags.add(QualityFlag.SCALE_UNAVAILABLE)
            }
        }

        val distinctFlags = flags.distinct()
        val edgeSupp = st.edgeEvidence?.meanVisibleSupport ?: 0f
        val reprojFactor = exp(-residualPx / 12f)
        val cornerLocConf = if (st.topoValid) (0.55f * edgeSupp + 0.45f * reprojFactor).coerceIn(0.05f, 0.98f) else 0f

        val hasGeometryFailure = !st.topoValid || distinctFlags.any {
            it == QualityFlag.INVALID_CUBOID || it == QualityFlag.LOW_CORNER_CONFIDENCE ||
                it == QualityFlag.BLUR || it == QualityFlag.TRUNCATED_OBJECT ||
                it == QualityFlag.HIGH_REPROJECTION_ERROR || it == QualityFlag.OBJECT_LOST
        }
        val isGeometryUncertain = !hasGeometryFailure && (cornerLocConf < 0.50f || edgeSupp < 0.35f)

        val resultState = when {
            hasGeometryFailure -> ResultState.UNSUPPORTED_GEOMETRY
            isGeometryUncertain -> ResultState.LOW_CONFIDENCE_RESCAN
            isMethodA && (baselineM < s.minBaselineM || vio.keyframes.size < 2 || multiViewSamples.size < 2) ->
                ResultState.METRIC_CALIBRATION_REQUIRED
            lenCm == null -> ResultState.METRIC_CALIBRATION_REQUIRED
            else -> ResultState.MEASUREMENT_SUCCESSFUL
        }

        val uncertainReason = if (isGeometryUncertain) {
            "Low confidence (Corner loc ${"%.0f".format(cornerLocConf * 100f)}% < 50%, Edge support ${"%.0f".format(edgeSupp * 100f)}% < 35%). Move closer or improve lighting and rescan."
        } else null

        val metricScaleConf = when {
            lenCm == null -> 0f
            isMethodA -> (min(1f, baselineM / 0.16f) * exp(-residualPx / 15f)).coerceIn(0.10f, 0.95f)
            else -> 0.72f
        }
        val accepted = resultState == ResultState.MEASUREMENT_SUCCESSFUL
        val vol = if (lenCm != null && widCm != null && hgtCm != null) lenCm * widCm * hgtCm else null
        val volWeight = vol?.let { it / s.volumetricDivisor.toFloat() }

        val result = ParcelMeasurementResult(
            id = UUID.randomUUID().toString().take(8).uppercase(),
            timestampMs = System.currentTimeMillis(),
            method = if (isMethodA) "Method A (Multi-View VIO)" else "Method B (Single-View)",
            resultState = resultState,
            cornersPx = corners,
            visProb = visArr,
            detectionConf = st.detectionConf,
            visMean = visArr.average().toFloat(),
            cornerLocalizationConf = cornerLocConf,
            metricScaleConfidence = metricScaleConf,
            edgeSupportMean = edgeSupp,
            lengthCm = lenCm,
            widthCm = widCm,
            heightCm = hgtCm,
            volumeCm3 = vol,
            volumetricWeightKg = volWeight,
            volumetricDivisor = s.volumetricDivisor,
            actualWeightKg = null,
            aspectRatios = aspectRatios,
            vertices3dMeters = vertices3d,
            scaleSource = scaleSource,
            isReferenceScaled = false,
            cameraDistanceCm = camDistCm,
            cameraDistanceMethod = camDistMethod,
            cameraDistanceIsMetric = camDistIsMetric,
            cameraDistanceConf = metricScaleConf,
            unscaledCenterDistM = unscaledCenterDistM,
            unscaledLengthCm = unscaledLengthCm,
            baselineMeters = baselineM,
            targetBaselineMeters = s.minBaselineM,
            validKeyframes = vio.keyframes.size,
            reprojectionResidualPx = residualPx,
            qualityFlags = distinctFlags,
            accepted = accepted,
            rejectionReason = uncertainReason ?: st.rejectionReason ?: distinctFlags.firstOrNull { it.isHardRejection }?.name,
            inferenceMs = st.yoloMs + st.cornerMs
        )
        _lastResult.value = result
        _isScanningA.value = false
        navigate(AppScreen.RESULTS_3D)
    }

    fun saveLastResultToHistory() {
        val r = _lastResult.value ?: return
        viewModelScope.launch(Dispatchers.IO) {
            historyDb.insert(
                category = r.method,
                lCm = r.lengthCm,
                wCm = r.widthCm,
                hCm = r.heightCm,
                volCm3 = r.volumeCm3,
                volKg = r.volumetricWeightKg,
                usableViews = if (r.method.contains("Method A")) r.validKeyframes else 1,
                state = r.resultState.name,
                scaleSource = r.scaleSource,
                cameraDistanceCm = r.cameraDistanceCm
            )
            _history.value = historyDb.listRecent()
            _statusBanner.value = "Saved ${r.id} (${r.resultState.name}) to local history."
        }
    }

    fun deleteHistoryItem(id: Long) {
        viewModelScope.launch(Dispatchers.IO) {
            historyDb.deleteById(id)
            _history.value = historyDb.listRecent()
            _statusBanner.value = "Deleted measurement #$id."
        }
    }

    fun clearAllHistory() {
        viewModelScope.launch(Dispatchers.IO) {
            historyDb.clearAll()
            _history.value = emptyList()
            _statusBanner.value = "History cleared."
        }
    }

    fun exportLastResultJson() {
        val r = _lastResult.value ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val fname = "parcel_${r.id}_${r.timestampMs}.json"
                val json = r.toJsonString()
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val cv = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, fname)
                        put(MediaStore.MediaColumns.MIME_TYPE, "application/json")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Parcel3D")
                    }
                    val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv)
                    if (uri != null) {
                        ctx.contentResolver.openOutputStream(uri)?.use { it.write(json.toByteArray()) }
                    }
                } else {
                    File(ctx.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), fname).writeText(json)
                }
                _statusBanner.value = "Exported $fname to Downloads/Parcel3D"
            } catch (e: Exception) {
                _statusBanner.value = "Export failed: ${e.message}"
            }
        }
    }

    fun clearStatusBanner() {
        _statusBanner.value = null
    }

    private fun estimateDimensionsWithDepth(corners: Array<FloatArray>, K: CalibratedIntrinsics, depthM: Float): FloatArray {
        val rawM = mutableListOf<Float>()
        for (pairs in arrayOf(CuboidTopology.L_PAIRS, CuboidTopology.W_PAIRS, CuboidTopology.H_PAIRS)) {
            var sum = 0f
            for (p in pairs) {
                val dx = ((corners[p[1]][0] - corners[p[0]][0]) / K.fx) * depthM
                val dy = ((corners[p[1]][1] - corners[p[0]][1]) / K.fy) * depthM
                sum += hypot(dx, dy)
            }
            rawM.add(sum / 4.0f)
        }
        return rawM.sortedDescending().map { it * 100f }.toFloatArray()
    }

    private fun computeVioBaselineMeters(): Float {
        if (vio.keyframes.size < 2) return 0f
        val first = vio.keyframes.first().transCamMeters
        val last = vio.keyframes.last().transCamMeters
        return hypot(hypot(last[0] - first[0], last[1] - first[1]), last[2] - first[2])
    }

    override fun onCleared() {
        imuSync.stop()
        engine?.close()
        super.onCleared()
    }
}
