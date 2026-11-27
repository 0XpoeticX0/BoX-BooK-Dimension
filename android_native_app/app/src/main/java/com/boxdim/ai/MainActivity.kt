package com.boxdim.ai

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraCharacteristics
import android.os.Bundle
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog
import ai.onnxruntime.OrtEnvironment
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 100% On-Device Native Android 3D Box Measurement App (Redmi Note 12 VIO + Quick 3D Scan):
 *   - Choice 1 (Quick 3D Scan / F4): ONE camera image -> YOLO11n -> Session 6 Spatial DSNT (8 corners)
 *     -> SingleViewSolver3D (vanishing directions + SO(3) + LM) -> interactive 3D cuboid + reference-dim scale.
 *   - Choice 2 (Accurate VIO Scan): Synchronized Camera2 intrinsics + IMU SLERP/ZUPT + rotation-aware
 *     KLT/RANSAC VIO + multi-view Candidate 3 cuboid fitting + world-space 3D wireframe attachment.
 */
class MainActivity : AppCompatActivity() {

    private val TAG = "BoxDimOnDevice"

    enum class AppScanMode { QUICK_SINGLE_VIEW, ACCURATE_VIO_MULTIVIEW }

    // ---- Views ----
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: BoxOverlayView
    private lateinit var tvStatusPill: TextView
    private lateinit var btnClearSelection: TextView
    private lateinit var btnModeQuick: TextView
    private lateinit var btnModeVio: TextView
    private lateinit var btnFinishScan: Button
    private lateinit var btnQuickPhoto: Button
    private lateinit var btnFlash: ImageButton
    private lateinit var btnSwitchCam: ImageButton
    private lateinit var btnSettings: ImageButton
    private lateinit var btnHistory: ImageButton
    private lateinit var btnReset: ImageButton

    // ---- Inference ----
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val isProcessing = AtomicBoolean(false)
    private var ortEnv: OrtEnvironment? = null
    private var detector: MultiObjectDetector? = null
    private var spatialModel: SpatialCornerModel? = null

    // ---- VIO pipeline (preserved intact) ----
    private lateinit var calibration: CameraCalibration
    private lateinit var imuSync: ImuSynchronizer
    private val vio = VisualInertialOdometry(maxKeyframes = 6)
    private val tracker = PersistentTracker(minViews = 2, blurThreshold = 85f)
    private lateinit var historyDb: MeasurementHistoryDb
    private lateinit var benchLogger: VioBenchmarkLogger

    // ---- Quick 3D Scan (F4) ----
    private var quickManager: VioQuickScanManager? = null
    private val quickCaptureRequested = AtomicBoolean(false)
    @Volatile private var quickPreferredBoxAtRequest: RectF? = null
    @Volatile internal var activeScanMode: AppScanMode = AppScanMode.QUICK_SINGLE_VIEW
        private set
    @Volatile internal var activeQuickState: VioQuickScanManager.QuickScanState? = null
        private set
    @Volatile internal var activeQuickDialog: BottomSheetDialog? = null
        private set
    @Volatile internal var lastQuickJsonExported: String? = null
        private set

    // ---- Camera ----
    private var camera: androidx.camera.core.Camera? = null
    private var cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
    private var flashEnabled = false
    private var volumetricDivisor = 5000f
    @Volatile private var modelsReady = false

    private var lastFrameOutput: TrackerFrameOutput? = null

    private val camPermLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
    }

    // =================== Lifecycle ===================

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView       = findViewById(R.id.previewView)
        overlayView       = findViewById(R.id.overlayView)
        tvStatusPill      = findViewById(R.id.tvStatusPill)
        btnClearSelection = findViewById(R.id.btnClearSelection)
        btnModeQuick      = findViewById(R.id.btnModeQuick)
        btnModeVio        = findViewById(R.id.btnModeVio)
        btnFinishScan     = findViewById(R.id.btnFinishScan)
        btnQuickPhoto     = findViewById(R.id.btnQuickPhoto)
        btnFlash          = findViewById(R.id.btnFlash)
        btnSwitchCam      = findViewById(R.id.btnSwitchCam)
        btnSettings       = findViewById(R.id.btnSettings)
        btnHistory        = findViewById(R.id.btnHistory)
        btnReset          = findViewById(R.id.btnReset)

        val prefs = getSharedPreferences("boxdim_prefs", MODE_PRIVATE)
        volumetricDivisor = prefs.getFloat("divisor", 5000f)
        overlayView.volumetricDivisor = volumetricDivisor
        tracker.blurThreshold = prefs.getFloat("blur_thr", 85f)

        calibration = CameraCalibration(this)
        imuSync     = ImuSynchronizer(this)
        historyDb   = MeasurementHistoryDb(this)
        benchLogger = VioBenchmarkLogger(this)

        analysisExecutor.execute {
            try {
                val env = OrtEnvironment.getEnvironment()
                ortEnv = env
                val det = MultiObjectDetector(this, env)
                val spm = SpatialCornerModel(this, env)
                detector     = det
                spatialModel = spm
                quickManager = VioQuickScanManager(det, spm)
                modelsReady  = true
                Log.i(TAG, "On-device ONNX models loaded (2-class YOLO11n + Session 6 Spatial DSNT)")
            } catch (e: Exception) {
                Log.e(TAG, "Model load error: ${e.message}", e)
                runOnUiThread { tvStatusPill.text = "Model loading error" }
            }
        }

        overlayView.onTapNormalized = { nx, ny ->
            tracker.selectAt(nx, ny)
            vio.reset()
            imuSync.resetOdometryState()
        }

        btnModeQuick.setOnClickListener { setScanMode(AppScanMode.QUICK_SINGLE_VIEW) }
        btnModeVio.setOnClickListener   { setScanMode(AppScanMode.ACCURATE_VIO_MULTIVIEW) }

        btnClearSelection.setOnClickListener {
            tracker.deselect()
            vio.reset()
        }
        btnReset.setOnClickListener {
            replaceQuickState(null)
            tracker.reset()
            vio.reset()
            imuSync.resetOdometryState()
        }
        btnFlash.setOnClickListener     { toggleFlash() }
        btnSwitchCam.setOnClickListener { switchCamera() }
        btnSettings.setOnClickListener  { showSettingsSheet() }
        btnHistory.setOnClickListener   { showHistorySheet() }

        btnFinishScan.setOnClickListener {
            if (activeScanMode == AppScanMode.QUICK_SINGLE_VIEW) {
                requestSingleImageQuickScan()
            } else {
                showVioResultSheet()
            }
        }
        btnQuickPhoto.setOnClickListener { requestSingleImageQuickScan() }

        applyModeToggleStyling()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            camPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        imuSync.start()
    }

    override fun onPause() {
        benchLogger.flushToFile()
        imuSync.stop()
        super.onPause()
    }

    override fun onDestroy() {
        replaceQuickState(null)
        analysisExecutor.shutdown()
        super.onDestroy()
    }

    /** Invokes the full single-image Quick 3D pipeline on a provided upright Bitmap for verification. */
    @androidx.annotation.VisibleForTesting
    internal fun runQuickScanOnBitmap(
        uprightBitmap: Bitmap,
        preferredBoxNorm: RectF? = null,
        onPickerReady: ((VioQuickScanManager.QuickScanState) -> Unit)? = null
    ) {
        analysisExecutor.execute {
            val qm = quickManager ?: return@execute
            val K = calibration.getIntrinsicsForUprightFrame(
                uprightBitmap.width,
                uprightBitmap.height,
                CameraCharacteristics.LENS_FACING_BACK
            )
            val copy = uprightBitmap.copy(Bitmap.Config.ARGB_8888, false)
            val detected = qm.detectInCapturedFrame(copy, K, preferredBoxNorm)
            if (detected.errorMessage != null) {
                copy.recycle()
                runOnUiThread {
                    tvStatusPill.text = detected.errorMessage
                }
                return@execute
            }
            if (detected.selectedDetection != null) {
                val completed = qm.reconstructSelectedDetection(detected, detected.selectedDetection)
                handleQuickScanCompletedOnUi(completed)
            } else {
                runOnUiThread {
                    replaceQuickState(detected)
                    onPickerReady?.invoke(detected) ?: showQuickObjectPicker(qm, detected)
                }
            }
        }
    }

    internal fun triggerQuickReconstructForSelection(det: Detection2D) {
        val qm = quickManager ?: return
        val st = activeQuickState ?: return
        analysisExecutor.execute {
            val completed = qm.reconstructSelectedDetection(st, det)
            handleQuickScanCompletedOnUi(completed)
        }
    }

    internal fun areModelsReady(): Boolean = modelsReady

    private fun setScanMode(mode: AppScanMode) {
        activeScanMode = mode
        applyModeToggleStyling()
        lastFrameOutput?.let { renderUiState(it) }
        Log.i(TAG, "Switched scan mode -> $mode")
    }

    private fun applyModeToggleStyling() {
        val activeBg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 999f
            setColor(Color.parseColor("#22D3EE"))
        }
        if (activeScanMode == AppScanMode.QUICK_SINGLE_VIEW) {
            btnModeQuick.background = activeBg
            btnModeQuick.setTextColor(Color.parseColor("#090D16"))
            btnModeVio.background = null
            btnModeVio.setTextColor(Color.parseColor("#94A3B8"))
        } else {
            btnModeVio.background = activeBg
            btnModeVio.setTextColor(Color.parseColor("#090D16"))
            btnModeQuick.background = null
            btnModeQuick.setTextColor(Color.parseColor("#94A3B8"))
        }
    }

    // =================== Camera ===================

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                .build().also { it.surfaceProvider = previewView.surfaceProvider }
            val analyzer = ImageAnalysis.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build().also { it.setAnalyzer(analysisExecutor) { proxy -> processImageProxy(proxy) } }

            provider.unbindAll()
            camera = provider.bindToLifecycle(this, cameraSelector, preview, analyzer)
            flashEnabled = false
            btnFlash.alpha = if (camera?.cameraInfo?.hasFlashUnit() == true) 1.0f else 0.35f
        }, ContextCompat.getMainExecutor(this))
    }

    // =================== Frame Analysis (VIO + Single-Frame Capture) ===================

    private fun processImageProxy(proxy: ImageProxy) {
        if (!modelsReady || !isProcessing.compareAndSet(false, true)) {
            proxy.close()
            return
        }
        try {
            val det = detector ?: return
            val spm = spatialModel ?: return
            val frameTsNs = proxy.imageInfo.timestamp
            val imuPose   = imuSync.getSynchronizedPose(frameTsNs)

            val rawBitmap = proxy.toBitmap()
            val rotDeg    = proxy.imageInfo.rotationDegrees
            val upright = if (rotDeg != 0) {
                val m = Matrix().apply { postRotate(rotDeg.toFloat()) }
                Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, m, true).also {
                    rawBitmap.recycle()
                }
            } else rawBitmap

            val lens = if (cameraSelector == CameraSelector.DEFAULT_BACK_CAMERA)
                CameraCharacteristics.LENS_FACING_BACK else CameraCharacteristics.LENS_FACING_FRONT

            val K = calibration.getIntrinsicsForUprightFrame(upright.width, upright.height, lens)

            // If user tapped "Capture Quick 3D", process THIS EXACT upright Camera2-calibrated frame!
            if (quickCaptureRequested.compareAndSet(true, false)) {
                val qm = quickManager
                if (qm != null) {
                    val capturedCopy = upright.copy(Bitmap.Config.ARGB_8888, false)
                    val prefBox = quickPreferredBoxAtRequest?.let { RectF(it) }
                    val detectedState = qm.detectInCapturedFrame(capturedCopy, K, prefBox)
                    if (detectedState.errorMessage != null) {
                        capturedCopy.recycle()
                        runOnUiThread {
                            btnFinishScan.isEnabled = true
                            btnQuickPhoto.isEnabled = true
                            tvStatusPill.text = detectedState.errorMessage
                            Toast.makeText(this, detectedState.errorMessage, Toast.LENGTH_LONG).show()
                        }
                    } else if (detectedState.selectedDetection != null) {
                        val completed = qm.reconstructSelectedDetection(detectedState, detectedState.selectedDetection)
                        handleQuickScanCompletedOnUi(completed)
                    } else {
                        // Multiple objects detected and user didn't pre-tap one: show picker on captured frame
                        runOnUiThread {
                            btnFinishScan.isEnabled = true
                            btnQuickPhoto.isEnabled = true
                            replaceQuickState(detectedState)
                            showQuickObjectPicker(qm, detectedState)
                        }
                    }
                }
            }

            // Continue live multi-object detection & VIO tracking seamlessly
            val blurVar  = GeometrySolver3D.computeBlurVariance(upright)
            val isBlurry = blurVar < tracker.blurThreshold

            val vioRes  = vio.processFrame(upright, frameTsNs, K, imuPose, isBlurry, tracker.getSelectedBoxNorm())
            val detects = det.detect(upright)
            val output  = tracker.update(upright, frameTsNs, detects, spm, K, vioRes)
            benchLogger.logFrame(vioRes, output.selectedTrack?.reconstruction3D, output.worldProjJitterPx)

            val iw = upright.width
            val ih = upright.height
            upright.recycle()
            lastFrameOutput = output

            runOnUiThread {
                overlayView.imageWidth  = iw
                overlayView.imageHeight = ih
                renderUiState(output)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis note: ${e.message}", e)
        } finally {
            isProcessing.set(false)
            proxy.close()
        }
    }

    // =================== UI State ===================

    private fun renderUiState(out: TrackerFrameOutput) {
        overlayView.frameOutput = out
        val sel = out.selectedTrack

        if (activeScanMode == AppScanMode.QUICK_SINGLE_VIEW) {
            btnQuickPhoto.visibility = View.GONE
            if (out.lostMessage != null) {
                tvStatusPill.text = out.lostMessage
                btnClearSelection.visibility = View.GONE
                btnFinishScan.isEnabled = out.tracks.isNotEmpty() && modelsReady
                btnFinishScan.text = "Capture Quick 3D"
                return
            }
            if (sel == null) {
                btnClearSelection.visibility = View.GONE
                tvStatusPill.text = when {
                    out.tracks.isEmpty() -> "Point camera at a book or box"
                    out.tracks.size == 1 -> "Tap object or Capture Quick 3D (1 Image)"
                    else -> "${out.tracks.size} objects detected · Tap one, then Capture"
                }
                btnFinishScan.isEnabled = modelsReady && out.tracks.isNotEmpty()
                btnFinishScan.text = if (out.tracks.isEmpty()) "Point at Object" else "Capture Quick 3D"
            } else {
                btnClearSelection.visibility = View.VISIBLE
                tvStatusPill.text = if (sel.cornersFullNorm != null)
                    "${sel.category} · 8 corners tracked · Tap Capture"
                else
                    "${sel.category} selected · Tap Capture for 1-View 3D"
                btnFinishScan.isEnabled = modelsReady
                btnFinishScan.text = "Capture Quick 3D"
            }
            return
        }

        // Accurate VIO Scan mode (exact original VIO flow + Quick 3D shortcut)
        if (out.lostMessage != null) {
            tvStatusPill.text = out.lostMessage
            btnClearSelection.visibility = View.GONE
            btnQuickPhoto.visibility = View.GONE
            btnFinishScan.isEnabled = false
            btnFinishScan.text = "Select Object"
            return
        }

        if (sel == null) {
            tvStatusPill.text = if (out.tracks.isEmpty()) "Point camera at a book or box" else "Tap an object to measure"
            btnClearSelection.visibility = View.GONE
            btnQuickPhoto.visibility = View.GONE
            btnFinishScan.isEnabled = false
            btnFinishScan.text = "Select Object"
        } else {
            btnClearSelection.visibility = View.VISIBLE
            btnQuickPhoto.visibility = if (modelsReady) View.VISIBLE else View.GONE
            when {
                out.objectMovedWarning -> {
                    tvStatusPill.text = "Object moved — updating reconstruction"
                    btnFinishScan.isEnabled = false
                    btnFinishScan.text = "Scanning (0/2)"
                }
                sel.state == MeasureState.SCANNING -> {
                    tvStatusPill.text = if (out.isBlurry) "Hold steady — frame blurry" else "Move your phone around the object"
                    btnFinishScan.isEnabled = false
                    btnFinishScan.text = "Scanning (${sel.views.size}/2)"
                }
                sel.state == MeasureState.MEASURING -> {
                    tvStatusPill.text = "MEASURING · View Result ready"
                    btnFinishScan.isEnabled = true
                    btnFinishScan.text = "View Result"
                }
                sel.state == MeasureState.LOCKED -> {
                    tvStatusPill.text = "LOCKED · Measurement ready"
                    btnFinishScan.isEnabled = true
                    btnFinishScan.text = "View Result"
                }
            }
        }
    }

    // =================== Quick 3D Scan (Single Image F4) ===================

    private fun requestSingleImageQuickScan() {
        if (!modelsReady || quickManager == null) {
            Toast.makeText(this, "Models loading — please wait", Toast.LENGTH_SHORT).show()
            return
        }
        val selBox = tracker.getSelectedBoxNorm()?.let { RectF(it) }
        quickPreferredBoxAtRequest = selBox
        tvStatusPill.text = "Capturing single image..."
        btnFinishScan.isEnabled = false
        btnQuickPhoto.isEnabled = false
        quickCaptureRequested.set(true)
    }

    private fun showQuickObjectPicker(
        qm: VioQuickScanManager,
        state: VioQuickScanManager.QuickScanState
    ) {
        val labels = Array(state.detections.size) { i ->
            val d = state.detections[i]
            val pos = when {
                d.boxNorm.centerX() < 0.38f -> "left"
                d.boxNorm.centerX() > 0.62f -> "right"
                else -> "center"
            }
            "${d.category} ($pos · ${"%.0f".format(d.confidence * 100)}%)"
        }
        android.app.AlertDialog.Builder(this)
            .setTitle("Select detected object (${state.detections.size})")
            .setItems(labels) { _, which ->
                val picked = state.detections[which]
                tracker.selectAt(picked.boxNorm.centerX(), picked.boxNorm.centerY())
                tvStatusPill.text = "Reconstructing ${picked.category}..."
                analysisExecutor.execute {
                    val completed = qm.reconstructSelectedDetection(state, picked)
                    handleQuickScanCompletedOnUi(completed)
                }
            }
            .setNegativeButton("Cancel") { _, _ ->
                replaceQuickState(null)
            }
            .show()
    }

    private fun handleQuickScanCompletedOnUi(completed: VioQuickScanManager.QuickScanState) {
        runOnUiThread {
            btnFinishScan.isEnabled = true
            btnQuickPhoto.isEnabled = true
            replaceQuickState(completed)

            if (completed.errorMessage != null) {
                tvStatusPill.text = completed.errorMessage
                Toast.makeText(this, completed.errorMessage, Toast.LENGTH_LONG).show()
                return@runOnUiThread
            }
            if (completed.result != null) {
                tvStatusPill.text = "Quick 3D Scan ready (${completed.detections.size} detected)"
                showQuickResultSheet(completed)
            }
        }
    }

    private fun replaceQuickState(next: VioQuickScanManager.QuickScanState?) {
        val prev = activeQuickState
        activeQuickState = next
        if (prev != null) {
            val prevAnn = prev.annotatedBitmap
            if (prevAnn != null && prevAnn !== next?.annotatedBitmap && !prevAnn.isRecycled) {
                prevAnn.recycle()
            }
            if (prev.capturedBitmap !== next?.capturedBitmap && !prev.capturedBitmap.isRecycled) {
                prev.capturedBitmap.recycle()
            }
        }
    }

    private fun showQuickResultSheet(state: VioQuickScanManager.QuickScanState) {
        val initResult = state.result ?: return
        val category   = state.selectedDetection?.category ?: "Object"
        val pred       = state.cornerPrediction

        val dialog = BottomSheetDialog(this)
        val view   = LayoutInflater.from(this).inflate(R.layout.sheet_vio_quick_result, null)

        val glView      = view.findViewById<CuboidGLSurfaceView>(R.id.glQuickCuboidView)
        val iv2d        = view.findViewById<ImageView>(R.id.ivQuickCornersPreview)
        val btnToggle2D = view.findViewById<TextView>(R.id.btnQuickToggle2D)
        val tvHint      = view.findViewById<TextView>(R.id.tvQuickViewportHint)
        val btnWire     = view.findViewById<Button>(R.id.btnQuickToggleWire)

        glView.setReconstructedVertices(initResult.verticesCameraMeters)
        state.annotatedBitmap?.let { iv2d.setImageBitmap(it) }

        var showing2d = false
        btnToggle2D.setOnClickListener {
            if (state.annotatedBitmap == null) return@setOnClickListener
            showing2d = !showing2d
            if (showing2d) {
                glView.visibility = View.GONE
                iv2d.visibility   = View.VISIBLE
                btnToggle2D.text  = "3D Model"
                tvHint.text       = "Cyan: 8 predicted corners · Green: 3D cuboid reproj"
            } else {
                iv2d.visibility   = View.GONE
                glView.visibility = View.VISIBLE
                btnToggle2D.text  = "2D Corners"
                tvHint.text       = "Drag to rotate · Pinch to zoom"
            }
        }

        var wireframeMode = false
        btnWire.setOnClickListener {
            wireframeMode = !wireframeMode
            glView.setWireframeOnly(wireframeMode)
            btnWire.text = if (wireframeMode) "Solid" else "Wireframe"
        }
        view.findViewById<Button>(R.id.btnQuickReset3DView).setOnClickListener {
            glView.resetCamera()
        }

        val scaleBadge      = view.findViewById<TextView>(R.id.tvQuickScaleBadge)
        val tvMethod        = view.findViewById<TextView>(R.id.tvQuickMethod)
        val tvConfidence    = view.findViewById<TextView>(R.id.tvQuickScaleConfidence)
        val scaleNote       = view.findViewById<TextView>(R.id.tvQuickScaleNote)
        val priorCard       = view.findViewById<View>(R.id.cardQuickPriorEstimate)
        val priorNote       = view.findViewById<TextView>(R.id.tvQuickPriorEstimate)
        val priorVolWeight  = view.findViewById<TextView>(R.id.tvQuickPriorVolWeight)
        val btnUseCatEst    = view.findViewById<TextView>(R.id.btnQuickUseCategoryEst)
        val tvProp          = view.findViewById<TextView>(R.id.tvQuickProportions)
        val tvReproj        = view.findViewById<TextView>(R.id.tvQuickReproj)
        val tvL             = view.findViewById<TextView>(R.id.tvQuickResL)
        val tvW             = view.findViewById<TextView>(R.id.tvQuickResW)
        val tvH             = view.findViewById<TextView>(R.id.tvQuickResH)
        val tvVol           = view.findViewById<TextView>(R.id.tvQuickResVol)
        val btnDivisor      = view.findViewById<TextView>(R.id.btnQuickDivisor)
        val tvVolKg         = view.findViewById<TextView>(R.id.tvQuickResVolKg)

        view.findViewById<TextView>(R.id.tvQuickResCat).text = "$category · Quick 3D Model"

        val ar = initResult.aspectRatios
        tvProp.text = String.format(Locale.US, "1.00 : %.2f : %.2f", ar[1], ar[2])
        tvReproj.text = String.format(
            Locale.US,
            "8 corners (vis %.0f%%) · %.1f px",
            initResult.meanVisProb * 100f, initResult.reprojectionErrorPx
        )

        var currentResult = initResult

        fun refreshPriorCard(res: SingleViewResult3D) {
            val pr = res.priorRefDimsCm
            val priorMetrics = SingleViewSolver3D.computeVolumetricMetrics(pr, volumetricDivisor)
            priorNote.text = String.format(
                Locale.US,
                "Category-estimated (%s prior · unverified): ~%.1f × %.1f × %.1f cm",
                category, pr[0], pr[1], pr[2]
            )
            priorVolWeight.text = if (priorMetrics != null) {
                String.format(
                    Locale.US,
                    "Est. Volume: ~%,.0f cm³ · Vol Weight (÷%.0f): ~%.3f kg",
                    priorMetrics.volumeCm3, priorMetrics.divisor, priorMetrics.volWeightKg
                )
            } else {
                "Est. Volume: --"
            }
            val isCalibrated = res.scaleSource == ScaleSource.USER_REFERENCE_DIM
            priorCard.visibility = if (isCalibrated) View.GONE else View.VISIBLE
            btnUseCatEst.visibility = if (res.scaleSource == ScaleSource.CATEGORY_PRIOR_ESTIMATE) View.GONE else View.VISIBLE
        }

        fun bindResult(res: SingleViewResult3D) {
            glView.setReconstructedVertices(res.verticesCameraMeters)
            btnDivisor.text = String.format(Locale.US, "÷%.0f ▾", volumetricDivisor)
            refreshPriorCard(res)

            val metrics = SingleViewSolver3D.computeVolumetricMetrics(res.dimsCm, volumetricDivisor)
            when (res.scaleSource) {
                ScaleSource.USER_REFERENCE_DIM -> {
                    val m = metrics!!
                    scaleBadge.text = "Reference-scaled"
                    scaleBadge.background = GradientDrawable().apply {
                        shape = GradientDrawable.RECTANGLE
                        cornerRadius = 999f
                        setColor(Color.parseColor("#064E3B"))
                    }
                    scaleBadge.setTextColor(Color.parseColor("#34D399"))
                    tvMethod.text = "Single-View 2D→3D + Known Reference"
                    tvConfidence.text = String.format(Locale.US, "Calibrated (Ref %.1f cm)", m.lengthCm)
                    tvConfidence.setTextColor(Color.parseColor("#34D399"))
                    scaleNote.text = String.format(
                        Locale.US,
                        "Metric dimensions scaled proportionally from reference longest edge %.1f cm.",
                        m.lengthCm
                    )
                    tvL.text = String.format(Locale.US, "%.1f cm", m.lengthCm)
                    tvW.text = String.format(Locale.US, "%.1f cm", m.widthCm)
                    tvH.text = String.format(Locale.US, "%.1f cm", m.heightCm)
                    tvVol.text   = String.format(Locale.US, "%,.0f cm³", m.volumeCm3)
                    tvVolKg.text = String.format(Locale.US, "%.3f kg", m.volWeightKg)
                }
                ScaleSource.CATEGORY_PRIOR_ESTIMATE -> {
                    val m = metrics!!
                    scaleBadge.text = "Category-estimated"
                    scaleBadge.background = GradientDrawable().apply {
                        shape = GradientDrawable.RECTANGLE
                        cornerRadius = 999f
                        setColor(Color.parseColor("#451A03"))
                    }
                    scaleBadge.setTextColor(Color.parseColor("#FBBF24"))
                    tvMethod.text = "Single-View 2D→3D + Category Prior"
                    tvConfidence.text = "Low (Unverified Prior Estimate)"
                    tvConfidence.setTextColor(Color.parseColor("#FBBF24"))
                    scaleNote.text = "Unverified category-prior scale (~$category size). Enter 1 known edge or switch to VIO Multi-View to verify physical cm."
                    tvL.text = String.format(Locale.US, "~%.1f cm", m.lengthCm)
                    tvW.text = String.format(Locale.US, "~%.1f cm", m.widthCm)
                    tvH.text = String.format(Locale.US, "~%.1f cm", m.heightCm)
                    tvVol.text   = String.format(Locale.US, "~%,.0f cm³", m.volumeCm3)
                    tvVolKg.text = String.format(Locale.US, "~%.3f kg", m.volWeightKg)
                }
                else -> {
                    scaleBadge.text = "Scale-uncertain"
                    scaleBadge.background = GradientDrawable().apply {
                        shape = GradientDrawable.RECTANGLE
                        cornerRadius = 999f
                        setColor(Color.parseColor("#451A03"))
                    }
                    scaleBadge.setTextColor(Color.parseColor("#FBBF24"))
                    tvMethod.text = "Single-View 2D→3D (Monocular)"
                    tvConfidence.text = "Uncertain (Monocular Ambiguity)"
                    tvConfidence.setTextColor(Color.parseColor("#FBBF24"))
                    scaleNote.text = "Relative 3D shape & proportions reconstructed from 1 image. Apply a reference edge, category estimate, or VIO multi-view for billing kg."
                    tvL.text = "1.00 ×"
                    tvW.text = String.format(Locale.US, "%.2f ×", res.aspectRatios[1])
                    tvH.text = String.format(Locale.US, "%.2f ×", res.aspectRatios[2])
                    tvVol.text   = "Scale needed"
                    tvVolKg.text = "Scale needed"
                }
            }
        }
        bindResult(currentResult)

        // Category-based prior estimate confirmation button
        btnUseCatEst.setOnClickListener {
            currentResult = SingleViewSolver3D.applyCategoryPriorEstimate(currentResult)
            bindResult(currentResult)
            Toast.makeText(this, "Showing unverified $category prior estimate", Toast.LENGTH_SHORT).show()
        }

        // Configurable volumetric divisor dialog
        btnDivisor.setOnClickListener {
            showQuickDivisorDialog {
                bindResult(currentResult)
            }
        }

        // Known-size reference preset chips
        val etRef = view.findViewById<EditText>(R.id.etQuickRefLengthCm)
        fun applyReferenceEdge(enteredCm: Float, axisIdx: Int) {
            currentResult = SingleViewSolver3D.applyUserReferenceOnAxis(currentResult, enteredCm, axisIdx)
            bindResult(currentResult)
            Toast.makeText(
                this,
                "Reference-scaled (${String.format(Locale.US, "%.1f", currentResult.dimsCm!![0])} cm L)",
                Toast.LENGTH_SHORT
            ).show()
            Log.i(TAG, "Quick 3D reference scaled: axis=$axisIdx entered=${enteredCm}cm -> dims=${currentResult.dimsCm?.toList()}")
        }

        // Reference axis selector (L=0, W=1, H=2) + Apply Scale
        val btnAxisL = view.findViewById<TextView>(R.id.btnRefAxisL)
        val btnAxisW = view.findViewById<TextView>(R.id.btnRefAxisW)
        val btnAxisH = view.findViewById<TextView>(R.id.btnRefAxisH)
        var selectedRefAxis = 0

        fun refreshAxisChips() {
            val btns = listOf(btnAxisL, btnAxisW, btnAxisH)
            for (i in btns.indices) {
                val selected = (i == selectedRefAxis)
                btns[i].background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadius = 16f
                    setColor(Color.parseColor(if (selected) "#22D3EE" else "#1E293B"))
                }
                btns[i].setTextColor(Color.parseColor(if (selected) "#090D16" else "#94A3B8"))
            }
        }
        refreshAxisChips()
        btnAxisL.setOnClickListener { selectedRefAxis = 0; refreshAxisChips() }
        btnAxisW.setOnClickListener { selectedRefAxis = 1; refreshAxisChips() }
        btnAxisH.setOnClickListener { selectedRefAxis = 2; refreshAxisChips() }

        view.findViewById<TextView>(R.id.chipQuickPresetCereal).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRef.setText("28.5"); applyReferenceEdge(28.5f, 0)
        }
        view.findViewById<TextView>(R.id.chipQuickPresetHardcover).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRef.setText("24.0"); applyReferenceEdge(24.0f, 0)
        }
        view.findViewById<TextView>(R.id.chipQuickPresetPaperback).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRef.setText("21.0"); applyReferenceEdge(21.0f, 0)
        }
        view.findViewById<TextView>(R.id.chipQuickPresetA4).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRef.setText("29.7"); applyReferenceEdge(29.7f, 0)
        }
        view.findViewById<TextView>(R.id.chipQuickPresetCard).setOnClickListener {
            selectedRefAxis = 2; refreshAxisChips(); etRef.setText("8.56"); applyReferenceEdge(8.56f, 2)
        }

        view.findViewById<Button>(R.id.btnQuickApplyRefScale).setOnClickListener {
            val enteredCm = etRef.text.toString().trim().toFloatOrNull()
            if (enteredCm == null || enteredCm < 0.5f || enteredCm > 300f) {
                Toast.makeText(this, "Enter a valid known edge length (0.5–300 cm)", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            applyReferenceEdge(enteredCm, selectedRefAxis)
        }

        // Save (allows saving Reference-scaled or explicitly adopted Category-estimated with distinct state tag)
        view.findViewById<Button>(R.id.btnQuickSaveMeas).setOnClickListener {
            val metrics = SingleViewSolver3D.computeVolumetricMetrics(currentResult.dimsCm, volumetricDivisor)
            if (metrics == null) {
                etRef.requestFocus()
                Toast.makeText(this, "Enter a reference edge or apply category estimate first to save", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val saveState = if (currentResult.scaleSource == ScaleSource.USER_REFERENCE_DIM)
                "SINGLE_VIEW_CALIBRATED" else "SINGLE_VIEW_CATEGORY_EST"
            historyDb.insert(
                category,
                metrics.lengthCm,
                metrics.widthCm,
                metrics.heightCm,
                metrics.volumeCm3,
                metrics.volWeightKg,
                1,
                saveState
            )
            Toast.makeText(this, "Saved ($saveState) to on-device history", Toast.LENGTH_SHORT).show()
            dialog.dismiss()
        }

        // Export JSON (clipboard + local app file + Android share intent)
        view.findViewById<Button>(R.id.btnQuickExportJson).setOnClickListener {
            val jsonStr = buildQuickJson(currentResult, category, state)
            exportQuickJson(jsonStr)
        }

        // Continue Accurate VIO Scan without restarting selection
        view.findViewById<Button>(R.id.btnQuickContinueVio).setOnClickListener {
            setScanMode(AppScanMode.ACCURATE_VIO_MULTIVIEW)
            if (tracker.selectedTrackId == null && state.selectedDetection != null) {
                val b = state.selectedDetection.boxNorm
                tracker.selectAt(b.centerX(), b.centerY())
            }
            dialog.dismiss()
            Toast.makeText(this, "VIO Scan active — move phone slowly around object for multi-view", Toast.LENGTH_SHORT).show()
        }

        dialog.setOnDismissListener {
            glView.onPause()
            if (activeQuickDialog === dialog) activeQuickDialog = null
        }
        activeQuickDialog = dialog
        dialog.setContentView(view)
        dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
        dialog.show()
        glView.onResume()

        Log.i(
            TAG,
            "Quick 3D sheet opened: cat=$category cornersVis=${pred?.visProbs?.map { "%.2f".format(it) }} reproj=${"%.2f".format(initResult.reprojectionErrorPx)}px ratio=${initResult.aspectRatios.toList()}"
        )
    }

    private fun showQuickDivisorDialog(onUpdated: () -> Unit) {
        val options = arrayOf("5000 (Standard Air / DHL)", "4000 (FedEx / Dense Express)", "6000 (Road / Sea Freight)", "Custom divisor...")
        android.app.AlertDialog.Builder(this)
            .setTitle("Shipping Volumetric Divisor (cm³/kg)")
            .setItems(options) { _, which ->
                when (which) {
                    0 -> saveDivisorAndRefresh(5000f, onUpdated)
                    1 -> saveDivisorAndRefresh(4000f, onUpdated)
                    2 -> saveDivisorAndRefresh(6000f, onUpdated)
                    else -> {
                        val input = EditText(this).apply {
                            inputType = android.text.InputType.TYPE_CLASS_NUMBER
                            setText(volumetricDivisor.toInt().toString())
                        }
                        android.app.AlertDialog.Builder(this)
                            .setTitle("Custom Divisor (e.g. 5000)")
                            .setView(input)
                            .setPositiveButton("Apply") { _, _ ->
                                val d = input.text.toString().toFloatOrNull()?.coerceIn(500f, 20000f) ?: 5000f
                                saveDivisorAndRefresh(d, onUpdated)
                            }
                            .setNegativeButton("Cancel", null)
                            .show()
                    }
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun saveDivisorAndRefresh(div: Float, onUpdated: () -> Unit) {
        volumetricDivisor = div
        overlayView.volumetricDivisor = div
        getSharedPreferences("boxdim_prefs", MODE_PRIVATE).edit().putFloat("divisor", div).apply()
        onUpdated()
    }

    private fun buildQuickJson(
        res: SingleViewResult3D,
        category: String,
        state: VioQuickScanManager.QuickScanState
    ): String {
        val scaleIndicator = when (res.scaleSource) {
            ScaleSource.VIO_MULTIVIEW_METRIC -> "Measured"
            ScaleSource.ARCORE_MULTIVIEW_METRIC -> "Measured"
            ScaleSource.USER_REFERENCE_DIM -> "Reference-scaled"
            ScaleSource.ARCORE_DEPTH_API -> "Depth-estimated"
            ScaleSource.CATEGORY_PRIOR_ESTIMATE -> "Category-estimated"
            ScaleSource.CATEGORY_PRIOR_UNCERTAIN -> "Scale-uncertain"
        }
        val measurementMethod = when (res.scaleSource) {
            ScaleSource.USER_REFERENCE_DIM -> "Single-View 2D->3D + Known Reference"
            ScaleSource.CATEGORY_PRIOR_ESTIMATE -> "Single-View 2D->3D + Category Prior Estimate"
            ScaleSource.ARCORE_DEPTH_API -> "Single-View 2D->3D + Depth API"
            else -> "Single-View 2D->3D (Monocular)"
        }
        val scaleConfidence = when (res.scaleSource) {
            ScaleSource.USER_REFERENCE_DIM -> String.format(Locale.US, "Calibrated (Ref %.1f cm)", res.dimsCm?.get(0) ?: 0f)
            ScaleSource.ARCORE_DEPTH_API -> "Medium (Depth Estimate)"
            ScaleSource.CATEGORY_PRIOR_ESTIMATE -> "Low (Unverified Prior Estimate)"
            else -> "Uncertain (Monocular Ambiguity)"
        }
        val priorMetrics = SingleViewSolver3D.computeVolumetricMetrics(res.priorRefDimsCm, volumetricDivisor)
        val activeMetrics = SingleViewSolver3D.computeVolumetricMetrics(res.dimsCm, volumetricDivisor)

        val root = JSONObject().apply {
            put("app_package", packageName)
            put("mode", "SINGLE_VIEW_F4")
            put("category", category)
            put("timestamp_ms", System.currentTimeMillis())
            put("detected_objects_count", state.detections.size)
            put("scale_indicator", scaleIndicator)
            put("measurement_method", measurementMethod)
            put("scale_confidence", scaleConfidence)
            put("scale_uncertain", res.scaleIsUncertain)
            put("scale_source", res.scaleSource.name)
            put("volumetric_divisor", volumetricDivisor.toDouble())
            put("volumetric_vs_mass_note", "Volumetric weight is dimensional billing weight ((L*W*H)/divisor), not physical scale mass.")
            put("aspect_ratios", JSONArray().apply {
                res.aspectRatios.forEach { put(it.toDouble()) }
            })
            put("prior_estimate_unverified", JSONObject().apply {
                put("length_cm", res.priorRefDimsCm[0].toDouble())
                put("width_cm", res.priorRefDimsCm[1].toDouble())
                put("height_cm", res.priorRefDimsCm[2].toDouble())
                if (priorMetrics != null) {
                    put("volume_cm3", priorMetrics.volumeCm3.toDouble())
                    put("volumetric_weight_kg", priorMetrics.volWeightKg.toDouble())
                }
            })
            if (activeMetrics != null) {
                put("dimensions_cm", JSONObject().apply {
                    put("length", activeMetrics.lengthCm.toDouble())
                    put("width", activeMetrics.widthCm.toDouble())
                    put("height", activeMetrics.heightCm.toDouble())
                })
                put("volume_cm3", activeMetrics.volumeCm3.toDouble())
                put("volumetric_weight_kg", activeMetrics.volWeightKg.toDouble())
            } else {
                put("dimensions_cm", JSONObject.NULL)
                put("volume_cm3", JSONObject.NULL)
                put("volumetric_weight_kg", JSONObject.NULL)
            }
            put("reprojection_error_px", res.reprojectionErrorPx.toDouble())
            put("mean_corner_visibility", res.meanVisProb.toDouble())
            state.cornerPrediction?.let { cp ->
                put("corners_2d_norm", JSONArray().apply {
                    cp.cornersFullNorm.forEach { pt ->
                        put(JSONArray().apply { put(pt[0].toDouble()); put(pt[1].toDouble()) })
                    }
                })
                put("corner_visibilities", JSONArray().apply {
                    cp.visProbs.forEach { put(it.toDouble()) }
                })
            }
            put("vertices_3d_meters", JSONArray().apply {
                res.verticesCameraMeters.forEach { v ->
                    put(JSONArray().apply { put(v[0].toDouble()); put(v[1].toDouble()); put(v[2].toDouble()) })
                }
            })
        }
        return root.toString(2)
    }

    private fun exportQuickJson(jsonText: String) {
        lastQuickJsonExported = jsonText
        try {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("Quick 3D Box JSON", jsonText))
        } catch (_: Exception) {}
        try {
            val outFile = File(getExternalFilesDir(null) ?: filesDir, "last_quick_3d_scan.json")
            outFile.writeText(jsonText)
            Log.i(TAG, "Quick 3D JSON saved to ${outFile.absolutePath}")
        } catch (_: Exception) {}
        Toast.makeText(this, "JSON copied to clipboard", Toast.LENGTH_SHORT).show()
        shareJson(jsonText)
    }

    // =================== VIO Result Sheet (Multi-View, Preserved) ===================

    private fun showVioResultSheet() {
        val sel  = lastFrameOutput?.selectedTrack
        if (sel == null) {
            Toast.makeText(this, "Tap a detected book or box first.", Toast.LENGTH_SHORT).show()
            return
        }
        if (sel.views.size < 2) {
            Toast.makeText(this, "Need at least 2 valid viewpoints (${sel.views.size}/2) — move around the object.", Toast.LENGTH_LONG).show()
            return
        }
        val recon = sel.reconstruction3D
        val dims  = sel.lockedDimsCm ?: sel.dimsEmaCm
        if (recon == null || dims == null) {
            Toast.makeText(this, "3D reconstruction incomplete — move further around the object.", Toast.LENGTH_LONG).show()
            return
        }

        val L = dims[0]; val W = dims[1]; val H = dims[2]
        val volCm3 = L * W * H
        val volKg  = volCm3 / volumetricDivisor

        val dialog = BottomSheetDialog(this)
        val view   = LayoutInflater.from(this).inflate(R.layout.sheet_result, null)
        val glView = view.findViewById<CuboidGLSurfaceView>(R.id.glCuboidView)
        glView.setReconstructedVertices(recon.vertices3dMeters)
        Log.i(TAG, "VIO Result 3D rendered: cat=${sel.category} dims=[%.1f, %.1f, %.1f]cm views=${sel.views.size} reproj=%.1fpx".format(L, W, H, recon.reprojectionErrorPx))

        var wireframeMode = false
        val btnToggleWire = view.findViewById<Button>(R.id.btnToggleWire)
        btnToggleWire.setOnClickListener {
            wireframeMode = !wireframeMode
            glView.setWireframeOnly(wireframeMode)
            btnToggleWire.text = if (wireframeMode) "Solid" else "Wireframe"
        }
        view.findViewById<Button>(R.id.btnReset3DView).setOnClickListener {
            glView.resetCamera()
        }

        view.findViewById<TextView>(R.id.tvResCat).text    = "${sel.category} · ${sel.state.name} (${sel.views.size} views)"
        view.findViewById<TextView>(R.id.tvScaleNote).text =
            if (recon.scaleIsUncertain) "Relative 3D shape (VIO scale uncertain without ARCore)"
            else "Visual-Inertial 3D reconstruction"
        view.findViewById<TextView>(R.id.tvResL).text     = "%.1f cm".format(L)
        view.findViewById<TextView>(R.id.tvResW).text     = "%.1f cm".format(W)
        view.findViewById<TextView>(R.id.tvResH).text     = "%.1f cm".format(H)
        view.findViewById<TextView>(R.id.tvResVol).text   = "%.0f cm³".format(volCm3)
        view.findViewById<TextView>(R.id.tvResVolKg).text = "%.3f kg".format(volKg)

        view.findViewById<Button>(R.id.btnSaveMeas).setOnClickListener {
            historyDb.insert(sel.category, L, W, H, volCm3, volKg, sel.views.size, sel.state.name)
            Toast.makeText(this, "Saved to on-device history", Toast.LENGTH_SHORT).show()
            dialog.dismiss()
        }
        view.findViewById<Button>(R.id.btnExportJson).setOnClickListener {
            val saved = SavedMeasurement(0, System.currentTimeMillis(), sel.category, L, W, H, volCm3, volKg, sel.views.size, sel.state.name)
            shareJson(MeasurementHistoryDb.toJson(saved))
        }
        view.findViewById<Button>(R.id.btnScanAnother).setOnClickListener {
            tracker.deselect()
            vio.reset()
            dialog.dismiss()
        }
        dialog.setOnDismissListener { glView.onPause() }
        dialog.setContentView(view)
        dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
        dialog.show()
        glView.onResume()
    }

    // =================== Utilities ===================

    private fun shareJson(jsonText: String) {
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "3D Box Measurement JSON")
            putExtra(Intent.EXTRA_TEXT, jsonText)
        }
        startActivity(Intent.createChooser(intent, "Export JSON"))
    }

    private fun toggleFlash() {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        flashEnabled = !flashEnabled
        cam.cameraControl.enableTorch(flashEnabled)
        btnFlash.setColorFilter(if (flashEnabled) Color.rgb(34, 211, 238) else Color.WHITE)
    }

    private fun switchCamera() {
        cameraSelector = if (cameraSelector == CameraSelector.DEFAULT_BACK_CAMERA) {
            CameraSelector.DEFAULT_FRONT_CAMERA
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }
        tracker.reset()
        vio.reset()
        startCamera()
    }

    private fun showHistorySheet() {
        val dialog = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_history, null)
        val container = view.findViewById<LinearLayout>(R.id.historyContainer)
        val items = historyDb.listRecent()
        if (items.isEmpty()) {
            container.addView(TextView(this).apply {
                text = "No saved measurements yet."
                setTextColor(Color.GRAY)
            })
        } else {
            val fmt = SimpleDateFormat("MMM dd HH:mm", Locale.getDefault())
            for (m in items) {
                container.addView(TextView(this).apply {
                    text = "%s · %.1f × %.1f × %.1f cm (%.3f kg) · %s".format(
                        m.category, m.lengthCm, m.widthCm, m.heightCm, m.volWeightKg, fmt.format(Date(m.timestamp))
                    )
                    setTextColor(Color.WHITE)
                    textSize = 13f
                    setPadding(0, 14, 0, 14)
                })
            }
        }
        view.findViewById<Button>(R.id.btnClearHistory).setOnClickListener {
            historyDb.clearAll()
            dialog.dismiss()
        }
        dialog.setContentView(view)
        dialog.show()
    }

    private fun showSettingsSheet() {
        val dialog = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_settings, null)
        val edDiv  = view.findViewById<EditText>(R.id.edDivisor)
        val edBlur = view.findViewById<EditText>(R.id.edBlurThr)
        edDiv.setText(volumetricDivisor.toInt().toString())
        edBlur.setText(tracker.blurThreshold.toInt().toString())

        view.findViewById<Button>(R.id.btnSaveSettings).setOnClickListener {
            volumetricDivisor = edDiv.text.toString().toFloatOrNull()?.coerceAtLeast(1000f) ?: 5000f
            overlayView.volumetricDivisor = volumetricDivisor
            tracker.blurThreshold = edBlur.text.toString().toFloatOrNull()?.coerceAtLeast(20f) ?: 85f
            getSharedPreferences("boxdim_prefs", MODE_PRIVATE).edit()
                .putFloat("divisor", volumetricDivisor)
                .putFloat("blur_thr", tracker.blurThreshold)
                .apply()
            dialog.dismiss()
        }
        dialog.setContentView(view)
        dialog.show()
    }
}
