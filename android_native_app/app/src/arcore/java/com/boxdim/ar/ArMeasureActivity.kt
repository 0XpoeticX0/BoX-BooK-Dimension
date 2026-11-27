package com.boxdim.ar

import android.Manifest
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.LayoutInflater
import android.view.Surface
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import ai.onnxruntime.OrtEnvironment
import com.boxdim.ai.CuboidGLSurfaceView
import com.boxdim.ai.MeasureState
import com.boxdim.ai.MeasurementHistoryDb
import com.boxdim.ai.MultiObjectDetector
import com.boxdim.ai.R
import com.boxdim.ai.ReconstructionMode
import com.boxdim.ai.SavedMeasurement
import com.boxdim.ai.ScaleSource
import com.boxdim.ai.SingleViewSolver3D
import com.boxdim.ai.SpatialCornerModel
import com.google.ar.core.Point
import java.util.Locale
import org.json.JSONArray
import org.json.JSONObject
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs

class ArMeasureActivity : AppCompatActivity(), GLSurfaceView.Renderer {

    private val TAG = "ARMeasure"

    private lateinit var surfaceView: GLSurfaceView
    private lateinit var overlayView: ArMeasureOverlayView
    private lateinit var tvArBadge: TextView
    private lateinit var tvArPromptPill: TextView
    private lateinit var arStatusDot: View
    private lateinit var btnArFlash: ImageButton
    private lateinit var btnArHistory: ImageButton
    private lateinit var btnArReset: ImageButton
    private lateinit var btnArQuickCapture: Button
    private lateinit var btnArViewResult: Button

    private val bgRenderer = ArCoreBackgroundRenderer()
    private val sessionLock = Any()
    private var arSession: Session? = null
    private var depthSupported = false
    private var userRequestedInstall = true
    private var flashEnabled = false
    @Volatile private var pendingQuickOpen = false
    @Volatile private var pendingQuickStartMs = 0L
    private var volumetricDivisor = 5000f

    @Volatile private var viewportWidth = 1080
    @Volatile private var viewportHeight = 2400
    @Volatile private var viewportDirty = true
    private var rearSensorOrientationDeg = 90

    private lateinit var ortEnv: OrtEnvironment
    private lateinit var detector: MultiObjectDetector
    private lateinit var spatialModel: SpatialCornerModel
    private lateinit var historyDb: MeasurementHistoryDb
    private val tracker = ArBoxTracker(minViews = 2, blurThreshold = 75f)

    private val aiExecutor = Executors.newSingleThreadExecutor()
    private val aiBusy = AtomicBoolean(false)
    @Volatile private var lastAiSubmitMs = 0L
    @Volatile private var lastReconAnchorKey = ""
    private var activeAnchor: Anchor? = null

    private val viewMatrix = FloatArray(16)
    private val projMatrix = FloatArray(16)
    private val basisSrc = floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f)
    private val basisDst = FloatArray(6)

    private var loggedSessionReady = false
    private var lastLogMs = 0L

    private val camPermLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            ensureArSession()
        } else {
            Toast.makeText(this, "Camera permission is required for ARCore 3D measurement", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_ar_measure)

        surfaceView = findViewById(R.id.arSurfaceView)
        overlayView = findViewById(R.id.arOverlayView)
        tvArBadge = findViewById(R.id.tvArBadge)
        tvArPromptPill = findViewById(R.id.tvArPromptPill)
        arStatusDot = findViewById(R.id.arStatusDot)
        btnArFlash = findViewById(R.id.btnArFlash)
        btnArHistory = findViewById(R.id.btnArHistory)
        btnArReset = findViewById(R.id.btnArReset)
        btnArQuickCapture = findViewById(R.id.btnArQuickCapture)
        btnArViewResult = findViewById(R.id.btnArViewResult)

        rearSensorOrientationDeg = queryRearSensorOrientation()
        historyDb = MeasurementHistoryDb(this)
        volumetricDivisor = getSharedPreferences("boxdim_ar_prefs", MODE_PRIVATE).getFloat("divisor", 5000f)
        overlayView.volumetricDivisor = volumetricDivisor

        surfaceView.preserveEGLContextOnPause = true
        surfaceView.setEGLContextClientVersion(2)
        surfaceView.setRenderer(this)
        surfaceView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        // Preload on-device YOLO11n + Session 6 Spatial DSNT ONNX offline
        aiExecutor.execute {
            ortEnv = OrtEnvironment.getEnvironment()
            detector = MultiObjectDetector(this, ortEnv)
            spatialModel = SpatialCornerModel(this, ortEnv)
            Log.i(TAG, "ONNX models loaded cleanly offline (YOLO11n + Session 6 Spatial DSNT)")
        }

        overlayView.onTapViewNormalized = { nx, ny ->
            val selectedId = tracker.selectAtViewNorm(nx, ny)
            overlayView.liveProjectedCorners = null
            if (selectedId == null) {
                synchronized(sessionLock) {
                    activeAnchor?.detach()
                    activeAnchor = null
                    lastReconAnchorKey = ""
                }
            }
            updateActionButtons(tracker.getSelectedTrackSnapshot())
        }

        btnArReset.setOnClickListener {
            tracker.deselect()
            overlayView.liveProjectedCorners = null
            synchronized(sessionLock) {
                activeAnchor?.detach()
                activeAnchor = null
                lastReconAnchorKey = ""
            }
            updateActionButtons(null)
            tvArPromptPill.text = "Point at a book or cereal box and tap it"
        }

        btnArQuickCapture.setOnClickListener {
            val selId = tracker.selectBestForQuickCapture()
            if (selId == null) {
                Toast.makeText(this, "Point camera at a Book or Cereal Box first", Toast.LENGTH_SHORT).show()
            } else {
                val snap = tracker.getSelectedTrackSnapshot()
                val sv = snap?.singleViewRecon
                if (snap?.reconstruction3D != null || (sv != null && !sv.scaleIsUncertain)) {
                    showResultSheet(snap!!)
                } else {
                    pendingQuickOpen = true
                    pendingQuickStartMs = System.currentTimeMillis()
                    Toast.makeText(this, "Capturing Single-View 3D Model...", Toast.LENGTH_SHORT).show()
                }
            }
        }

        btnArViewResult.setOnClickListener {
            val snap = tracker.getSelectedTrackSnapshot()
            if (snap == null || (snap.singleViewRecon == null && snap.reconstruction3D == null)) {
                Toast.makeText(this, "Reconstructing 3D model...", Toast.LENGTH_SHORT).show()
            } else {
                showResultSheet(snap)
            }
        }

        btnArHistory.setOnClickListener { showHistorySheet() }

        btnArFlash.setOnClickListener {
            flashEnabled = !flashEnabled
            synchronized(sessionLock) {
                arSession?.let { s ->
                    try {
                        val cfg = s.config
                        cfg.flashMode = if (flashEnabled) Config.FlashMode.TORCH else Config.FlashMode.OFF
                        s.configure(cfg)
                    } catch (e: Exception) {
                        flashEnabled = false
                        Log.w(TAG, "Torch toggle unsupported on current ARCore config: ${e.message}")
                    }
                }
            }
            btnArFlash.alpha = if (flashEnabled) 1.0f else 0.7f
        }
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            camPermLauncher.launch(Manifest.permission.CAMERA)
            return
        }
        ensureArSession()
        surfaceView.onResume()
    }

    override fun onPause() {
        super.onPause()
        surfaceView.onPause()
        synchronized(sessionLock) {
            arSession?.pause()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        synchronized(sessionLock) {
            activeAnchor?.detach()
            activeAnchor = null
            arSession?.close()
            arSession = null
        }
        aiExecutor.shutdownNow()
    }

    private fun ensureArSession() {
        try {
            val avail = ArCoreApk.getInstance().checkAvailability(this)
            Log.i(TAG, "ArCoreApk availability: $avail")
            val installStatus = ArCoreApk.getInstance().requestInstall(this, userRequestedInstall)
            if (installStatus == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                userRequestedInstall = false
                return
            }

            synchronized(sessionLock) {
                if (arSession == null) {
                    val s = Session(this)
                    depthSupported = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
                    val cfg = Config(s).apply {
                        focusMode = Config.FocusMode.AUTO
                        planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                        updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                        lightEstimationMode = Config.LightEstimationMode.AMBIENT_INTENSITY
                        if (depthSupported) depthMode = Config.DepthMode.AUTOMATIC
                    }
                    s.configure(cfg)
                    arSession = s
                    Log.i(TAG, "ARCore Session initialized (SDK ${Build.VERSION.SDK_INT}, depthSupported=$depthSupported)")
                }
                viewportDirty = true
                arSession?.resume()
            }
        } catch (e: Exception) {
            Log.e(TAG, "ARCore session error: ${e.message}", e)
            runOnUiThread {
                tvArBadge.text = "ERROR"
                tvArPromptPill.text = "ARCore unavailable: ${e.javaClass.simpleName}"
            }
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.95f, 0.94f, 0.92f, 1.0f)
        bgRenderer.createOnGlThread()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        viewportDirty = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val frame = synchronized(sessionLock) {
            val s = arSession ?: return
            if (viewportDirty) {
                val rot = currentDisplayRotation()
                s.setDisplayGeometry(rot, viewportWidth, viewportHeight)
                viewportDirty = false
            }
            s.setCameraTextureName(bgRenderer.textureId)
            try {
                s.update()
            } catch (_: Exception) {
                return
            }
        }

        bgRenderer.draw(frame)

        val cam = frame.camera
        val tracking = cam.trackingState
        cam.getViewMatrix(viewMatrix, 0)
        cam.getProjectionMatrix(projMatrix, 0, 0.05f, 30.0f)

        val (rotCw, transCw) = ArImageUtils.glViewMatrixToOpenCvRt(viewMatrix)
        val kView = ArImageUtils.glProjMatrixToIntrinsics(projMatrix, viewportWidth, viewportHeight)
        val camPose = cam.displayOrientedPose
        val camWorldPos = floatArrayOf(camPose.tx(), camPose.ty(), camPose.tz())

        val planesTracked = synchronized(sessionLock) {
            arSession?.getAllTrackables(Plane::class.java)?.count { it.trackingState == TrackingState.TRACKING } ?: 0
        }

        // 60 Hz world-anchored cuboid projection update between AI frames
        if (tracking == TrackingState.TRACKING && tracker.selectedTrackId != null) {
            val recon = tracker.latestSelectedRecon
            if (recon != null) {
                val liveProj = tracker.projectSelectedLive(rotCw, transCw, kView)
                overlayView.liveProjectedCorners = liveProj
                val key = String.format("%.3f_%.3f_%.3f", recon.center3dMeters[0], recon.center3dMeters[1], recon.center3dMeters[2])
                if (key != lastReconAnchorKey) {
                    lastReconAnchorKey = key
                    synchronized(sessionLock) {
                        try {
                            activeAnchor?.detach()
                            activeAnchor = arSession?.createAnchor(
                                Pose.makeTranslation(recon.center3dMeters[0], recon.center3dMeters[1], recon.center3dMeters[2])
                            )
                            Log.i(TAG, "ARCore Anchor created at center=(%.3f, %.3f, %.3f) dims=(%.1f, %.1f, %.1f) cm"
                                .format(
                                    recon.center3dMeters[0], recon.center3dMeters[1], recon.center3dMeters[2],
                                    recon.dimsCm[0], recon.dimsCm[1], recon.dimsCm[2]
                                ))
                        } catch (_: Exception) {
                        }
                    }
                }
            } else {
                overlayView.liveProjectedCorners = null
                lastReconAnchorKey = ""
            }
        } else {
            overlayView.liveProjectedCorners = null
        }

        val nowMs = System.currentTimeMillis()
        if (!loggedSessionReady && tracking == TrackingState.TRACKING) {
            loggedSessionReady = true
            val intr = cam.imageIntrinsics
            Log.i(TAG, "ARCore TrackingState=TRACKING | planes=$planesTracked | camIntr=${intr.imageDimensions[0]}x${intr.imageDimensions[1]} fx=${intr.focalLength[0]} fy=${intr.focalLength[1]}")
        }

        if (::detector.isInitialized && ::spatialModel.isInitialized && (nowMs - lastAiSubmitMs) >= 120L && aiBusy.compareAndSet(false, true)) {
            lastAiSubmitMs = nowMs
            val rotDeg = (rearSensorOrientationDeg - currentDisplayRotationDeg() + 360) % 360
            frame.transformCoordinates2d(
                Coordinates2d.IMAGE_NORMALIZED,
                basisSrc,
                Coordinates2d.VIEW_NORMALIZED,
                basisDst
            )
            var depthTriple: Triple<ShortArray, Int, Int>? = null
            var hitDistM: Float? = null
            if (tracking == TrackingState.TRACKING) {
                if (depthSupported) {
                    try {
                        frame.acquireDepthImage16Bits().use { dImg ->
                            depthTriple = ArImageUtils.copyDepth16(dImg)
                        }
                    } catch (_: NotYetAvailableException) {
                    } catch (_: Exception) {
                    }
                }
                if (depthTriple == null) {
                    hitDistM = tryHitTestBoxDistance(frame)
                }
            }
            val pkt = try {
                frame.acquireCameraImage().use { img ->
                    ArImageUtils.copyYuvPlanes(
                        image = img,
                        cwRotToUprightDeg = rotDeg,
                        rotCamFromWorld = rotCw,
                        transCamMeters = transCw,
                        camWorldPosMeters = camWorldPos,
                        intrinsicsView = kView,
                        imgToViewBasis = basisDst.copyOf(),
                        timestampNs = frame.timestamp,
                        trackingState = tracking,
                        planeCount = planesTracked,
                        depthMm = depthTriple?.first,
                        depthW = depthTriple?.second ?: 0,
                        depthH = depthTriple?.third ?: 0,
                        hitTestDistanceMeters = hitDistM
                    )
                }
            } catch (_: NotYetAvailableException) {
                aiBusy.set(false)
                null
            } catch (_: Exception) {
                aiBusy.set(false)
                null
            }

            if (pkt != null) {
                aiExecutor.execute {
                    try {
                        val bmp = ArImageUtils.toUprightBitmap(pkt)
                        val dets = detector.detect(bmp)
                        val state = tracker.update(bmp, pkt, dets, spatialModel)
                        bmp.recycle()

                        val logNow = System.currentTimeMillis()
                        if (logNow - lastLogMs >= 1500L) {
                            lastLogMs = logNow
                            val sel = state.selectedTrack
                            val modeTag = sel?.activeMode?.name ?: "-"
                            val dStr = sel?.dimsEmaCm?.let { "%.1fx%.1fx%.1fcm".format(it[0], it[1], it[2]) }
                                ?: sel?.singleViewRecon?.aspectRatios?.let { "ratio=%.2f:%.2f:%.2f".format(it[0], it[1], it[2]) }
                                ?: "-"
                            Log.i(TAG, "track=${state.trackingState} mode=$modeTag planes=${state.planeCount} dets=${dets.size} sel=${sel?.category ?: "none"} views=${sel?.views?.size ?: 0} $dStr ms=%.1f".format(state.inferenceMs))
                        }

                        runOnUiThread {
                            overlayView.frameState = state
                            updateHudState(state)
                            if (pendingQuickOpen) {
                                val sel = state.selectedTrack
                                val sv = sel?.singleViewRecon
                                val readyMv = sel?.reconstruction3D != null
                                val hasScale = sv != null && !sv.scaleIsUncertain
                                val waitedEnough = (System.currentTimeMillis() - pendingQuickStartMs) >= 450L ||
                                    state.trackingState != TrackingState.TRACKING
                                if (sel != null && (readyMv || hasScale || (sv != null && waitedEnough))) {
                                    pendingQuickOpen = false
                                    showResultSheet(sel)
                                }
                            }
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "AI worker frame error: ${e.message}")
                    } finally {
                        aiBusy.set(false)
                    }
                }
            }
        } else if (nowMs - lastAiSubmitMs >= 200L) {
            runOnUiThread {
                tvArBadge.text = if (tracking == TrackingState.TRACKING) "AR 6-DoF" else "SINGLE-VIEW"
            }
        }
    }

    private fun updateHudState(state: ArFrameRenderState) {
        val sel = state.selectedTrack
        val isMultiView = sel?.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3 && sel.reconstruction3D != null
        val badgeText = when {
            isMultiView && sel?.state == MeasureState.LOCKED -> "LOCKED"
            isMultiView -> "AR 6-DoF"
            sel?.singleViewRecon != null -> "QUICK 3D"
            state.trackingState == TrackingState.TRACKING -> "AR READY"
            else -> "SINGLE-VIEW"
        }
        tvArBadge.text = badgeText
        val badgeColor = when (badgeText) {
            "LOCKED" -> 0xFF059669.toInt()
            "AR 6-DoF", "AR READY" -> 0xFF2563EB.toInt()
            "QUICK 3D" -> 0xFF4F46E5.toInt()
            else -> 0xFFD97706.toInt()
        }
        tvArBadge.setTextColor(badgeColor)
        arStatusDot.backgroundTintList = ColorStateList.valueOf(badgeColor)

        tvArPromptPill.text = when {
            state.objectMovedWarning -> "Object moved — hold steady to re-measure"
            state.statusPrompt != null -> state.statusPrompt
            sel == null && state.tracks.isEmpty() -> "Point at a book or cereal box"
            sel == null -> "Tap an object or Capture Quick 3D"
            state.isBlurry -> "Hold steady — reducing motion blur"
            isMultiView && sel.state == MeasureState.LOCKED -> "AR Multi-View locked · Tap View 3D Model"
            isMultiView -> "AR Multi-View (${sel.views.size}/4 views) · Move for higher precision"
            sel.singleViewRecon != null -> "Single-View 3D ready · View now or move for AR Multi-View"
            else -> "Reconstructing single-view 3D..."
        }

        updateActionButtons(sel)
    }

    private fun updateActionButtons(sel: ArTrackedObject?) {
        if (sel == null) {
            btnArReset.visibility = View.GONE
            btnArViewResult.visibility = View.GONE
            btnArQuickCapture.visibility = View.VISIBLE
        } else {
            btnArReset.visibility = View.VISIBLE
            btnArQuickCapture.visibility = View.GONE
            val has3D = sel.singleViewRecon != null || sel.reconstruction3D != null
            btnArViewResult.visibility = if (has3D) View.VISIBLE else View.GONE
            val isMv = sel.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3 && sel.reconstruction3D != null
            btnArViewResult.text = if (isMv) "View 3D Result" else "View Quick 3D"
        }
    }

    private fun showResultSheet(initialSel: ArTrackedObject) {
        val mvRecon = initialSel.reconstruction3D
        val svRecon0 = initialSel.singleViewRecon
        if (mvRecon == null && svRecon0 == null) return

        val dialog = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_ar_result, null)
        dialog.setContentView(view)

        val glView = view.findViewById<CuboidGLSurfaceView>(R.id.glArCuboidView)
        glView.setLightTheme(true)

        var wireOnly = false
        val btnToggleWire = view.findViewById<Button>(R.id.btnArToggleWire)
        btnToggleWire.setOnClickListener {
            wireOnly = !wireOnly
            glView.setWireframeOnly(wireOnly)
            btnToggleWire.text = if (wireOnly) "Solid" else "Wireframe"
        }
        view.findViewById<Button>(R.id.btnArReset3D).setOnClickListener {
            glView.resetCamera()
        }

        val tvCategory = view.findViewById<TextView>(R.id.tvArResCategory)
        val tvTitle = view.findViewById<TextView>(R.id.tvArResTitle)
        val tvMethod = view.findViewById<TextView>(R.id.tvArMethod)
        val tvScaleConfidence = view.findViewById<TextView>(R.id.tvArScaleConfidence)
        val tvScaleBadge = view.findViewById<TextView>(R.id.tvArScaleBadge)
        val tvScaleExplain = view.findViewById<TextView>(R.id.tvArScaleExplain)
        val cardPriorEst = view.findViewById<View>(R.id.cardArPriorEstimate)
        val tvPriorEst = view.findViewById<TextView>(R.id.tvArPriorEstimate)
        val tvPriorVolWeight = view.findViewById<TextView>(R.id.tvArPriorVolWeight)
        val btnUseCatEst = view.findViewById<TextView>(R.id.btnArUseCategoryEst)
        val refScaleRow = view.findViewById<LinearLayout>(R.id.refScaleRow)
        val etRefLengthCm = view.findViewById<EditText>(R.id.etRefLengthCm)
        val btnApplyRefScale = view.findViewById<Button>(R.id.btnApplyRefScale)
        val tvRatios = view.findViewById<TextView>(R.id.tvArResRatios)
        val tvQuality = view.findViewById<TextView>(R.id.tvArResQuality)
        val tvL = view.findViewById<TextView>(R.id.tvArResL)
        val tvW = view.findViewById<TextView>(R.id.tvArResW)
        val tvH = view.findViewById<TextView>(R.id.tvArResH)
        val tvVol = view.findViewById<TextView>(R.id.tvArResVol)
        val btnDivisor = view.findViewById<TextView>(R.id.btnArDivisor)
        val tvWeight = view.findViewById<TextView>(R.id.tvArResWeight)
        val btnRefine = view.findViewById<Button>(R.id.btnArRefineMultiView)
        val btnSave = view.findViewById<Button>(R.id.btnArSaveResult)
        val btnExport = view.findViewById<Button>(R.id.btnArExportJson)

        var currentSv = svRecon0
        var activeRecord: SavedMeasurement? = null

        fun refreshPriorCard(sv: com.boxdim.ai.SingleViewResult3D) {
            val pr = sv.priorRefDimsCm
            val pm = SingleViewSolver3D.computeVolumetricMetrics(pr, volumetricDivisor)
            tvPriorEst.text = String.format(
                Locale.US,
                "Category-estimated (%s prior · unverified): ~%.1f × %.1f × %.1f cm",
                initialSel.category, pr[0], pr[1], pr[2]
            )
            tvPriorVolWeight.text = if (pm != null) {
                String.format(
                    Locale.US,
                    "Est. Volume: ~%,.0f cm³ · Vol Weight (÷%.0f): ~%.3f kg",
                    pm.volumeCm3, pm.divisor, pm.volWeightKg
                )
            } else {
                "Est. Volume: --"
            }
            val hidePrior = sv.scaleSource == ScaleSource.USER_REFERENCE_DIM || sv.scaleSource == ScaleSource.ARCORE_DEPTH_API
            cardPriorEst.visibility = if (hidePrior) View.GONE else View.VISIBLE
            btnUseCatEst.visibility = if (sv.scaleSource == ScaleSource.CATEGORY_PRIOR_ESTIMATE) View.GONE else View.VISIBLE
        }

        fun bindData() {
            btnDivisor.text = String.format(Locale.US, "÷%.0f ▾", volumetricDivisor)
            val isMv = initialSel.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3 && mvRecon != null
            if (isMv && mvRecon != null) {
                val dims = initialSel.lockedDimsCm ?: initialSel.dimsEmaCm ?: mvRecon.dimsCm
                val metrics = SingleViewSolver3D.computeVolumetricMetrics(dims, volumetricDivisor)!!
                glView.setReconstructedVertices(mvRecon.vertices3dMeters)

                val l = metrics.lengthCm; val w = metrics.widthCm; val h = metrics.heightCm
                val maxL = l.coerceAtLeast(1e-3f)

                tvCategory.text = "${initialSel.category.uppercase()} · MODE B AR MULTI-VIEW (${initialSel.views.size} VIEWS)"
                tvTitle.text = "Metric 3D Reconstructed Box"
                tvMethod.text = "ARCore 6-DoF Multi-View (Candidate 3)"
                tvScaleConfidence.text = if (initialSel.views.size >= 4) "High (ARCore Locked)" else "Good (${initialSel.views.size}/4 views)"
                tvScaleConfidence.setTextColor(0xFF059669.toInt())
                tvScaleBadge.text = "Measured (ARCore 6-DoF)"
                tvScaleBadge.setTextColor(0xFF059669.toInt())
                tvScaleExplain.text = "Jointly triangulated from ${initialSel.views.size} camera views using Candidate 3 geometry & ARCore metric translation."
                cardPriorEst.visibility = View.GONE
                refScaleRow.visibility = View.GONE
                btnRefine.visibility = View.GONE

                tvRatios.text = String.format(Locale.US, "1.00 : %.2f : %.2f", w / maxL, h / maxL)
                tvQuality.text = String.format(Locale.US, "%.1f px RMSE", mvRecon.reprojectionErrorPx)
                tvL.text = String.format(Locale.US, "%.1f cm", l)
                tvW.text = String.format(Locale.US, "%.1f cm", w)
                tvH.text = String.format(Locale.US, "%.1f cm", h)
                tvVol.text = String.format(Locale.US, "%,.0f cm³", metrics.volumeCm3)
                tvWeight.text = String.format(Locale.US, "%.3f kg", metrics.volWeightKg)

                activeRecord = SavedMeasurement(0L, System.currentTimeMillis(), initialSel.category, l, w, h, metrics.volumeCm3, metrics.volWeightKg, initialSel.views.size, initialSel.state.name)
            } else if (currentSv != null) {
                val sv = currentSv!!
                glView.setReconstructedVertices(sv.verticesCameraMeters)
                val ar = sv.aspectRatios
                tvCategory.text = "${initialSel.category.uppercase()} · MODE A SINGLE-VIEW (F4)"
                tvTitle.text = "Quick 3D Model (1 Image)"
                refScaleRow.visibility = View.VISIBLE
                btnRefine.visibility = View.VISIBLE
                tvRatios.text = String.format(Locale.US, "%.2f : %.2f : %.2f", ar[0], ar[1], ar[2])
                tvQuality.text = String.format(Locale.US, "%.1f px · vis %.0f%%", sv.reprojectionErrorPx, sv.meanVisProb * 100f)
                refreshPriorCard(sv)

                val metrics = SingleViewSolver3D.computeVolumetricMetrics(sv.dimsCm, volumetricDivisor)
                when (sv.scaleSource) {
                    ScaleSource.USER_REFERENCE_DIM -> {
                        val m = metrics!!
                        tvMethod.text = "Single-View 2D→3D + Reference Edge"
                        tvScaleConfidence.text = String.format(Locale.US, "Calibrated (Ref %.1f cm)", m.lengthCm)
                        tvScaleConfidence.setTextColor(0xFF059669.toInt())
                        tvScaleBadge.text = "Reference-scaled"
                        tvScaleBadge.setTextColor(0xFF059669.toInt())
                        tvScaleExplain.text = "Single-view 3D cuboid scaled proportionally using your known edge reference."
                        tvL.text = String.format(Locale.US, "%.1f cm", m.lengthCm)
                        tvW.text = String.format(Locale.US, "%.1f cm", m.widthCm)
                        tvH.text = String.format(Locale.US, "%.1f cm", m.heightCm)
                        tvVol.text = String.format(Locale.US, "%,.0f cm³", m.volumeCm3)
                        tvWeight.text = String.format(Locale.US, "%.3f kg", m.volWeightKg)
                        activeRecord = SavedMeasurement(0L, System.currentTimeMillis(), initialSel.category, m.lengthCm, m.widthCm, m.heightCm, m.volumeCm3, m.volWeightKg, 1, "SINGLE_VIEW_CALIBRATED")
                    }
                    ScaleSource.ARCORE_DEPTH_API -> {
                        val m = metrics!!
                        tvMethod.text = "Single-View 2D→3D + ARCore Depth"
                        tvScaleConfidence.text = String.format(Locale.US, "Medium (Depth %.2f m)", sv.depthApiMeters ?: 0f)
                        tvScaleConfidence.setTextColor(0xFF2563EB.toInt())
                        tvScaleBadge.text = "Depth-estimated"
                        tvScaleBadge.setTextColor(0xFF2563EB.toInt())
                        tvScaleExplain.text = "Estimated from 1 image + ARCore Depth distance. Enter a reference edge or scan multi-view for billing-grade precision."
                        tvL.text = String.format(Locale.US, "~%.1f cm", m.lengthCm)
                        tvW.text = String.format(Locale.US, "~%.1f cm", m.widthCm)
                        tvH.text = String.format(Locale.US, "~%.1f cm", m.heightCm)
                        tvVol.text = String.format(Locale.US, "~%,.0f cm³", m.volumeCm3)
                        tvWeight.text = String.format(Locale.US, "~%.3f kg", m.volWeightKg)
                        activeRecord = SavedMeasurement(0L, System.currentTimeMillis(), initialSel.category, m.lengthCm, m.widthCm, m.heightCm, m.volumeCm3, m.volWeightKg, 1, "SINGLE_VIEW_DEPTH")
                    }
                    ScaleSource.CATEGORY_PRIOR_ESTIMATE -> {
                        val m = metrics!!
                        tvMethod.text = "Single-View 2D→3D + Category Prior"
                        tvScaleConfidence.text = "Low (Unverified Prior Estimate)"
                        tvScaleConfidence.setTextColor(0xFFD97706.toInt())
                        tvScaleBadge.text = "Category-estimated"
                        tvScaleBadge.setTextColor(0xFFD97706.toInt())
                        tvScaleExplain.text = "Unverified category-prior estimate (~${initialSel.category} size). Enter 1 known edge or continue AR Multi-View for exact metric cm."
                        tvL.text = String.format(Locale.US, "~%.1f cm", m.lengthCm)
                        tvW.text = String.format(Locale.US, "~%.1f cm", m.widthCm)
                        tvH.text = String.format(Locale.US, "~%.1f cm", m.heightCm)
                        tvVol.text = String.format(Locale.US, "~%,.0f cm³", m.volumeCm3)
                        tvWeight.text = String.format(Locale.US, "~%.3f kg", m.volWeightKg)
                        activeRecord = SavedMeasurement(0L, System.currentTimeMillis(), initialSel.category, m.lengthCm, m.widthCm, m.heightCm, m.volumeCm3, m.volWeightKg, 1, "SINGLE_VIEW_CATEGORY_EST")
                    }
                    else -> {
                        tvMethod.text = "Single-View 2D→3D (Monocular)"
                        tvScaleConfidence.text = "Uncertain (No Depth / Ref)"
                        tvScaleConfidence.setTextColor(0xFFD97706.toInt())
                        tvScaleBadge.text = "Scale-uncertain"
                        tvScaleBadge.setTextColor(0xFFD97706.toInt())
                        tvScaleExplain.text = "True 3D shape & proportions reconstructed from 1 view. Enter 1 known edge, apply category estimate below, or continue AR Multi-View."
                        tvL.text = "1.00 ×"
                        tvW.text = String.format(Locale.US, "%.2f ×", ar[1])
                        tvH.text = String.format(Locale.US, "%.2f ×", ar[2])
                        tvVol.text = "Scale needed"
                        tvWeight.text = "Scale needed"
                        activeRecord = null
                    }
                }
            }
        }

        bindData()

        btnUseCatEst.setOnClickListener {
            val updated = tracker.applyCategoryPriorToSelected()
                ?: currentSv?.let { SingleViewSolver3D.applyCategoryPriorEstimate(it) }
            if (updated != null) {
                currentSv = updated
                bindData()
                Toast.makeText(this, "Showing unverified ${initialSel.category} prior estimate", Toast.LENGTH_SHORT).show()
            }
        }

        btnDivisor.setOnClickListener {
            showArDivisorDialog {
                bindData()
            }
        }

        val btnAxisL = view.findViewById<TextView>(R.id.btnArRefAxisL)
        val btnAxisW = view.findViewById<TextView>(R.id.btnArRefAxisW)
        val btnAxisH = view.findViewById<TextView>(R.id.btnArRefAxisH)
        var selectedRefAxis = 0

        fun refreshAxisChips() {
            val btns = listOf(btnAxisL, btnAxisW, btnAxisH)
            for (i in btns.indices) {
                val selAxis = (i == selectedRefAxis)
                btns[i].setBackgroundColor(if (selAxis) 0xFF2563EB.toInt() else 0xFFE8E6DF.toInt())
                btns[i].setTextColor(if (selAxis) 0xFFFFFFFF.toInt() else 0xFF5C6570.toInt())
            }
        }
        refreshAxisChips()
        btnAxisL.setOnClickListener { selectedRefAxis = 0; refreshAxisChips() }
        btnAxisW.setOnClickListener { selectedRefAxis = 1; refreshAxisChips() }
        btnAxisH.setOnClickListener { selectedRefAxis = 2; refreshAxisChips() }

        fun applyRefCm(edgeCm: Float, axisIdx: Int) {
            val updated = tracker.applyUserReferenceOnAxisToSelected(edgeCm, axisIdx)
                ?: currentSv?.let { SingleViewSolver3D.applyUserReferenceOnAxis(it, edgeCm, axisIdx) }
            if (updated != null) {
                currentSv = updated
                bindData()
                Toast.makeText(this, "Calibrated (${String.format(Locale.US, "%.1f", updated.dimsCm!![0])} cm L)", Toast.LENGTH_SHORT).show()
            }
        }

        view.findViewById<TextView>(R.id.chipArPresetCereal).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRefLengthCm.setText("28.5"); applyRefCm(28.5f, 0)
        }
        view.findViewById<TextView>(R.id.chipArPresetBook).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRefLengthCm.setText("24.0"); applyRefCm(24.0f, 0)
        }
        view.findViewById<TextView>(R.id.chipArPresetA4).setOnClickListener {
            selectedRefAxis = 0; refreshAxisChips(); etRefLengthCm.setText("29.7"); applyRefCm(29.7f, 0)
        }
        view.findViewById<TextView>(R.id.chipArPresetCard).setOnClickListener {
            selectedRefAxis = 2; refreshAxisChips(); etRefLengthCm.setText("8.56"); applyRefCm(8.56f, 2)
        }

        btnApplyRefScale.setOnClickListener {
            val txt = etRefLengthCm.text?.toString()?.trim()
            val refCm = txt?.toFloatOrNull()
            if (refCm == null || refCm < 0.5f || refCm > 300.0f) {
                Toast.makeText(this, "Enter a valid reference edge (0.5–300 cm)", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            applyRefCm(refCm, selectedRefAxis)
        }

        btnRefine.setOnClickListener {
            dialog.dismiss()
            Toast.makeText(this, "Move smoothly around object to refine into AR Multi-View", Toast.LENGTH_SHORT).show()
        }

        btnSave.setOnClickListener {
            val rec = activeRecord
            if (rec == null) {
                Toast.makeText(this, "Set a known edge (cm), apply prior estimate, or complete AR Multi-View to save", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            historyDb.insert(rec.category, rec.lengthCm, rec.widthCm, rec.heightCm, rec.volumeCm3, rec.volWeightKg, rec.usableViews, rec.state)
            Toast.makeText(this, "Saved to History", Toast.LENGTH_SHORT).show()
        }

        btnExport.setOnClickListener {
            val scaleIndicator = if (initialSel.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3 && mvRecon != null) {
                "Measured"
            } else {
                when (currentSv?.scaleSource) {
                    ScaleSource.USER_REFERENCE_DIM -> "Reference-scaled"
                    ScaleSource.ARCORE_DEPTH_API -> "Depth-estimated"
                    ScaleSource.CATEGORY_PRIOR_ESTIMATE -> "Category-estimated"
                    else -> "Scale-uncertain"
                }
            }
            val json = if (activeRecord != null) {
                JSONObject(MeasurementHistoryDb.toJson(activeRecord!!)).apply {
                    put("app_package", packageName)
                    put("mode", initialSel.activeMode.name)
                    put("scale_indicator", scaleIndicator)
                    put("measurement_method", tvMethod.text.toString())
                    put("scale_confidence", tvScaleConfidence.text.toString())
                    put("scale_uncertain", currentSv?.scaleIsUncertain ?: false)
                    put("scale_source", (if (initialSel.activeMode == ReconstructionMode.ARCORE_MULTIVIEW_F3) ScaleSource.ARCORE_MULTIVIEW_METRIC else currentSv?.scaleSource)?.name)
                    put("volumetric_divisor", volumetricDivisor.toDouble())
                    put("volumetric_vs_mass_note", "Volumetric weight is dimensional shipping weight ((L*W*H)/divisor), not physical scale mass.")
                }.toString(2)
            } else {
                val sv = currentSv ?: return@setOnClickListener
                val priorM = SingleViewSolver3D.computeVolumetricMetrics(sv.priorRefDimsCm, volumetricDivisor)
                JSONObject().apply {
                    put("app_package", packageName)
                    put("category", initialSel.category)
                    put("mode", ReconstructionMode.SINGLE_VIEW_F4.name)
                    put("scale_indicator", scaleIndicator)
                    put("measurement_method", tvMethod.text.toString())
                    put("scale_confidence", tvScaleConfidence.text.toString())
                    put("scale_uncertain", true)
                    put("scale_source", sv.scaleSource.name)
                    put("volumetric_divisor", volumetricDivisor.toDouble())
                    put("aspect_ratios", JSONArray(sv.aspectRatios.map { it.toDouble() }))
                    if (priorM != null) {
                        put("prior_estimate_unverified", JSONObject().apply {
                            put("length_cm", priorM.lengthCm.toDouble())
                            put("width_cm", priorM.widthCm.toDouble())
                            put("height_cm", priorM.heightCm.toDouble())
                            put("volume_cm3", priorM.volumeCm3.toDouble())
                            put("volumetric_weight_kg", priorM.volWeightKg.toDouble())
                        })
                    }
                    put("reprojection_error_px", sv.reprojectionErrorPx.toDouble())
                    put("volumetric_vs_mass_note", "Volumetric weight is dimensional shipping weight ((L*W*H)/divisor), not physical scale mass.")
                }.toString(2)
            }
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("3D Measurement JSON", json))
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_SUBJECT, "${initialSel.category} 3D Measurement")
                putExtra(Intent.EXTRA_TEXT, json)
            }
            Toast.makeText(this, "JSON copied to clipboard", Toast.LENGTH_SHORT).show()
            startActivity(Intent.createChooser(shareIntent, "Export Measurement JSON"))
        }

        dialog.show()
    }

    private fun showArDivisorDialog(onUpdated: () -> Unit) {
        val options = arrayOf("5000 (Standard Air / DHL)", "4000 (FedEx / Dense Express)", "6000 (Road / Sea Freight)", "Custom divisor...")
        AlertDialog.Builder(this)
            .setTitle("Shipping Volumetric Divisor (cm³/kg)")
            .setItems(options) { _, which ->
                when (which) {
                    0 -> updateArDivisor(5000f, onUpdated)
                    1 -> updateArDivisor(4000f, onUpdated)
                    2 -> updateArDivisor(6000f, onUpdated)
                    else -> {
                        val input = EditText(this).apply {
                            inputType = android.text.InputType.TYPE_CLASS_NUMBER
                            setText(volumetricDivisor.toInt().toString())
                        }
                        AlertDialog.Builder(this)
                            .setTitle("Custom Divisor (e.g. 5000)")
                            .setView(input)
                            .setPositiveButton("Apply") { _, _ ->
                                val d = input.text.toString().toFloatOrNull()?.coerceIn(500f, 20000f) ?: 5000f
                                updateArDivisor(d, onUpdated)
                            }
                            .setNegativeButton("Cancel", null)
                            .show()
                    }
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun updateArDivisor(div: Float, onUpdated: () -> Unit) {
        volumetricDivisor = div
        overlayView.volumetricDivisor = div
        getSharedPreferences("boxdim_ar_prefs", MODE_PRIVATE).edit().putFloat("divisor", div).apply()
        onUpdated()
    }

    private fun tryHitTestBoxDistance(frame: com.google.ar.core.Frame): Float? {
        val center = tracker.getSelectedBoxViewCenter() ?: Pair(0.5f, 0.5f)
        val xPx = center.first * viewportWidth
        val yPx = center.second * viewportHeight
        return try {
            val hits = frame.hitTest(xPx, yPx)
            for (h in hits) {
                val trackable = h.trackable
                if ((trackable is Plane || trackable is Point) && h.distance in 0.15f..3.20f) {
                    return h.distance
                }
            }
            null
        } catch (_: Exception) {
            null
        }
    }

    private fun showHistorySheet() {
        val dialog = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_ar_history, null)
        dialog.setContentView(view)

        val container = view.findViewById<LinearLayout>(R.id.arHistoryListContainer)
        fun populate() {
            container.removeAllViews()
            val items = historyDb.listRecent()
            if (items.isEmpty()) {
                container.addView(TextView(this).apply {
                    text = "No saved measurements yet."
                    setTextColor(0xFF5C6570.toInt())
                    textSize = 14f
                    setPadding(8, 24, 8, 24)
                })
                return
            }
            for (m in items) {
                val card = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setBackgroundResource(R.drawable.bg_light_card)
                    setPadding(32, 24, 32, 24)
                    val lp = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    )
                    lp.bottomMargin = 16
                    layoutParams = lp
                }
                card.addView(TextView(this).apply {
                    text = "${m.category} · ${String.format("%.1f × %.1f × %.1f cm", m.lengthCm, m.widthCm, m.heightCm)}"
                    setTextColor(0xFF1E242B.toInt())
                    textSize = 15f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                })
                card.addView(TextView(this).apply {
                    text = String.format("Volume: %,.0f cm³ · Vol Weight: %.2f kg · %d views", m.volumeCm3, m.volWeightKg, m.usableViews)
                    setTextColor(0xFF5C6570.toInt())
                    textSize = 12.5f
                })
                container.addView(card)
            }
        }
        populate()

        view.findViewById<Button>(R.id.btnArClearHistory).setOnClickListener {
            historyDb.clearAll()
            populate()
        }
        dialog.show()
    }

    private fun queryRearSensorOrientation(): Int {
        return try {
            val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (cid in cm.cameraIdList) {
                val c = cm.getCameraCharacteristics(cid)
                if (c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) {
                    return c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                }
            }
            90
        } catch (_: Exception) {
            90
        }
    }

    @Suppress("DEPRECATION")
    private fun currentDisplayRotation(): Int {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display?.rotation ?: Surface.ROTATION_0
        } else {
            windowManager.defaultDisplay.rotation
        }
    }

    private fun currentDisplayRotationDeg(): Int {
        return when (currentDisplayRotation()) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
    }
}
