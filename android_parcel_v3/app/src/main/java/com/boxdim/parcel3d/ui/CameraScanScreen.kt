package com.boxdim.parcel3d.ui

import android.graphics.Bitmap
import android.graphics.Matrix
import android.view.ViewGroup
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.boxdim.parcel3d.*
import java.util.concurrent.Executors
import kotlin.math.max

@Composable
fun CameraScanScreen(
    isMethodA: Boolean,
    vm: ParcelMeasureViewModel,
    onSwitchMode: (Boolean) -> Unit,
    onBack: () -> Unit
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val live by vm.live.collectAsState()
    val isPaused by vm.isPaused.collectAsState()
    val isScanningA by vm.isScanningA.collectAsState()
    val diagMode by vm.diagnosticMode.collectAsState()
    val diagCrop by vm.diagCropBitmap.collectAsState()
    val settings by vm.settings.collectAsState()
    var showRefDialog by remember { mutableStateOf(false) }
    var refDistText by remember { mutableStateOf(settings.singleViewRefDistanceCm?.toString() ?: "") }
    val executor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) { onDispose { executor.shutdown() } }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        // Full-screen CameraX Preview (4:3 matched with ImageAnalysis)
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { c ->
                val pv = PreviewView(c).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                val future = ProcessCameraProvider.getInstance(c)
                future.addListener({
                    val provider = future.get()
                    @Suppress("DEPRECATION")
                    val preview = Preview.Builder()
                        .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                        .build()
                        .also { it.surfaceProvider = pv.surfaceProvider }
                    @Suppress("DEPRECATION")
                    val analysis = ImageAnalysis.Builder()
                        .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()
                    analysis.setAnalyzer(executor) { proxy ->
                        try {
                            val raw = proxy.toBitmap()
                            val rot = proxy.imageInfo.rotationDegrees
                            val upright = if (rot != 0) {
                                val m = Matrix().apply { postRotate(rot.toFloat()) }
                                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also {
                                    if (it !== raw) raw.recycle()
                                }
                            } else raw
                            vm.processCameraFrame(upright, proxy.imageInfo.timestamp, rot)
                            upright.recycle()
                        } catch (_: Exception) {
                        } finally {
                            proxy.close()
                        }
                    }
                    provider.unbindAll()
                    provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                }, ContextCompat.getMainExecutor(c))
                pv
            }
        )

        // Exact FILL_CENTER Coordinate Mapping Overlay
        Canvas(modifier = Modifier.fillMaxSize()) {
            val fw = live.frameWidth.coerceAtLeast(1).toFloat()
            val fh = live.frameHeight.coerceAtLeast(1).toFloat()
            val scale = max(size.width / fw, size.height / fh)
            val offX = (size.width - fw * scale) * 0.5f
            val offY = (size.height - fh * scale) * 0.5f

            fun mapPt(x: Float, y: Float) = Offset(x * scale + offX, y * scale + offY)

            live.detectionBox?.let { b ->
                val tl = mapPt(b.left, b.top)
                val br = mapPt(b.right, b.bottom)
                drawRect(
                    color = Color(0xFF38BDF8),
                    topLeft = tl,
                    size = Size(br.x - tl.x, br.y - tl.y),
                    style = Stroke(width = 3.5f)
                )
            }

            val corners = live.cornersPx
            val vis = live.visProb
            val evid = live.edgeEvidence
            if (corners != null && live.topoValid) {
                val dash = PathEffect.dashPathEffect(floatArrayOf(12f, 10f), 0f)
                for (ei in 0 until 12) {
                    val e = CuboidTopology.EDGES_12[ei]
                    val p1 = mapPt(corners[e[0]][0], corners[e[0]][1])
                    val p2 = mapPt(corners[e[1]][0], corners[e[1]][1])
                    val isVis = evid?.isEdgeVisible?.getOrNull(ei) ?: true
                    drawLine(
                        color = if (isVis) Color(0xFF00E676) else Color(0xAAFFFFFF),
                        start = p1,
                        end = p2,
                        strokeWidth = if (isVis) 5.5f else 3f,
                        pathEffect = if (isVis) null else dash
                    )
                }
                for (k in 0 until 8) {
                    val p = mapPt(corners[k][0], corners[k][1])
                    val v = vis?.getOrNull(k) ?: 1f
                    val col = when {
                        v >= 0.7f -> Color(0xFF00E676)
                        v >= 0.35f -> Color(0xFFFFC107)
                        else -> Color(0xFFFF5252)
                    }
                    drawCircle(color = Color.Black.copy(alpha = 0.6f), radius = 12f, center = p)
                    drawCircle(color = col, radius = 8.5f, center = p)
                }
            }
        }

        // Top Dark Translucent HUD
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier.size(40.dp).background(Color.Black.copy(alpha = 0.55f), CircleShape)
                ) {
                    Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back", tint = Color.White)
                }

                // Mode Switcher Pill
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = Color.Black.copy(alpha = 0.65f)
                ) {
                    Row(modifier = Modifier.padding(4.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        FilterChip(
                            selected = isMethodA,
                            onClick = { onSwitchMode(true) },
                            label = { Text("Multi-View VIO", fontSize = 12.sp) }
                        )
                        FilterChip(
                            selected = !isMethodA,
                            onClick = { onSwitchMode(false) },
                            label = { Text("Single-View", fontSize = 12.sp) }
                        )
                    }
                }

                FilledTonalIconButton(
                    onClick = { vm.toggleDiagnosticMode() },
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = if (diagMode) ParcelBlue else Color.Black.copy(alpha = 0.55f),
                        contentColor = Color.White
                    )
                ) {
                    Icon(Icons.Default.BugReport, "Diagnostic Mode")
                }
            }

            // Compact Guidance & Telemetry Banner
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = Color.Black.copy(alpha = 0.65f),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                        Text(live.guidanceText, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1f))
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                            live.trackId?.let { tid ->
                                val held = live.trackMissedFrames > 0
                                Surface(
                                    shape = RoundedCornerShape(6.dp),
                                    color = if (held) Color(0x66F59E0B) else Color(0x6610B981)
                                ) {
                                    Text(
                                        text = if (held) "$tid HOLD(${live.trackMissedFrames})" else tid,
                                        color = if (held) Color(0xFFFDE68A) else Color(0xFFA7F3D0),
                                        fontSize = 10.sp,
                                        fontFamily = FontFamily.Monospace,
                                        fontWeight = FontWeight.Bold,
                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                    )
                                }
                            }
                            Text(
                                "${"%.0f".format(live.yoloMs + live.cornerMs)}ms",
                                color = Color(0xFF38BDF8),
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                    }
                    if (isMethodA) {
                        Text(
                            "VIO ${"%.1f".format(live.vioBaselineM * 100f)}cm • KF ${live.vioKeyframes} • ${if (live.vioStationary) "ZUPT" else "TRACKING"}",
                            color = Color(0xFFCBD5E1),
                            fontSize = 11.sp
                        )
                    }
                    if (live.qualityFlags.isNotEmpty()) {
                        Text(
                            live.qualityFlags.joinToString(" • ") { it.name },
                            color = Color(0xFFFCA5A5),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }

            // Internal Diagnostic Panel (What the model actually sees)
            if (diagMode) {
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = Color(0xE60F172A),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(modifier = Modifier.padding(10.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        diagCrop?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "V1 224x224 Crop",
                                modifier = Modifier.size(84.dp)
                            )
                        }
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                "Frame ${live.frameWidth}x${live.frameHeight} rot=${live.rotationDeg}° | YOLO=${"%.2f".format(live.detectionConf)}",
                                color = Color(0xFF93C5FD),
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace
                            )
                            Text(
                                "Topo=${live.topoValid} | EdgeEvid=${"%.2f".format(live.edgeEvidence?.meanVisibleSupport ?: 0f)} | Blur=${"%.0f".format(live.blurScore)}",
                                color = Color.White,
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace
                            )
                            live.rawCornersPx?.let { rc ->
                                val vis = live.visProb
                                Text(
                                    "C0(${rc[0][0].toInt()},${rc[0][1].toInt()} v=${"%.2f".format(vis?.get(0) ?: 0f)}) " +
                                        "C4(${rc[4][0].toInt()},${rc[4][1].toInt()} v=${"%.2f".format(vis?.get(4) ?: 0f)})",
                                    color = Color(0xFF86EFAC),
                                    fontSize = 10.sp,
                                    fontFamily = FontFamily.Monospace
                                )
                            }
                            live.rejectionReason?.let {
                                Text("Reject: $it", color = Color(0xFFFCA5A5), fontSize = 10.sp, fontFamily = FontFamily.Monospace)
                            }
                        }
                    }
                }
            }
        }

        // Bottom Camera Action Bar
        Surface(
            color = Color(0xE60B1220),
            modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth()
        ) {
            Row(
                modifier = Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 16.dp, vertical = 14.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                IconButton(
                    onClick = { vm.togglePause() },
                    modifier = Modifier.size(46.dp).background(Color.White.copy(alpha = 0.12f), CircleShape)
                ) {
                    Icon(if (isPaused) Icons.Default.PlayArrow else Icons.Default.Pause, "Pause", tint = Color.White)
                }

                Button(
                    onClick = {
                        if (isMethodA && !isScanningA) vm.startMethodAScan()
                        else vm.captureMeasurement(isMethodA)
                    },
                    shape = RoundedCornerShape(28.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue),
                    modifier = Modifier.height(52.dp).widthIn(min = 170.dp)
                ) {
                    Icon(if (isMethodA && !isScanningA) Icons.Default.Videocam else Icons.Default.CameraAlt, null)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        if (isMethodA && !isScanningA) "Start VIO Scan" else "Capture & Measure",
                        fontWeight = FontWeight.SemiBold
                    )
                }

                if (!isMethodA) {
                    IconButton(
                        onClick = { showRefDialog = true },
                        modifier = Modifier.size(46.dp).background(Color.White.copy(alpha = 0.12f), CircleShape)
                    ) {
                        Icon(Icons.Default.Straighten, "Reference Scale", tint = Color.White)
                    }
                } else {
                    IconButton(
                        onClick = { vm.resetScan() },
                        modifier = Modifier.size(46.dp).background(Color.White.copy(alpha = 0.12f), CircleShape)
                    ) {
                        Icon(Icons.Default.Refresh, "Reset", tint = Color.White)
                    }
                }
            }
        }
    }

    if (showRefDialog) {
        AlertDialog(
            onDismissRequest = { showRefDialog = false },
            title = { Text("Reference Distance (cm)") },
            text = {
                OutlinedTextField(
                    value = refDistText,
                    onValueChange = { refDistText = it },
                    label = { Text("Camera-to-box distance (cm), blank = no scale") },
                    singleLine = true
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    vm.updateSettings(settings.copy(singleViewRefDistanceCm = refDistText.toFloatOrNull()))
                    showRefDialog = false
                }) { Text("Apply") }
            },
            dismissButton = {
                TextButton(onClick = { showRefDialog = false }) { Text("Cancel") }
            }
        )
    }
}
