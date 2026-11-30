package com.boxdim.parcel3d.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.boxdim.parcel3d.*
import androidx.compose.foundation.clickable
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.graphics.PathEffect
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

@Composable
fun HomeScreen(
    recentRecords: List<SavedMeasurement>,
    calib: CalibratedIntrinsics?,
    modelReady: Boolean,
    onScanPackage: () -> Unit,
    onQuickMeasure: () -> Unit,
    onOpenCalibration: () -> Unit,
    onOpenHistory: () -> Unit,
    onOpenSettings: () -> Unit = {}
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(ParcelBg)
    ) {
        // Compact Professional Logistics Header
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(Brush.verticalGradient(listOf(Color(0xFF0F294A), ParcelBlue)))
                .statusBarsPadding()
                .padding(horizontal = 18.dp, vertical = 18.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column {
                        Text("Parcel3D", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = Color.White)
                        Text(
                            "Offline Volumetric Dimensioning",
                            fontSize = 12.sp,
                            color = Color.White.copy(alpha = 0.78f)
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = Color(0xFF10B981).copy(alpha = 0.22f)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Icon(Icons.Default.CloudOff, null, tint = Color(0xFFA7F3D0), modifier = Modifier.size(12.dp))
                                Text("Offline", color = Color(0xFFA7F3D0), fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                            }
                        }
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = Color.White.copy(alpha = 0.14f)
                        ) {
                            Text(
                                if (modelReady) "ONNX Ready" else "Loading…",
                                color = Color.White,
                                fontSize = 11.sp,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                            )
                        }
                        IconButton(onClick = onOpenSettings, modifier = Modifier.size(32.dp)) {
                            Icon(Icons.Default.Settings, "Settings", tint = Color.White, modifier = Modifier.size(18.dp))
                        }
                    }
                }

                // Primary & Secondary Scan Actions
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(
                        onClick = onScanPackage,
                        modifier = Modifier.weight(1.35f).height(50.dp),
                        shape = RoundedCornerShape(14.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = ParcelBlue)
                    ) {
                        Icon(Icons.Default.ViewInAr, null, modifier = Modifier.size(20.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Scan Package", fontWeight = FontWeight.Bold)
                    }
                    OutlinedButton(
                        onClick = onQuickMeasure,
                        modifier = Modifier.weight(1f).height(50.dp),
                        shape = RoundedCornerShape(14.dp),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)
                    ) {
                        Icon(Icons.Default.CameraAlt, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Quick Measure", fontSize = 13.sp)
                    }
                }
            }
        }

        // Compact Device & Calibration Strip
        Surface(
            color = ParcelSurface,
            shadowElevation = 1.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                val calTxt = if (calib != null) "Camera2 fx=${"%.0f".format(calib.fx)}px" else "Intrinsics pending"
                Text("Redmi Note 12 • Custom VIO • $calTxt", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                TextButton(onClick = onOpenCalibration, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("Calibrate", fontSize = 12.sp)
                }
            }
        }

        // Recent Measurements Section
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Recent Measurements", style = MaterialTheme.typography.titleMedium)
            if (recentRecords.isNotEmpty()) {
                TextButton(onClick = onOpenHistory) { Text("View all (${recentRecords.size})") }
            }
        }

        if (recentRecords.isEmpty()) {
            Box(
                modifier = Modifier.fillMaxWidth().weight(1f).padding(24.dp),
                contentAlignment = Alignment.Center
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Default.Inventory2, null, tint = ParcelBlue.copy(alpha = 0.45f), modifier = Modifier.size(48.dp))
                    Text("No measurements yet", style = MaterialTheme.typography.titleMedium)
                    Text(
                        "Tap Scan Package for multi-view VIO measurement or Quick Measure for single-view cuboid check.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxWidth().weight(1f).padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(recentRecords.take(8)) { r ->
                    MeasurementRowCard(r)
                }
            }
        }
    }
}

@Composable
private fun MeasurementRowCard(r: SavedMeasurement, onClick: (() -> Unit)? = null) {
    Card(
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(containerColor = ParcelSurface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
        modifier = Modifier
            .fillMaxWidth()
            .then(if (onClick != null) Modifier.clickable { onClick() } else Modifier)
    ) {
        Row(modifier = Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.Widgets, null, tint = ParcelBlue, modifier = Modifier.size(26.dp))
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                val l = r.lengthCm
                val w = r.widthCm
                val h = r.heightCm
                Text(
                    if (l != null && w != null && h != null) "${"%.1f".format(l)} × ${"%.1f".format(w)} × ${"%.1f".format(h)} cm"
                    else "${r.state} (No metric scale)",
                    style = MaterialTheme.typography.titleMedium,
                    color = ParcelBlue
                )
                Text("${r.category} • Views: ${r.usableViews}", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            val vw = r.volWeightKg
            if (vw != null && vw > 0f) {
                Text("${"%.2f".format(vw)} kg", style = MaterialTheme.typography.titleMedium, color = ParcelSuccess)
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Results3DScreen(
    result: ParcelMeasurementResult?,
    onUpdateActualWeight: (Float?) -> Unit = {},
    onContinueScan: () -> Unit = {},
    onSwitchToMultiView: () -> Unit = {},
    onSave: () -> Unit,
    onExportJson: () -> Unit,
    onRescan: () -> Unit = {},
    onBack: () -> Unit
) {
    var yaw by remember { mutableFloatStateOf(0.45f) }
    var pitch by remember { mutableFloatStateOf(0.35f) }
    var zoom by remember { mutableFloatStateOf(1.0f) }
    var showScaleWeightDialog by remember { mutableStateOf(false) }
    var scaleWeightText by remember(result?.id) { mutableStateOf(result?.actualWeightKg?.toString() ?: "") }

    val stateColor = when (result?.resultState) {
        ResultState.MEASUREMENT_SUCCESSFUL -> ParcelSuccess
        ResultState.MEASURING, ResultState.METRIC_CALIBRATION_REQUIRED, ResultState.LOW_CONFIDENCE_RESCAN -> ParcelWarning
        ResultState.UNSUPPORTED_GEOMETRY, null -> ParcelError
    }
    val stateLabel = result?.resultState?.displayLabel ?: "Unsupported object geometry"

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Measurement Result", fontSize = 18.sp, fontWeight = FontWeight.Bold)
                        if (result != null) {
                            Text(result.method, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                },
                navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = {
                    if (result != null) {
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = stateColor.copy(alpha = 0.14f),
                            modifier = Modifier.padding(end = 12.dp)
                        ) {
                            Text(
                                stateLabel,
                                color = stateColor,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                            )
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = ParcelSurface)
            )
        }
    ) { padding ->
        if (result == null) {
            Box(Modifier.fillMaxSize().padding(padding), contentAlignment = Alignment.Center) {
                Text("No measurement captured yet.")
            }
            return@Scaffold
        }

        val showCuboid = result.resultState != ResultState.UNSUPPORTED_GEOMETRY &&
            (result.vertices3dMeters != null || result.aspectRatios != null || result.lengthCm != null)
        val hardRejs = result.qualityFlags.filter { it.isHardRejection }
        val warnings = result.qualityFlags.filter { !it.isHardRejection }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .background(ParcelBg)
                .verticalScroll(rememberScrollState())
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // MAIN: Interactive 3D Cuboid with Rotate, Zoom, Reset, Visible vs Hidden Edge Distinction
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface)) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            if (showCuboid) "Interactive 3D Cuboid (drag to rotate)" else "3D Model Unavailable",
                            style = MaterialTheme.typography.labelMedium,
                            color = ParcelBlue
                        )
                        if (showCuboid) {
                            Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
                                IconButton(onClick = { zoom = (zoom - 0.2f).coerceIn(0.6f, 2.2f) }, modifier = Modifier.size(28.dp)) {
                                    Icon(Icons.Default.ZoomOut, "Zoom Out", modifier = Modifier.size(16.dp))
                                }
                                Text("${"%.1f".format(zoom)}x", fontSize = 11.sp, fontFamily = FontFamily.Monospace)
                                IconButton(onClick = { zoom = (zoom + 0.2f).coerceIn(0.6f, 2.2f) }, modifier = Modifier.size(28.dp)) {
                                    Icon(Icons.Default.ZoomIn, "Zoom In", modifier = Modifier.size(16.dp))
                                }
                                TextButton(
                                    onClick = { yaw = 0.45f; pitch = 0.35f; zoom = 1.0f },
                                    contentPadding = PaddingValues(horizontal = 6.dp, vertical = 0.dp)
                                ) { Text("Reset", fontSize = 11.sp) }
                            }
                        }
                    }

                    if (!showCuboid) {
                        Box(Modifier.fillMaxWidth().height(150.dp), contentAlignment = Alignment.Center) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Icon(Icons.Default.ErrorOutline, null, tint = ParcelError, modifier = Modifier.size(36.dp))
                                Text(
                                    result.rejectionReason ?: "No reliable cuboid could be reconstructed.",
                                    color = ParcelError,
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            }
                        }
                    } else {
                        Canvas(
                            modifier = Modifier.fillMaxWidth().height(235.dp).pointerInput(Unit) {
                                detectDragGestures { change, drag ->
                                    change.consume()
                                    yaw += drag.x * 0.01f
                                    pitch = (pitch + drag.y * 0.01f).coerceIn(-1.2f, 1.2f)
                                }
                            }
                        ) {
                            val cy = cos(yaw); val sy = sin(yaw); val cp = cos(pitch); val sp = sin(pitch)
                            val verts = result.vertices3dMeters
                            val rotZ = FloatArray(8)
                            val pts2: Array<Offset> = if (verts != null && verts.size == 8) {
                                var cx = 0f; var cy0 = 0f; var cz = 0f
                                for (v in verts) { cx += v[0]; cy0 += v[1]; cz += v[2] }
                                cx /= 8f; cy0 /= 8f; cz /= 8f
                                var maxR = 0.05f
                                for (v in verts) {
                                    maxR = max(maxR, kotlin.math.abs(v[0] - cx))
                                    maxR = max(maxR, kotlin.math.abs(v[1] - cy0))
                                    maxR = max(maxR, kotlin.math.abs(v[2] - cz))
                                }
                                val scale = size.minDimension * 0.34f * zoom / maxR
                                Array(8) { i ->
                                    val x = verts[i][0] - cx
                                    val y = verts[i][1] - cy0
                                    val z = verts[i][2] - cz
                                    val rx = x * cy - z * sy
                                    val rz = x * sy + z * cy
                                    val ry = y * cp - rz * sp
                                    rotZ[i] = y * sp + rz * cp
                                    Offset(size.width * 0.5f + rx * scale, size.height * 0.5f + ry * scale)
                                }
                            } else {
                                val ar = result.aspectRatios
                                val l = result.lengthCm ?: (ar?.getOrNull(0)?.times(30f) ?: 30f)
                                val w = result.widthCm ?: (ar?.getOrNull(1)?.times(30f) ?: 20f)
                                val h = result.heightCm ?: (ar?.getOrNull(2)?.times(30f) ?: 15f)
                                val maxD = maxOf(l, w, h, 1f)
                                val scale = size.minDimension * 0.42f * zoom / maxD
                                Array(8) { v ->
                                    val x = if ((v and 4) != 0) l * 0.5f else -l * 0.5f
                                    val y = if ((v and 2) != 0) w * 0.5f else -w * 0.5f
                                    val z = if ((v and 1) != 0) h * 0.5f else -h * 0.5f
                                    val rx = x * cy - z * sy
                                    val rz = x * sy + z * cy
                                    val ry = y * cp - rz * sp
                                    rotZ[v] = y * sp + rz * cp
                                    Offset(size.width * 0.5f + rx * scale, size.height * 0.5f + ry * scale)
                                }
                            }
                            val farIdx = rotZ.indices.minByOrNull { rotZ[it] } ?: -1
                            val dash = PathEffect.dashPathEffect(floatArrayOf(10f, 8f), 0f)
                            for (e in CuboidTopology.EDGES_12) {
                                val isHidden = e[0] == farIdx || e[1] == farIdx
                                drawLine(
                                    color = if (isHidden) ParcelBlue.copy(alpha = 0.35f) else ParcelBlue,
                                    start = pts2[e[0]],
                                    end = pts2[e[1]],
                                    strokeWidth = if (isHidden) 3f else 5.5f,
                                    pathEffect = if (isHidden) dash else null
                                )
                            }
                            for (i in 0 until 8) {
                                drawCircle(
                                    color = if (i == farIdx) ParcelBlueAccent.copy(alpha = 0.45f) else ParcelBlueAccent,
                                    radius = if (i == farIdx) 5f else 7.5f,
                                    center = pts2[i]
                                )
                            }
                        }
                        Text(
                            "Solid = visible edges • Dashed = hidden edges",
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }

            // C. AUTOMATIC PHYSICAL DIMENSIONS
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface)) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                        Text("Automatic 3D Dimensions", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                        Text(result.resultState.displayLabel, fontSize = 11.sp, color = stateColor, fontWeight = FontWeight.SemiBold)
                    }

                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Column {
                            Text("Length", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Text(
                                result.lengthCm?.let { "${"%.1f".format(it)} cm" } ?: "—",
                                style = MaterialTheme.typography.titleLarge,
                                color = if (result.lengthCm != null) ParcelBlue else MaterialTheme.colorScheme.onSurfaceVariant,
                                fontWeight = FontWeight.Bold
                            )
                        }
                        Column {
                            Text("Width", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Text(
                                result.widthCm?.let { "${"%.1f".format(it)} cm" } ?: "—",
                                style = MaterialTheme.typography.titleLarge,
                                color = if (result.widthCm != null) ParcelBlue else MaterialTheme.colorScheme.onSurfaceVariant,
                                fontWeight = FontWeight.Bold
                            )
                        }
                        Column {
                            Text("Height", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Text(
                                result.heightCm?.let { "${"%.1f".format(it)} cm" } ?: "—",
                                style = MaterialTheme.typography.titleLarge,
                                color = if (result.heightCm != null) ParcelBlue else MaterialTheme.colorScheme.onSurfaceVariant,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }

                    result.aspectRatios?.let { ar ->
                        Text(
                            "Estimated 3D Proportions (L : W : H) = ${"%.2f".format(ar[0])} : ${"%.2f".format(ar[1])} : ${"%.2f".format(ar[2])}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    when (result.resultState) {
                        ResultState.UNSUPPORTED_GEOMETRY, ResultState.LOW_CONFIDENCE_RESCAN -> {
                            HorizontalDivider()
                            Text(
                                result.rejectionReason ?: "Geometry quality below validated threshold.",
                                color = stateColor,
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                "Hold steady, ensure good lighting and all 8 corners inside the frame, then rescan.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        ResultState.METRIC_CALIBRATION_REQUIRED -> {
                            HorizontalDivider()
                            if (result.method.contains("Method A")) {
                                Text(
                                    "Multi-view metric baseline incomplete (${"%.1f".format(result.baselineMeters * 100f)} / ${"%.0f".format(result.targetBaselineMeters * 100f)} cm • ${result.validKeyframes} keyframes). Continue moving around the parcel for automatic metric dimensions.",
                                    color = ParcelWarning,
                                    style = MaterialTheme.typography.bodySmall
                                )
                                Button(
                                    onClick = onContinueScan,
                                    modifier = Modifier.fillMaxWidth(),
                                    colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue)
                                ) {
                                    Icon(Icons.Default.PlayArrow, null)
                                    Spacer(Modifier.width(6.dp))
                                    Text("Continue Automatic Multi-View Scan")
                                }
                            } else {
                                Text(
                                    "Single-view mode on this device lacks hardware metric depth. Use Multi-View Scan for automatic metric L/W/H.",
                                    color = ParcelWarning,
                                    style = MaterialTheme.typography.bodySmall
                                )
                                Button(
                                    onClick = onSwitchToMultiView,
                                    modifier = Modifier.fillMaxWidth(),
                                    colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue)
                                ) {
                                    Icon(Icons.Default.ViewInAr, null)
                                    Spacer(Modifier.width(6.dp))
                                    Text("Switch to Multi-View Scan")
                                }
                            }
                        }
                        else -> {}
                    }
                }
            }

            // D. AUTOMATIC SHIPPING CALCULATIONS
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface)) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Shipping Calculations", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Text("Volume (L × W × H):")
                        Text(
                            result.volumeCm3?.let { "${"%.0f".format(it)} cm³" } ?: result.resultState.displayLabel,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Text("Volumetric Weight (/ ${result.volumetricDivisor}):")
                        Text(
                            result.volumetricWeightKg?.let { "${"%.3f".format(it)} kg" } ?: result.resultState.displayLabel,
                            fontWeight = FontWeight.Bold,
                            color = if (result.volumetricWeightKg != null) ParcelSuccess else ParcelWarning
                        )
                    }
                    val act = result.actualWeightKg
                    val vw = result.volumetricWeightKg
                    if (act != null && act > 0f && vw != null) {
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("Verified Scale Mass:")
                            Text("${"%.3f".format(act)} kg", fontWeight = FontWeight.Medium)
                        }
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("Chargeable Weight:")
                            Text(
                                "${"%.3f".format(max(act, vw))} kg (${if (vw > act) "Volumetric" else "Actual"})",
                                fontWeight = FontWeight.Bold,
                                color = ParcelBlue
                            )
                        }
                    }
                    if (result.resultState == ResultState.MEASUREMENT_SUCCESSFUL) {
                        TextButton(
                            onClick = { showScaleWeightDialog = true },
                            contentPadding = PaddingValues(horizontal = 0.dp, vertical = 2.dp)
                        ) {
                            Icon(Icons.Default.Scale, null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(if (act != null) "Update Verified Scale Mass" else "Add Verified Scale Mass (Optional)", fontSize = 12.sp)
                        }
                    }
                }
            }

            if (showScaleWeightDialog) {
                AlertDialog(
                    onDismissRequest = { showScaleWeightDialog = false },
                    title = { Text("Verified Scale Mass (Optional)") },
                    text = {
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("Enter actual mass only if measured on a physical weighing scale.", style = MaterialTheme.typography.bodySmall)
                            OutlinedTextField(
                                value = scaleWeightText,
                                onValueChange = { scaleWeightText = it },
                                label = { Text("Actual Mass (kg)") },
                                singleLine = true,
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                    },
                    dismissButton = { TextButton(onClick = { showScaleWeightDialog = false }) { Text("Cancel") } },
                    confirmButton = {
                        TextButton(onClick = {
                            onUpdateActualWeight(scaleWeightText.toFloatOrNull())
                            showScaleWeightDialog = false
                        }) { Text("Save") }
                    }
                )
            }

            // E. CAMERA-TO-OBJECT DISTANCE
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface)) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                        Text("Camera Distance", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                        Text(
                            if (result.cameraDistanceIsMetric) "METRIC" else "RELATIVE / UNAVAILABLE",
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (result.cameraDistanceIsMetric) ParcelSuccess else ParcelWarning
                        )
                    }
                    Text(
                        result.cameraDistanceCm?.let { "${"%.1f".format(it)} cm" } ?: "Unavailable — requires verified metric scale",
                        style = MaterialTheme.typography.titleLarge,
                        color = if (result.cameraDistanceCm != null) ParcelBlue else ParcelWarning,
                        fontWeight = FontWeight.Bold
                    )
                    Text("Method: ${result.cameraDistanceMethod}", style = MaterialTheme.typography.bodySmall)
                    Text("Scale Source: ${result.scaleSource} • Confidence: ${"%.0f".format(result.cameraDistanceConf * 100f)}%", style = MaterialTheme.typography.bodySmall)
                }
            }

            // F. MEASUREMENT DIAGNOSTICS
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface)) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Measurement Diagnostics", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    Text("Detection Conf: ${"%.1f".format(result.detectionConf * 100f)}% • Corner Vis: ${"%.1f".format(result.visMean * 100f)}%")
                    Text("Corner Localization: ${"%.1f".format(result.cornerLocalizationConf * 100f)}% • Edge Support: ${"%.1f".format(result.edgeSupportMean * 100f)}%")
                    Text("Reprojection Error: ${"%.1f".format(result.reprojectionResidualPx)} px • Scale Conf: ${"%.0f".format(result.metricScaleConfidence * 100f)}%")
                    Text("VIO Baseline: ${"%.1f".format(result.baselineMeters * 100f)} cm • Keyframes: ${result.validKeyframes} • Inference: ${"%.0f".format(result.inferenceMs)} ms")
                    if (hardRejs.isNotEmpty()) {
                        Text("Hard Rejections: ${hardRejs.joinToString { it.name }}", color = ParcelError, fontSize = 12.sp)
                    }
                    if (warnings.isNotEmpty()) {
                        Text("Warnings: ${warnings.joinToString { it.name }}", color = ParcelWarning, fontSize = 12.sp)
                    }
                }
            }

            // G. ACTIONS
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(
                    onClick = onSave,
                    modifier = Modifier.weight(1f),
                    colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue)
                ) {
                    Icon(Icons.Default.Save, null, modifier = Modifier.size(18.dp)); Spacer(Modifier.width(4.dp))
                    Text(if (result.accepted) "Save" else "Save Diag", fontSize = 13.sp)
                }
                OutlinedButton(onClick = onExportJson, modifier = Modifier.weight(1f)) {
                    Icon(Icons.Default.Download, null, modifier = Modifier.size(18.dp)); Spacer(Modifier.width(4.dp)); Text("JSON", fontSize = 13.sp)
                }
                OutlinedButton(onClick = onRescan, modifier = Modifier.weight(1f)) {
                    Icon(Icons.Default.Refresh, null, modifier = Modifier.size(18.dp)); Spacer(Modifier.width(4.dp)); Text("Rescan", fontSize = 13.sp)
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CalibrationScreen(calib: CalibratedIntrinsics?, onRecalibrate: () -> Unit, onBack: () -> Unit) {
    Scaffold(topBar = {
        TopAppBar(title = { Text("Camera Calibration") }, navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { padding ->
        Column(Modifier.fillMaxSize().padding(padding).background(ParcelBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Redmi Note 12 (Camera2 Sensor Intrinsics)", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    if (calib != null) {
                        Text("fx = ${"%.2f".format(calib.fx)} px   fy = ${"%.2f".format(calib.fy)} px")
                        Text("cx = ${"%.2f".format(calib.cx)} px   cy = ${"%.2f".format(calib.cy)} px")
                        Text("Distortion: [${calib.distortion.joinToString(", ") { "%.4f".format(it) }}]", fontSize = 12.sp)
                        Text("Frame: ${calib.imgW} × ${calib.imgH} • Orient: ${calib.sensorOrientationDeg}°")
                        Text("Principal Point Fallback: ${if (calib.principalPointNominalFallback) "Yes (HAL cx=0)" else "No"}")
                        Text("Source: ${calib.sourceDescription}")
                    } else Text("Loading intrinsics...")
                }
            }
            Button(onClick = onRecalibrate, colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue)) {
                Icon(Icons.Default.Refresh, null); Spacer(Modifier.width(8.dp)); Text("Refresh Sensor Calibration")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HistoryScreen(
    records: List<SavedMeasurement>,
    onDelete: (Long) -> Unit = {},
    onClearAll: () -> Unit = {},
    onBack: () -> Unit
) {
    var selected by remember { mutableStateOf<SavedMeasurement?>(null) }
    val fmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US) }

    Scaffold(topBar = {
        TopAppBar(
            title = { Text("Measurement History (${records.size})") },
            navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
            actions = {
                if (records.isNotEmpty()) {
                    TextButton(onClick = onClearAll) { Text("Clear All", color = ParcelError) }
                }
            }
        )
    }) { padding ->
        if (records.isEmpty()) {
            Box(Modifier.fillMaxSize().padding(padding), contentAlignment = Alignment.Center) { Text("No saved measurements yet.") }
        } else {
            LazyColumn(Modifier.fillMaxSize().padding(padding).background(ParcelBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(records) { r -> MeasurementRowCard(r, onClick = { selected = r }) }
            }
        }
    }

    selected?.let { r ->
        AlertDialog(
            onDismissRequest = { selected = null },
            title = { Text("Measurement #${r.id}") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Method: ${r.category}")
                    val l = r.lengthCm
                    val w = r.widthCm
                    val h = r.heightCm
                    Text(
                        if (l != null && w != null && h != null) "Dimensions: ${"%.1f".format(l)} × ${"%.1f".format(w)} × ${"%.1f".format(h)} cm"
                        else "Dimensions: Unavailable (null)"
                    )
                    r.volumeCm3?.let { Text("Volume: ${"%.0f".format(it)} cm³") }
                    r.volWeightKg?.let { Text("Volumetric Weight: ${"%.3f".format(it)} kg") }
                    Text("Usable Views: ${r.usableViews}")
                    Text("Status: ${r.state}")
                    Text("Captured: ${fmt.format(Date(r.timestamp))}")
                }
            },
            dismissButton = {
                TextButton(onClick = { onDelete(r.id); selected = null }) { Text("Delete", color = ParcelError) }
            },
            confirmButton = { TextButton(onClick = { selected = null }) { Text("Close") } }
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsAboutScreen(
    settings: AppSettings,
    diagnosticMode: Boolean = false,
    onToggleDiagnostic: () -> Unit = {},
    onUpdate: (AppSettings) -> Unit,
    onBack: () -> Unit
) {
    Scaffold(topBar = {
        TopAppBar(title = { Text("Settings & About") }, navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { padding ->
        Column(Modifier.fillMaxSize().padding(padding).background(ParcelBg).verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Volumetric Weight Divisor", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    Text("L × W × H / ${settings.volumetricDivisor} (standard air/courier = 5000)", style = MaterialTheme.typography.bodyMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(4000, 5000, 6000).forEach { div ->
                            FilterChip(
                                selected = settings.volumetricDivisor == div,
                                onClick = { onUpdate(settings.copy(volumetricDivisor = div)) },
                                label = { Text("$div") }
                            )
                        }
                    }
                }
            }
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Quality Gate & Camera Settings", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    Text("Detection Confidence: ${"%.2f".format(settings.detConfThresh)}")
                    Slider(value = settings.detConfThresh, onValueChange = { onUpdate(settings.copy(detConfThresh = it)) }, valueRange = 0.15f..0.70f)
                    Text("Min Corner Visibility: ${"%.2f".format(settings.minCornerVis)}")
                    Slider(value = settings.minCornerVis, onValueChange = { onUpdate(settings.copy(minCornerVis = it)) }, valueRange = 0.20f..0.75f)
                    Text("Min VIO Baseline: ${"%.0f".format(settings.minBaselineM * 100f)} cm")
                    Slider(value = settings.minBaselineM, onValueChange = { onUpdate(settings.copy(minBaselineM = it)) }, valueRange = 0.05f..0.25f)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                        Text("Diagnostic Overlay & Logs")
                        Switch(checked = diagnosticMode, onCheckedChange = { onToggleDiagnostic() })
                    }
                }
            }
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Privacy & Offline Status", style = MaterialTheme.typography.titleMedium, color = ParcelSuccess)
                    Text("• 100% Offline: Zero INTERNET permission in AndroidManifest.xml")
                    Text("• All neural inference runs locally on Snapdragon 685 CPU")
                    Text("• Measurements saved locally in SQLite & Downloads/Parcel3D JSON")
                }
            }
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = ParcelSurface), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Parcel3D v3.2.0-offline", style = MaterialTheme.typography.titleMedium, color = ParcelBlue)
                    Text("• Detector: yolo11n_parcel_320.onnx (10.05 MB)")
                    Text("• Geometry: v1_class_agnostic_224.onnx (16.37 MB)")
                    Text("• Edge Evidence: Sobel gradient + local corner refinement")
                    Text("• VIO: Custom Redmi Visual-Inertial Odometry (No ARCore)")
                }
            }
        }
    }
}
