package com.boxdim.parcel3d

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.boxdim.parcel3d.ui.*

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            Parcel3DTheme {
                val vm: ParcelMeasureViewModel = viewModel()
                val screen by vm.screen.collectAsState()
                val history by vm.history.collectAsState()
                val calib by vm.calibration.collectAsState()
                val modelReady by vm.isModelReady.collectAsState()
                val lastResult by vm.lastResult.collectAsState()
                val settings by vm.settings.collectAsState()
                val banner by vm.statusBanner.collectAsState()

                var hasCam by remember {
                    mutableStateOf(
                        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
                    )
                }
                val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                    hasCam = granted
                }
                LaunchedEffect(Unit) {
                    if (!hasCam) launcher.launch(Manifest.permission.CAMERA)
                }

                val showBottomBar = screen in setOf(AppScreen.HOME, AppScreen.HISTORY, AppScreen.SETTINGS_ABOUT)

                Scaffold(
                    bottomBar = {
                        if (showBottomBar) {
                            NavigationBar(containerColor = ParcelSurface) {
                                NavigationBarItem(
                                    selected = screen == AppScreen.HOME,
                                    onClick = { vm.navigate(AppScreen.HOME) },
                                    icon = { Icon(Icons.Default.Home, null) },
                                    label = { Text("Home") }
                                )
                                NavigationBarItem(
                                    selected = false,
                                    onClick = { vm.navigate(AppScreen.METHOD_A_MULTIVIEW) },
                                    icon = { Icon(Icons.Default.ViewInAr, null) },
                                    label = { Text("Scan") }
                                )
                                NavigationBarItem(
                                    selected = screen == AppScreen.HISTORY,
                                    onClick = { vm.navigate(AppScreen.HISTORY) },
                                    icon = { Icon(Icons.Default.History, null) },
                                    label = { Text("History") }
                                )
                                NavigationBarItem(
                                    selected = screen == AppScreen.SETTINGS_ABOUT,
                                    onClick = { vm.navigate(AppScreen.SETTINGS_ABOUT) },
                                    icon = { Icon(Icons.Default.Settings, null) },
                                    label = { Text("Settings") }
                                )
                            }
                        }
                    }
                ) { innerPad ->
                    Box(Modifier.fillMaxSize().padding(innerPad)) {
                        when (screen) {
                            AppScreen.HOME -> HomeScreen(
                                recentRecords = history,
                                calib = calib,
                                modelReady = modelReady,
                                onScanPackage = { vm.navigate(AppScreen.METHOD_A_MULTIVIEW) },
                                onQuickMeasure = { vm.navigate(AppScreen.METHOD_B_SINGLEVIEW) },
                                onOpenCalibration = { vm.navigate(AppScreen.CALIBRATION) },
                                onOpenHistory = { vm.navigate(AppScreen.HISTORY) },
                                onOpenSettings = { vm.navigate(AppScreen.SETTINGS_ABOUT) }
                            )
                            AppScreen.METHOD_A_MULTIVIEW -> if (hasCam) {
                                CameraScanScreen(
                                    isMethodA = true, vm = vm,
                                    onSwitchMode = { vm.navigate(if (it) AppScreen.METHOD_A_MULTIVIEW else AppScreen.METHOD_B_SINGLEVIEW) },
                                    onBack = { vm.navigate(AppScreen.HOME) }
                                )
                            } else PermissionBox { launcher.launch(Manifest.permission.CAMERA) }
                            AppScreen.METHOD_B_SINGLEVIEW -> if (hasCam) {
                                CameraScanScreen(
                                    isMethodA = false, vm = vm,
                                    onSwitchMode = { vm.navigate(if (it) AppScreen.METHOD_A_MULTIVIEW else AppScreen.METHOD_B_SINGLEVIEW) },
                                    onBack = { vm.navigate(AppScreen.HOME) }
                                )
                            } else PermissionBox { launcher.launch(Manifest.permission.CAMERA) }
                            AppScreen.RESULTS_3D -> Results3DScreen(
                                result = lastResult,
                                onUpdateActualWeight = { vm.updateActualWeightKg(it) },
                                onContinueScan = { vm.resumeMethodAScan() },
                                onSwitchToMultiView = {
                                    vm.resetScan()
                                    vm.navigate(AppScreen.METHOD_A_MULTIVIEW)
                                },
                                onSave = { vm.saveLastResultToHistory() },
                                onExportJson = { vm.exportLastResultJson() },
                                onRescan = {
                                    val isA = lastResult?.method?.contains("Method A") ?: true
                                    vm.resetScan()
                                    vm.navigate(if (isA) AppScreen.METHOD_A_MULTIVIEW else AppScreen.METHOD_B_SINGLEVIEW)
                                },
                                onBack = { vm.navigate(AppScreen.HOME) }
                            )
                            AppScreen.CALIBRATION -> CalibrationScreen(
                                calib = calib,
                                onRecalibrate = { vm.recalibrateCamera() },
                                onBack = { vm.navigate(AppScreen.HOME) }
                            )
                            AppScreen.HISTORY -> HistoryScreen(
                                records = history,
                                onDelete = { vm.deleteHistoryItem(it) },
                                onClearAll = { vm.clearAllHistory() },
                                onBack = { vm.navigate(AppScreen.HOME) }
                            )
                            AppScreen.SETTINGS_ABOUT -> {
                                val diag by vm.diagnosticMode.collectAsState()
                                SettingsAboutScreen(
                                    settings = settings,
                                    diagnosticMode = diag,
                                    onToggleDiagnostic = { vm.toggleDiagnosticMode() },
                                    onUpdate = { vm.updateSettings(it) },
                                    onBack = { vm.navigate(AppScreen.HOME) }
                                )
                            }
                        }

                        banner?.let { msg ->
                            Snackbar(
                                modifier = Modifier.align(Alignment.BottomCenter),
                                action = { TextButton(onClick = { vm.clearStatusBanner() }) { Text("OK") } }
                            ) { Text(msg) }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun PermissionBox(onGrant: () -> Unit) {
    Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
        Card {
            Column(
                modifier = Modifier.padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Icon(Icons.Default.CameraAlt, null, modifier = Modifier.size(48.dp), tint = ParcelBlue)
                Text("Camera Permission Required", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Parcel3D runs 100% offline on your Redmi Note 12 camera and motion sensors. No images or data ever leave your device.",
                    style = MaterialTheme.typography.bodyMedium
                )
                Button(onClick = onGrant, colors = ButtonDefaults.buttonColors(containerColor = ParcelBlue)) {
                    Text("Grant Camera Permission")
                }
            }
        }
    }
}
