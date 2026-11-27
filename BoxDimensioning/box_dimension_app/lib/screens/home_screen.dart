import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:sensors_plus/sensors_plus.dart';
import 'package:share_plus/share_plus.dart';

import '../models/dimension_result.dart';
import '../services/api_service.dart';
import '../widgets/cuboid_ar_overlay.dart';
import '../widgets/dimension_card.dart';
import '../widgets/quality_badge.dart';
import 'history_screen.dart';
import 'settings_screen.dart';

class HomeScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  const HomeScreen({super.key, this.cameras = const []});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final _picker = ImagePicker();
  final _apiService = ApiService();

  CameraController? _cameraController;
  bool _isCameraInitialized = false;
  int _selectedCameraIndex = 0;

  final List<DimensionResult> _scanHistory = [];
  DimensionResult? _currentResult;
  bool _isLoading = false;
  String _loadingMessage = 'Processing...';

  // Active World-Anchored 3D Object Tracking State
  bool _isBoxSnapped = false;
  Offset? _arBoxCenter;
  Offset _arDepthOffset = const Offset(45, -35);
  List<Offset>? _interactiveCorners; // [p0 (TL/1), p1 (TR/2), p2 (BR/4), p3 (BL/3)]
  int? _draggingCornerIndex; // 0: 1(TL), 1: 2(TR), 2: 3(BL), 3: 4(BR), 4: 5(Depth)
  bool _isDraggingEntireBox = false;

  // Active Metric Measurements
  double _arLength = 32.0;
  double _arWidth = 22.0;
  double _arHeight = 18.0;
  double _arDistance = 0.45; // meters
  double _velZ = 0.0;

  // Sensor motion tracking streams
  StreamSubscription<GyroscopeEvent>? _gyroSub;
  StreamSubscription<UserAccelerometerEvent>? _accelSub;

  @override
  void initState() {
    super.initState();
    _initLiveCamera();
    _initSensorTracking();
  }

  @override
  void dispose() {
    _gyroSub?.cancel();
    _accelSub?.cancel();
    _cameraController?.dispose();
    super.dispose();
  }

  // -------------------------------------------------------------------------
  // SENSOR MOTION TRACKING (Anchors 3D Box to Real Physical Object in Room)
  // -------------------------------------------------------------------------
  void _initSensorTracking() {
    const focal = 750.0; // Camera focal length in screen pixels

    // Gyroscope: when phone rotates/pans, shift corners so the wireframe
    // stays anchored onto the physical object rather than drifting with screen
    _gyroSub = gyroscopeEventStream().listen((GyroscopeEvent event) {
      if (!mounted || !_isBoxSnapped || _interactiveCorners == null || _interactiveCorners!.isEmpty) return;
      if (_draggingCornerIndex != null || _isDraggingEntireBox) return; // Don't shift during finger drag

      const dt = 0.02; // ~50Hz sampling
      // Yaw (rot around Y) -> dx on screen = -event.y * dt * focal
      // Pitch (rot around X) -> dy on screen = -event.x * dt * focal
      final dx = -event.y * dt * focal * 0.85;
      final dy = -event.x * dt * focal * 0.85;

      if (dx.abs() > 0.08 || dy.abs() > 0.08) {
        setState(() {
          for (int i = 0; i < _interactiveCorners!.length; i++) {
            _interactiveCorners![i] += Offset(dx, dy);
          }
          if (_arBoxCenter != null) {
            _arBoxCenter = _arBoxCenter! + Offset(dx, dy);
          }
        });
      }
    });

    // Accelerometer: forward/backward motion updates distance and perspective scale
    _accelSub = userAccelerometerEventStream().listen((UserAccelerometerEvent event) {
      if (!mounted || !_isBoxSnapped) return;

      const dt = 0.02;
      _velZ = (_velZ + event.z * dt) * 0.90;

      if (_velZ.abs() > 0.02) {
        final oldDist = _arDistance;
        final newDist = (_arDistance - _velZ * dt * 0.35).clamp(0.15, 3.0);
        if ((newDist - oldDist).abs() > 0.005) {
          setState(() {
            _arDistance = newDist;
            // Scale corners slightly with camera distance changes
            if (_interactiveCorners != null && _interactiveCorners!.length >= 4) {
              final center = _arBoxCenter ?? Offset(
                (_interactiveCorners![0].dx + _interactiveCorners![2].dx) / 2,
                (_interactiveCorners![0].dy + _interactiveCorners![2].dy) / 2,
              );
              final scale = (oldDist / newDist).clamp(0.96, 1.04);
              for (int i = 0; i < _interactiveCorners!.length; i++) {
                _interactiveCorners![i] = center + (_interactiveCorners![i] - center) * scale;
              }
            }
          });
        }
      }
    });
  }

  Future<void> _initLiveCamera([CameraDescription? targetCamera]) async {
    List<CameraDescription> avail = widget.cameras;
    if (avail.isEmpty) {
      try {
        avail = await availableCameras();
      } catch (e) {
        debugPrint('Available cameras lookup error: $e');
      }
    }
    if (avail.isEmpty) return;

    final camera = targetCamera ?? avail.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => avail.first,
    );

    final controller = CameraController(
      camera,
      ResolutionPreset.veryHigh,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    try {
      await controller.initialize();
      if (!mounted) return;
      setState(() {
        _cameraController = controller;
        _isCameraInitialized = true;
      });
    } catch (e) {
      debugPrint('Error initializing live camera controller: $e');
    }
  }

  void _flipCamera() async {
    List<CameraDescription> avail = widget.cameras;
    if (avail.isEmpty) {
      avail = await availableCameras();
    }
    if (avail.length < 2) return;

    _selectedCameraIndex = (_selectedCameraIndex + 1) % avail.length;
    await _cameraController?.dispose();
    setState(() => _isCameraInitialized = false);
    await _initLiveCamera(avail[_selectedCameraIndex]);
  }

  // -------------------------------------------------------------------------
  // INTERACTIVE TAP-TO-FOCUS & OBJECT EDGE LOCKING
  // -------------------------------------------------------------------------
  void _handleTapToTrack(Offset localPos, Size viewSize) {
    const focal = 750.0;
    final distCm = (_arDistance * 100.0).clamp(15.0, 300.0);
    final pxPerCm = focal / distCm;
    final halfW = (16.0 * pxPerCm).clamp(40.0, viewSize.width * 0.35);
    final halfH = (12.0 * pxPerCm).clamp(30.0, viewSize.height * 0.25);

    // Initial 4 front corners: [0: TL(1), 1: TR(2), 2: BR(4), 3: BL(3)]
    final initialCorners = [
      Offset(localPos.dx - halfW, localPos.dy - halfH), // 0: Top-Left (1)
      Offset(localPos.dx + halfW, localPos.dy - halfH), // 1: Top-Right (2)
      Offset(localPos.dx + halfW, localPos.dy + halfH), // 2: Bottom-Right (4)
      Offset(localPos.dx - halfW, localPos.dy + halfH), // 3: Bottom-Left (3)
    ];

    setState(() {
      _isBoxSnapped = true;
      _arBoxCenter = localPos;
      _interactiveCorners = initialCorners;
      _draggingCornerIndex = null;
      _isDraggingEntireBox = false;
    });

    // Asynchronously refine dimensions and snap corners to real physical edges
    _refineWithBackend(localPos, viewSize);
  }

  Future<void> _refineWithBackend(Offset localPos, Size viewSize) async {
    if (_cameraController == null || !_cameraController!.value.isInitialized) return;

    final normX = (localPos.dx / viewSize.width).clamp(0.0, 1.0);
    final normY = (localPos.dy / viewSize.height).clamp(0.0, 1.0);

    try {
      final xfile = await _cameraController!.takePicture();
      final result = await _apiService.trackAndMeasureAtPoint(xfile, normX, normY);
      if (!mounted || !_isBoxSnapped) return;

      if (result.accepted) {
        setState(() {
          if (result.lengthCm > 1.0) _arLength = result.lengthCm;
          if (result.widthCm > 1.0) _arWidth = result.widthCm;
          if (result.heightCm > 1.0) _arHeight = result.heightCm;
          if (result.distanceM > 0.1) _arDistance = result.distanceM;

          // SNAP ALL 8 3D CORNERS DIRECTLY TO DETECTED PHYSICAL OBJECT EDGES
          if (result.corners2d != null && result.corners2d!.length >= 4) {
            final w = viewSize.width;
            final h = viewSize.height;
            final c = result.corners2d!;
            if (c.length >= 8) {
              _interactiveCorners = [
                Offset(c[0][0] * w, c[0][1] * h), // 0: Front TL (1)
                Offset(c[1][0] * w, c[1][1] * h), // 1: Front TR (2)
                Offset(c[2][0] * w, c[2][1] * h), // 2: Front BR (4)
                Offset(c[3][0] * w, c[3][1] * h), // 3: Front BL (3)
                Offset(c[4][0] * w, c[4][1] * h), // 4: Back TL
                Offset(c[5][0] * w, c[5][1] * h), // 5: Back TR (5)
                Offset(c[6][0] * w, c[6][1] * h), // 6: Back BR
                Offset(c[7][0] * w, c[7][1] * h), // 7: Back BL
              ];
              _arDepthOffset = _interactiveCorners![5] - _interactiveCorners![1];
            } else {
              _interactiveCorners = [
                Offset(c[0][0] * w, c[0][1] * h), // 1: TL
                Offset(c[1][0] * w, c[1][1] * h), // 2: TR
                Offset(c[2][0] * w, c[2][1] * h), // 4: BR
                Offset(c[3][0] * w, c[3][1] * h), // 3: BL
              ];
            }
          }
        });
      }
    } catch (_) {
      // Smooth fallback: local corners continue uninterrupted
    }
  }

  // AI Snap: Explicit one-tap edge detection locking all 5 handles to physical edges
  Future<void> _triggerAiEdgeSnap(Size viewSize) async {
    if (_cameraController == null || !_cameraController!.value.isInitialized) return;

    Offset targetCenter = _arBoxCenter ?? Offset(viewSize.width / 2, viewSize.height * 0.45);
    if (_interactiveCorners != null && _interactiveCorners!.length >= 4) {
      targetCenter = Offset(
        (_interactiveCorners![0].dx + _interactiveCorners![2].dx) / 2,
        (_interactiveCorners![0].dy + _interactiveCorners![2].dy) / 2,
      );
    }

    setState(() {
      _isLoading = true;
      _loadingMessage = 'AI segmenting object edges...';
    });

    final normX = (targetCenter.dx / viewSize.width).clamp(0.0, 1.0);
    final normY = (targetCenter.dy / viewSize.height).clamp(0.0, 1.0);

    try {
      final xfile = await _cameraController!.takePicture();
      final result = await _apiService.trackAndMeasureAtPoint(xfile, normX, normY);
      if (!mounted) return;

      setState(() {
        _isLoading = false;
        _isBoxSnapped = true;
        if (result.lengthCm > 1.0) _arLength = result.lengthCm;
        if (result.widthCm > 1.0) _arWidth = result.widthCm;
        if (result.heightCm > 1.0) _arHeight = result.heightCm;
        if (result.distanceM > 0.1) _arDistance = result.distanceM;

        if (result.corners2d != null && result.corners2d!.length >= 4) {
          final w = viewSize.width;
          final h = viewSize.height;
          final c = result.corners2d!;
          if (c.length >= 8) {
            _interactiveCorners = [
              Offset(c[0][0] * w, c[0][1] * h), // 0: Front TL (1)
              Offset(c[1][0] * w, c[1][1] * h), // 1: Front TR (2)
              Offset(c[2][0] * w, c[2][1] * h), // 2: Front BR (4)
              Offset(c[3][0] * w, c[3][1] * h), // 3: Front BL (3)
              Offset(c[4][0] * w, c[4][1] * h), // 4: Back TL
              Offset(c[5][0] * w, c[5][1] * h), // 5: Back TR (5)
              Offset(c[6][0] * w, c[6][1] * h), // 6: Back BR
              Offset(c[7][0] * w, c[7][1] * h), // 7: Back BL
            ];
            _arDepthOffset = _interactiveCorners![5] - _interactiveCorners![1];
          } else {
            _interactiveCorners = [
              Offset(c[0][0] * w, c[0][1] * h), // 1: TL
              Offset(c[1][0] * w, c[1][1] * h), // 2: TR
              Offset(c[2][0] * w, c[2][1] * h), // 4: BR
              Offset(c[3][0] * w, c[3][1] * h), // 3: BL
            ];
          }
        }
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _isLoading = false);
    }
  }

  void _resetTracking() {
    setState(() {
      _isBoxSnapped = false;
      _arBoxCenter = null;
      _interactiveCorners = null;
      _draggingCornerIndex = null;
      _isDraggingEntireBox = false;
      _arDepthOffset = const Offset(45, -35);
      _arLength = 32.0;
      _arWidth = 22.0;
      _arHeight = 18.0;
      _arDistance = 0.45;
    });
  }

  // -------------------------------------------------------------------------
  // 5-HANDLE TOUCH DRAG & RE-SHAPING
  // Handles:
  // 0: Corner 1 (Top-Left, p0)
  // 1: Corner 2 (Top-Right, p1)
  // 2: Corner 3 (Bottom-Left, p3)
  // 3: Corner 4 (Bottom-Right, p2)
  // 4: Corner 5 (Depth/Extrusion, p5)
  // -------------------------------------------------------------------------
  void _handlePanStart(DragStartDetails details, Size viewSize) {
    if (!_isBoxSnapped) return;

    final corners = CuboidAROverlay.computeFrontCorners(
      size: viewSize,
      boxCenter: _arBoxCenter ?? Offset(viewSize.width / 2, viewSize.height * 0.45),
      lengthCm: _arLength,
      heightCm: _arHeight,
      distanceM: _arDistance,
      customCorners: _interactiveCorners,
    );

    _interactiveCorners ??= List.from(corners);
    final p0 = _interactiveCorners![0]; // TL (1)
    final p1 = _interactiveCorners![1]; // TR (2)
    final p2 = _interactiveCorners![2]; // BR (4)
    final p3 = _interactiveCorners![3]; // BL (3)
    final p5 = p1 + _arDepthOffset;     // Depth Extrusion (5)

    // Match handle mapping: [p0, p1, p3, p2, p5] -> labels [1, 2, 3, 4, 5]
    final handlePoints = [p0, p1, p3, p2, p5];

    for (int i = 0; i < 5; i++) {
      if ((details.localPosition - handlePoints[i]).distance < 52.0) {
        setState(() {
          _draggingCornerIndex = i;
          _isDraggingEntireBox = false;
        });
        return;
      }
    }

    // Check if user touched inside the box to move the entire box
    final boxCenter = Offset((p0.dx + p2.dx) / 2, (p0.dy + p2.dy) / 2);
    if ((details.localPosition - boxCenter).distance < 120.0) {
      setState(() {
        _isDraggingEntireBox = true;
        _draggingCornerIndex = null;
      });
    }
  }

  void _handlePanUpdate(DragUpdateDetails details) {
    if (_draggingCornerIndex != null && _interactiveCorners != null) {
      setState(() {
        // 0: Corner 1 (TL, p0)
        // 1: Corner 2 (TR, p1)
        // 2: Corner 3 (BL, p3)
        // 3: Corner 4 (BR, p2)
        // 4: Corner 5 (Depth/Extrusion)
        if (_draggingCornerIndex == 0) {
          _interactiveCorners![0] += details.delta;
        } else if (_draggingCornerIndex == 1) {
          _interactiveCorners![1] += details.delta;
        } else if (_draggingCornerIndex == 2) {
          _interactiveCorners![3] += details.delta;
        } else if (_draggingCornerIndex == 3) {
          _interactiveCorners![2] += details.delta;
        } else if (_draggingCornerIndex == 4) {
          _arDepthOffset += details.delta;
          _arDepthOffset = Offset(
            _arDepthOffset.dx.clamp(-180.0, 180.0),
            _arDepthOffset.dy.clamp(-180.0, 180.0),
          );
          if (_interactiveCorners!.length >= 8) {
            _interactiveCorners![4] = _interactiveCorners![0] + _arDepthOffset;
            _interactiveCorners![5] = _interactiveCorners![1] + _arDepthOffset;
            _interactiveCorners![6] = _interactiveCorners![2] + _arDepthOffset;
            _interactiveCorners![7] = _interactiveCorners![3] + _arDepthOffset;
          }
        }

        // Recalculate true physical dimensions based on projective camera geometry
        const focal = 750.0;
        final distCm = (_arDistance * 100.0).clamp(10.0, 300.0);
        final cmPerPx = distCm / focal;

        final lenPx = (_interactiveCorners![1] - _interactiveCorners![0]).distance;
        final hPx = (_interactiveCorners![3] - _interactiveCorners![0]).distance;
        final depthPx = _arDepthOffset.distance;

        _arLength = (lenPx * cmPerPx).clamp(4.0, 250.0);
        _arHeight = (hPx * cmPerPx).clamp(3.0, 200.0);
        _arWidth = (depthPx * cmPerPx).clamp(3.0, 180.0);
      });
    } else if (_isDraggingEntireBox && _interactiveCorners != null) {
      setState(() {
        for (int i = 0; i < 4; i++) {
          _interactiveCorners![i] += details.delta;
        }
        if (_arBoxCenter != null) {
          _arBoxCenter = _arBoxCenter! + details.delta;
        }
      });
    }
  }

  void _handlePanEnd(DragEndDetails details) {
    setState(() {
      _draggingCornerIndex = null;
      _isDraggingEntireBox = false;
    });
  }

  // -------------------------------------------------------------------------
  // CAPTURE & FINALIZE 3D MODEL
  // -------------------------------------------------------------------------
  Future<void> _captureFinalDimension() async {
    if (_cameraController != null && _cameraController!.value.isInitialized) {
      setState(() {
        _isLoading = true;
        _loadingMessage = 'Generating 3D model & calculating weight...';
      });

      try {
        final xfile = await _cameraController!.takePicture();
        final result = await _apiService.dimensionSingle(xfile);
        if (!mounted) return;

        final finalResult = result.copyWith(
          lengthCm: _arLength,
          widthCm: _arWidth,
          heightCm: _arHeight,
          volumetricWeightKg: (_arLength * _arWidth * _arHeight) / 5000.0,
        );

        setState(() {
          _isLoading = false;
          _currentResult = finalResult;
          _scanHistory.insert(0, finalResult);
        });
      } catch (e) {
        if (!mounted) return;
        setState(() => _isLoading = false);

        // Fallback local result
        final volWeight = (_arLength * _arWidth * _arHeight) / 5000.0;
        final localResult = DimensionResult(
          success: true,
          method: 'Active AR Optical Fusion',
          accepted: true,
          reasonCodes: [],
          lengthCm: _arLength,
          widthCm: _arWidth,
          heightCm: _arHeight,
          volumetricWeightKg: volWeight,
          billableWeightKg: volWeight,
          billingBasis: 'Volumetric (AR Real-time)',
          distanceM: _arDistance,
          distanceCm: _arDistance * 100.0,
          latencyMs: 16.0,
        );

        setState(() {
          _currentResult = localResult;
          _scanHistory.insert(0, localResult);
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        children: [
          if (_currentResult == null)
            _buildMinimalCameraView()
          else
            _buildResultsScreen(),

          // Minimal Loading Spinner
          if (_isLoading)
            Container(
              color: Colors.black.withValues(alpha: 0.85),
              child: Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const SizedBox(
                      width: 28,
                      height: 28,
                      child: CircularProgressIndicator(strokeWidth: 2.5, color: Color(0xFF00FFA3)),
                    ),
                    const SizedBox(height: 14),
                    Text(
                      _loadingMessage,
                      style: const TextStyle(color: Colors.white, fontSize: 13, fontFamily: 'monospace'),
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }

  // -------------------------------------------------------------------------
  // ULTRA-MINIMAL CAMERA VIEW
  // -------------------------------------------------------------------------
  Widget _buildMinimalCameraView() {
    return LayoutBuilder(
      builder: (context, constraints) {
        final viewW = constraints.maxWidth;
        final viewH = constraints.maxHeight;

        return Stack(
          alignment: Alignment.center,
          children: [
            // Fullscreen Live Hardware Camera Preview
            if (_isCameraInitialized && _cameraController != null && _cameraController!.value.isInitialized)
              Positioned.fill(
                child: FittedBox(
                  fit: BoxFit.cover,
                  child: SizedBox(
                    width: _cameraController!.value.previewSize?.height ?? 1,
                    height: _cameraController!.value.previewSize?.width ?? 1,
                    child: CameraPreview(_cameraController!),
                  ),
                ),
              )
            else
              Container(color: const Color(0xFF06080D)),

            // Interactive Gesture Layer (Tap to focus/lock, Drag 5 handles)
            Positioned.fill(
              child: GestureDetector(
                behavior: HitTestBehavior.translucent,
                onTapUp: (details) => _handleTapToTrack(details.localPosition, Size(viewW, viewH)),
                onPanStart: (details) => _handlePanStart(details, Size(viewW, viewH)),
                onPanUpdate: _handlePanUpdate,
                onPanEnd: _handlePanEnd,
              ),
            ),

            // Active 3D Box Overlay with 5 Free Handles & Edge Measurements
            Positioned.fill(
              child: CuboidAROverlay(
                viewportSize: Size(viewW, viewH),
                isSnapped: _isBoxSnapped,
                lengthCm: _arLength,
                widthCm: _arWidth,
                heightCm: _arHeight,
                distanceM: _arDistance,
                boxCenter: _arBoxCenter ?? Offset(viewW / 2, viewH * 0.45),
                interactiveCorners: _interactiveCorners,
                depthOffset: _arDepthOffset,
                activeDraggingCornerIndex: _draggingCornerIndex,
              ),
            ),

            // 1. TOP CENTER: CAMERA-TO-OBJECT DISTANCE (0 loading, changes live)
            SafeArea(
              child: Align(
                alignment: Alignment.topCenter,
                child: Padding(
                  padding: const EdgeInsets.only(top: 16),
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 8),
                    decoration: BoxDecoration(
                      color: const Color(0xFF090D16).withValues(alpha: 0.88),
                      borderRadius: BorderRadius.circular(24),
                      border: Border.all(
                        color: _isBoxSnapped ? const Color(0xFF00FFA3) : Colors.white24,
                        width: 1.2,
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: (_isBoxSnapped ? const Color(0xFF00FFA3) : Colors.black).withValues(alpha: 0.25),
                          blurRadius: 12,
                        ),
                      ],
                    ),
                    child: Text(
                      _isBoxSnapped
                          ? 'Distance: ${(_arDistance * 100).toStringAsFixed(1)} cm'
                          : 'Tap object to lock edges',
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 13,
                        fontWeight: FontWeight.w700,
                        color: _isBoxSnapped ? const Color(0xFF00FFA3) : Colors.white,
                        letterSpacing: 0.3,
                      ),
                    ),
                  ),
                ),
              ),
            ),

            // Top-Left: History
            SafeArea(
              child: Align(
                alignment: Alignment.topLeft,
                child: Padding(
                  padding: const EdgeInsets.only(left: 16, top: 16),
                  child: GestureDetector(
                    onTap: () {
                      Navigator.push(
                        context,
                        MaterialPageRoute(builder: (_) => HistoryScreen(history: _scanHistory)),
                      );
                    },
                    child: Container(
                      width: 36,
                      height: 36,
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.6),
                        shape: BoxShape.circle,
                        border: Border.all(color: Colors.white12),
                      ),
                      child: const Icon(Icons.history_rounded, color: Colors.white70, size: 18),
                    ),
                  ),
                ),
              ),
            ),

            // Top-Right: Camera switch & Settings
            SafeArea(
              child: Align(
                alignment: Alignment.topRight,
                child: Padding(
                  padding: const EdgeInsets.only(right: 16, top: 16),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      GestureDetector(
                        onTap: _flipCamera,
                        child: Container(
                          width: 36,
                          height: 36,
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.6),
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white12),
                          ),
                          child: const Icon(Icons.flip_camera_ios_rounded, color: Colors.white70, size: 18),
                        ),
                      ),
                      const SizedBox(width: 8),
                      GestureDetector(
                        onTap: () {
                          Navigator.push(
                            context,
                            MaterialPageRoute(builder: (_) => const SettingsScreen()),
                          );
                        },
                        child: Container(
                          width: 36,
                          height: 36,
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.6),
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white12),
                          ),
                          child: const Icon(Icons.tune_rounded, color: Colors.white70, size: 18),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),

            // 2. ABOVE-SHUTTER TOOLBAR: AI Snap to Edges + Reset Box
            if (_isBoxSnapped)
              SafeArea(
                child: Align(
                  alignment: Alignment.bottomCenter,
                  child: Padding(
                    padding: const EdgeInsets.only(bottom: 104),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        // AI Snap to Edges Button
                        GestureDetector(
                          onTap: () => _triggerAiEdgeSnap(Size(viewW, viewH)),
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                            decoration: BoxDecoration(
                              color: const Color(0xFF090D16).withValues(alpha: 0.92),
                              borderRadius: BorderRadius.circular(20),
                              border: Border.all(color: const Color(0xFF00FFA3), width: 1.2),
                              boxShadow: [
                                BoxShadow(
                                  color: const Color(0xFF00FFA3).withValues(alpha: 0.25),
                                  blurRadius: 8,
                                ),
                              ],
                            ),
                            child: const Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Icon(Icons.auto_fix_high_rounded, color: Color(0xFF00FFA3), size: 16),
                                SizedBox(width: 6),
                                Text(
                                  '🪄 AI Snap Edges',
                                  style: TextStyle(
                                    color: Color(0xFF00FFA3),
                                    fontWeight: FontWeight.w700,
                                    fontSize: 12,
                                    letterSpacing: 0.3,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),

                        // Reset Box Button
                        GestureDetector(
                          onTap: _resetTracking,
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                            decoration: BoxDecoration(
                              color: const Color(0xFF090D16).withValues(alpha: 0.85),
                              borderRadius: BorderRadius.circular(20),
                              border: Border.all(color: Colors.white24, width: 1.0),
                            ),
                            child: const Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Icon(Icons.refresh_rounded, color: Colors.white70, size: 16),
                                SizedBox(width: 4),
                                Text(
                                  'Reset',
                                  style: TextStyle(color: Colors.white70, fontSize: 12, fontWeight: FontWeight.w600),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),

            // 3. BOTTOM CONTROLS: Clean Shutter & Gallery
            SafeArea(
              child: Align(
                alignment: Alignment.bottomCenter,
                child: Padding(
                  padding: const EdgeInsets.only(bottom: 24, left: 24, right: 24),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const SizedBox(width: 46),

                      // Mechanical Shutter / Capture Trigger
                      GestureDetector(
                        onTap: _captureFinalDimension,
                        child: Container(
                          width: 72,
                          height: 72,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white, width: 3.5),
                          ),
                          padding: const EdgeInsets.all(4),
                          child: Container(
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              gradient: const LinearGradient(
                                colors: [Color(0xFF00FFA3), Color(0xFF00D182)],
                                begin: Alignment.topLeft,
                                end: Alignment.bottomRight,
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: const Color(0xFF00FFA3).withValues(alpha: 0.4),
                                  blurRadius: 12,
                                ),
                              ],
                            ),
                            child: const Center(
                              child: Icon(Icons.view_in_ar_rounded, color: Colors.black, size: 28),
                            ),
                          ),
                        ),
                      ),

                      // Gallery Fallback Trigger
                      GestureDetector(
                        onTap: () async {
                          final img = await _picker.pickImage(source: ImageSource.gallery);
                          if (img == null) return;
                          setState(() {
                            _isLoading = true;
                            _loadingMessage = 'Processing photo...';
                          });
                          try {
                            final res = await _apiService.dimensionSingle(img);
                            if (!mounted) return;
                            setState(() {
                              _isLoading = false;
                              _currentResult = res;
                              _scanHistory.insert(0, res);
                            });
                          } catch (e) {
                            if (!mounted) return;
                            setState(() => _isLoading = false);
                          }
                        },
                        child: Container(
                          width: 46,
                          height: 46,
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.65),
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white24),
                          ),
                          child: const Icon(Icons.photo_library_outlined, color: Colors.white70, size: 20),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  // -------------------------------------------------------------------------
  // RESULTS SCREEN (Bento Cards & 3D Wireframe Viewport)
  // -------------------------------------------------------------------------
  Widget _buildResultsScreen() {
    return ListView(
      padding: const EdgeInsets.fromLTRB(16, 48, 16, 32),
      children: [
        QualityBadge(
          accepted: _currentResult!.accepted,
          reasonCodes: _currentResult!.reasonCodes,
        ),
        const SizedBox(height: 14),
        _buildWireframeViewer(),
        const SizedBox(height: 14),
        DimensionCard(result: _currentResult!),
        const SizedBox(height: 20),
        _buildActionButtons(),
      ],
    );
  }

  Widget _buildWireframeViewer() {
    final imgBytes = _currentResult?.wireframeImageBytes;

    return Container(
      decoration: BoxDecoration(
        color: const Color(0xFF0F1524),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
            decoration: BoxDecoration(
              color: const Color(0xFF0C101B),
              border: Border(bottom: BorderSide(color: Colors.white.withValues(alpha: 0.08))),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text(
                  '3D RECONSTRUCTED WIREFRAME',
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontWeight: FontWeight.w700,
                    fontSize: 10,
                    letterSpacing: 0.5,
                    color: Color(0xFF94A3B8),
                  ),
                ),
                Text(
                  '${_currentResult!.latencyMs.toStringAsFixed(0)} ms',
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 10,
                    color: Color(0xFF00FFA3),
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
          Container(
            height: 250,
            color: const Color(0xFF06080D),
            child: imgBytes != null
                ? Image.memory(imgBytes, fit: BoxFit.contain)
                : const Center(
                    child: Text('3D Geometry Rendering', style: TextStyle(color: Colors.white30, fontSize: 12)),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildActionButtons() {
    return Column(
      children: [
        Row(
          children: [
            Expanded(
              flex: 2,
              child: ElevatedButton.icon(
                onPressed: () {
                  setState(() {
                    _currentResult = null;
                    _resetTracking();
                  });
                },
                icon: const Icon(Icons.camera_alt_outlined, size: 16),
                label: const Text('New Scan'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF00FFA3),
                  foregroundColor: Colors.black,
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  textStyle: const TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
                ),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              flex: 1,
              child: OutlinedButton(
                onPressed: () {
                  if (_currentResult != null) {
                    SharePlus.instance.share(ShareParams(text: _currentResult!.formatReceipt()));
                  }
                },
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: BorderSide(color: Colors.white.withValues(alpha: 0.18)),
                  backgroundColor: Colors.white.withValues(alpha: 0.06),
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
                ),
                child: const Text('Share'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 10),
        Row(
          children: [
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _showAdjustDimensionsDialog,
                icon: const Icon(Icons.tune_rounded, size: 15, color: Color(0xFF00FFA3)),
                label: const Text('Adjust Dimensions'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: const Color(0xFF00FFA3),
                  side: BorderSide(color: const Color(0xFF00FFA3).withValues(alpha: 0.4)),
                  backgroundColor: const Color(0xFF00FFA3).withValues(alpha: 0.05),
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
                ),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: () {
                  setState(() {
                    _currentResult = null;
                    _resetTracking();
                  });
                },
                icon: const Icon(Icons.replay_rounded, size: 15, color: Color(0xFFEF4444)),
                label: const Text('Retake Scan'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: const Color(0xFFEF4444),
                  side: BorderSide(color: const Color(0xFFEF4444).withValues(alpha: 0.4)),
                  backgroundColor: const Color(0xFFEF4444).withValues(alpha: 0.05),
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }

  void _showAdjustDimensionsDialog() {
    if (_currentResult == null) return;
    double editL = _currentResult!.lengthCm;
    double editW = _currentResult!.widthCm;
    double editH = _currentResult!.heightCm;

    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: const Color(0xFF0C101B),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (ctx) {
        return StatefulBuilder(
          builder: (context, setModalState) {
            final volWt = (editL * editW * editH) / 5000.0;
            return Padding(
              padding: EdgeInsets.fromLTRB(20, 20, 20, MediaQuery.of(context).viewInsets.bottom + 24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text(
                        'Adjust Dimensions',
                        style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.bold),
                      ),
                      IconButton(
                        icon: const Icon(Icons.close, color: Color(0xFF94A3B8), size: 20),
                        onPressed: () => Navigator.pop(ctx),
                      ),
                    ],
                  ),
                  const SizedBox(height: 16),
                  _buildDimensionSlider('Length (L)', editL, (val) => setModalState(() => editL = val)),
                  _buildDimensionSlider('Width (W)', editW, (val) => setModalState(() => editW = val)),
                  _buildDimensionSlider('Height (H)', editH, (val) => setModalState(() => editH = val)),
                  const SizedBox(height: 12),
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: const Color(0xFF141619),
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: const Color(0xFF26292E)),
                    ),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text('Volumetric Weight:', style: TextStyle(color: Color(0xFF94A3B8), fontSize: 12)),
                        Text(
                          '${volWt.toStringAsFixed(2)} kg',
                          style: const TextStyle(
                            color: Color(0xFF00FFA3),
                            fontSize: 14,
                            fontWeight: FontWeight.bold,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 18),
                  SizedBox(
                    width: double.infinity,
                    child: ElevatedButton(
                      onPressed: () {
                        setState(() {
                          _currentResult = _currentResult!.copyWith(
                            lengthCm: editL,
                            widthCm: editW,
                            heightCm: editH,
                            volumetricWeightKg: volWt,
                          );
                          _arLength = editL;
                          _arWidth = editW;
                          _arHeight = editH;
                        });
                        Navigator.pop(ctx);
                      },
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF00FFA3),
                        foregroundColor: Colors.black,
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                      child: const Text('Apply Changes', style: TextStyle(fontWeight: FontWeight.bold)),
                    ),
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  Widget _buildDimensionSlider(String label, double value, ValueChanged<double> onChanged) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        children: [
          SizedBox(
            width: 85,
            child: Text(label, style: const TextStyle(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w600)),
          ),
          IconButton(
            icon: const Icon(Icons.remove_circle_outline, color: Color(0xFF94A3B8), size: 20),
            onPressed: () => onChanged((value - 0.5).clamp(1.0, 250.0)),
          ),
          Expanded(
            child: Center(
              child: Text(
                '${value.toStringAsFixed(1)} cm',
                style: const TextStyle(color: Color(0xFF00FFA3), fontFamily: 'monospace', fontWeight: FontWeight.bold, fontSize: 14),
              ),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.add_circle_outline, color: Color(0xFF94A3B8), size: 20),
            onPressed: () => onChanged((value + 0.5).clamp(1.0, 250.0)),
          ),
        ],
      ),
    );
  }
}
