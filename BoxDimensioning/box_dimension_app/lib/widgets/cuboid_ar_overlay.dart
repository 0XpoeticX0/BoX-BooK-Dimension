import 'package:flutter/material.dart';

/// Completely Free & Flexible 3D AR Box Overlay
/// Features:
/// 1. 100% Free-form 4-corner perspective quad (no rigid rectangular locking).
/// 2. 5 Touch-draggable handles:
///    - '1': Top-Left front corner
///    - '2': Top-Right front corner
///    - '3': Bottom-Left front corner
///    - '4': Bottom-Right front corner
///    - 'D': 3D Depth & Perspective extrusion handle
/// 3. Metric distance tags along each edge (Length, Height, Width).
/// 4. Zero gyro-drifting or unwanted sliding.
class CuboidAROverlay extends StatelessWidget {
  final Size viewportSize;
  final bool isSnapped;
  final double lengthCm;
  final double widthCm;
  final double heightCm;
  final double distanceM;
  final Offset boxCenter;
  final List<Offset>? interactiveCorners;
  final Offset depthOffset;
  final int? activeDraggingCornerIndex;

  const CuboidAROverlay({
    super.key,
    required this.viewportSize,
    this.isSnapped = false,
    this.lengthCm = 28.0,
    this.widthCm = 18.0,
    this.heightCm = 12.0,
    this.distanceM = 0.45,
    this.boxCenter = const Offset(200, 300),
    this.interactiveCorners,
    this.depthOffset = const Offset(45, -35),
    this.activeDraggingCornerIndex,
  });

  /// Compute the 4 front corners in viewport coordinates
  static List<Offset> computeFrontCorners({
    required Size size,
    required Offset boxCenter,
    required double lengthCm,
    required double heightCm,
    required double distanceM,
    List<Offset>? customCorners,
  }) {
    if (customCorners != null && customCorners.length >= 4) {
      return List.from(customCorners);
    }

    final cx = boxCenter.dx.clamp(40.0, size.width - 40.0);
    final cy = boxCenter.dy.clamp(60.0, size.height - 60.0);

    const focal = 750.0;
    final distCm = (distanceM * 100.0).clamp(10.0, 300.0);
    final pxPerCm = focal / distCm;

    final wPx = (lengthCm * pxPerCm).clamp(size.width * 0.18, size.width * 0.80);
    final hPx = (heightCm * pxPerCm).clamp(size.height * 0.12, size.height * 0.65);

    return [
      Offset(cx - wPx / 2, cy - hPx / 2), // 0: Top-Left (1)
      Offset(cx + wPx / 2, cy - hPx / 2), // 1: Top-Right (2)
      Offset(cx + wPx / 2, cy + hPx / 2), // 2: Bottom-Right (4)
      Offset(cx - wPx / 2, cy + hPx / 2), // 3: Bottom-Left (3)
    ];
  }

  @override
  Widget build(BuildContext context) {
    return IgnorePointer(
      ignoring: true,
      child: CustomPaint(
        size: viewportSize,
        painter: _FlexibleARPainter(
          isSnapped: isSnapped,
          lengthCm: lengthCm,
          widthCm: widthCm,
          heightCm: heightCm,
          distanceM: distanceM,
          boxCenter: boxCenter,
          interactiveCorners: interactiveCorners,
          depthOffset: depthOffset,
          activeDraggingCornerIndex: activeDraggingCornerIndex,
        ),
      ),
    );
  }
}

class _FlexibleARPainter extends CustomPainter {
  final bool isSnapped;
  final double lengthCm;
  final double widthCm;
  final double heightCm;
  final double distanceM;
  final Offset boxCenter;
  final List<Offset>? interactiveCorners;
  final Offset depthOffset;
  final int? activeDraggingCornerIndex;

  _FlexibleARPainter({
    required this.isSnapped,
    required this.lengthCm,
    required this.widthCm,
    required this.heightCm,
    required this.distanceM,
    required this.boxCenter,
    this.interactiveCorners,
    required this.depthOffset,
    this.activeDraggingCornerIndex,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (!isSnapped) {
      // Idle crosshair reticle
      final cx = size.width / 2.0;
      final cy = size.height * 0.45;
      final p = Paint()
        ..color = const Color(0xFF00FFA3).withValues(alpha: 0.5)
        ..strokeWidth = 1.5;
      canvas.drawLine(Offset(cx - 16, cy), Offset(cx + 16, cy), p);
      canvas.drawLine(Offset(cx, cy - 16), Offset(cx, cy + 16), p);

      final circlePaint = Paint()
        ..color = const Color(0xFF00FFA3).withValues(alpha: 0.25)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2;
      canvas.drawCircle(Offset(cx, cy), 24, circlePaint);
      return;
    }

    // Completely free-form 4 front corners
    final front = CuboidAROverlay.computeFrontCorners(
      size: size,
      boxCenter: boxCenter,
      lengthCm: lengthCm,
      heightCm: heightCm,
      distanceM: distanceM,
      customCorners: interactiveCorners,
    );

    final p0 = front[0]; // 1: Top-Left
    final p1 = front[1]; // 2: Top-Right
    final p2 = front[2]; // 4: Bottom-Right
    final p3 = front[3]; // 3: Bottom-Left

    // 4 Back corners: use AI 3D predicted vertices if available, or extrude along 3D depth vector
    final has8Corners = interactiveCorners != null && interactiveCorners!.length >= 8;
    final p4 = has8Corners ? interactiveCorners![4] : (p0 + depthOffset); // Back TL
    final p5 = has8Corners ? interactiveCorners![5] : (p1 + depthOffset); // Back TR (Depth Node)
    final p6 = has8Corners ? interactiveCorners![6] : (p2 + depthOffset); // Back BR
    final p7 = has8Corners ? interactiveCorners![7] : (p3 + depthOffset); // Back BL

    const emerald = Color(0xFF00FFA3);
    const cyan = Color(0xFF00E5FF);
    const amber = Color(0xFFFFB800);

    // Subtle face fills
    final frontPaint = Paint()
      ..color = emerald.withValues(alpha: 0.07)
      ..style = PaintingStyle.fill;
    final frontPath = Path()
      ..moveTo(p0.dx, p0.dy)..lineTo(p1.dx, p1.dy)..lineTo(p2.dx, p2.dy)..lineTo(p3.dx, p3.dy)..close();
    canvas.drawPath(frontPath, frontPaint);

    final topPaint = Paint()..color = cyan.withValues(alpha: 0.05)..style = PaintingStyle.fill;
    final topPath = Path()
      ..moveTo(p0.dx, p0.dy)..lineTo(p4.dx, p4.dy)..lineTo(p5.dx, p5.dy)..lineTo(p1.dx, p1.dy)..close();
    canvas.drawPath(topPath, topPaint);

    final sidePaint = Paint()..color = amber.withValues(alpha: 0.04)..style = PaintingStyle.fill;
    final sidePath = Path()
      ..moveTo(p1.dx, p1.dy)..lineTo(p5.dx, p5.dy)..lineTo(p6.dx, p6.dy)..lineTo(p2.dx, p2.dy)..close();
    canvas.drawPath(sidePath, sidePaint);

    // Wireframe edge glow & strokes
    final glowPaint = Paint()
      ..color = emerald.withValues(alpha: 0.3)
      ..strokeWidth = 3.5
      ..style = PaintingStyle.stroke;

    final edgePaint = Paint()
      ..color = emerald
      ..strokeWidth = 2.0
      ..style = PaintingStyle.stroke;

    void drawEdge(Offset a, Offset b, {Color? color}) {
      if (color != null) {
        canvas.drawLine(a, b, Paint()..color = color.withValues(alpha: 0.85)..strokeWidth = 1.6..style = PaintingStyle.stroke);
      } else {
        canvas.drawLine(a, b, glowPaint);
        canvas.drawLine(a, b, edgePaint);
      }
    }

    // Front edges (1-2, 2-4, 4-3, 3-1)
    drawEdge(p0, p1);
    drawEdge(p1, p2);
    drawEdge(p2, p3);
    drawEdge(p3, p0);

    // Back edges
    drawEdge(p4, p5, color: cyan);
    drawEdge(p5, p6, color: cyan);
    drawEdge(p6, p7, color: cyan);
    drawEdge(p7, p4, color: cyan);

    // Connecting depth pillars
    drawEdge(p0, p4);
    drawEdge(p1, p5, color: amber);
    drawEdge(p2, p6);
    drawEdge(p3, p7);

    // 5 Draggable Handles matching user's exact 1, 2, 3, 4, 5 reference points:
    // 1: Top-Left (p0)
    // 2: Top-Right (p1)
    // 3: Bottom-Left (p3)
    // 4: Bottom-Right (p2)
    // 5: 3D Depth & Height Extrusion Corner (p5)
    final handlePoints = [p0, p1, p3, p2, p5];
    final handleLabels = ['1', '2', '3', '4', '5'];
    final handleColors = [emerald, emerald, cyan, cyan, amber];

    for (int i = 0; i < 5; i++) {
      final pt = handlePoints[i];
      final isDragging = activeDraggingCornerIndex == i;
      final c = handleColors[i];

      // Outer glow
      canvas.drawCircle(
        pt,
        isDragging ? 18.0 : 13.0,
        Paint()..color = (isDragging ? Colors.white : c).withValues(alpha: 0.35)..style = PaintingStyle.fill,
      );

      // Inner disc
      canvas.drawCircle(
        pt,
        isDragging ? 14.0 : 10.5,
        Paint()..color = const Color(0xFF090D16)..style = PaintingStyle.fill,
      );
      canvas.drawCircle(
        pt,
        isDragging ? 14.0 : 10.5,
        Paint()
          ..color = isDragging ? Colors.white : c
          ..strokeWidth = isDragging ? 2.5 : 1.6
          ..style = PaintingStyle.stroke,
      );

      // Label (1, 2, 4, 3, D)
      final tp = TextPainter(
        text: TextSpan(
          text: handleLabels[i],
          style: TextStyle(
            color: isDragging ? Colors.white : c,
            fontSize: isDragging ? 12 : 10,
            fontWeight: FontWeight.w900,
            fontFamily: 'monospace',
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(pt.dx - tp.width / 2, pt.dy - tp.height / 2));
    }

    // Dimension labels along real physical edges
    // 1. Length (Edge 1 -> 2)
    final lenMid = Offset((p0.dx + p1.dx) / 2, (p0.dy + p1.dy) / 2 - 14);
    _drawPill(canvas, lenMid, 'L: ${lengthCm.toStringAsFixed(1)} cm', emerald);

    // 2. Height (Edge 1 -> 3)
    final hMid = Offset((p0.dx + p3.dx) / 2 - 32, (p0.dy + p3.dy) / 2);
    _drawPill(canvas, hMid, 'H: ${heightCm.toStringAsFixed(1)} cm', cyan);

    // 3. Width (Depth Edge 2 -> D)
    final wMid = Offset((p1.dx + p5.dx) / 2 + 24, (p1.dy + p5.dy) / 2 - 8);
    _drawPill(canvas, wMid, 'W: ${widthCm.toStringAsFixed(1)} cm', amber);
  }

  void _drawPill(Canvas canvas, Offset center, String text, Color color) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: color,
          fontSize: 11,
          fontWeight: FontWeight.bold,
          fontFamily: 'monospace',
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final r = RRect.fromRectAndRadius(
      Rect.fromCenter(center: center, width: tp.width + 10, height: tp.height + 4),
      const Radius.circular(5),
    );

    canvas.drawRRect(r, Paint()..color = const Color(0xFF090D16).withValues(alpha: 0.92));
    canvas.drawRRect(r, Paint()..color = color.withValues(alpha: 0.75)..strokeWidth = 1.0..style = PaintingStyle.stroke);
    tp.paint(canvas, Offset(center.dx - tp.width / 2, center.dy - tp.height / 2));
  }

  @override
  bool shouldRepaint(covariant _FlexibleARPainter old) {
    return old.isSnapped != isSnapped ||
        old.lengthCm != lengthCm ||
        old.widthCm != widthCm ||
        old.heightCm != heightCm ||
        old.distanceM != distanceM ||
        old.boxCenter != boxCenter ||
        old.interactiveCorners != interactiveCorners ||
        old.depthOffset != depthOffset ||
        old.activeDraggingCornerIndex != activeDraggingCornerIndex;
  }
}
