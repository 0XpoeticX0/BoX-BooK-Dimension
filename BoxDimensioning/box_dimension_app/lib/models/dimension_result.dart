import 'dart:convert';
import 'dart:typed_data';

class DimensionResult {
  final bool success;
  final String method;
  final bool accepted;
  final List<String> reasonCodes;
  final double lengthCm;
  final double widthCm;
  final double heightCm;
  final double volumetricWeightKg;
  final double? actualWeightKg;
  final double billableWeightKg;
  final String billingBasis;
  final String? wireframeImageBase64;
  final double latencyMs;
  final double distanceM;
  final double distanceCm;
  final List<List<double>>? corners2d;
  final List<List<double>>? polygon2d;
  final DateTime timestamp;

  DimensionResult({
    required this.success,
    required this.method,
    required this.accepted,
    required this.reasonCodes,
    required this.lengthCm,
    required this.widthCm,
    required this.heightCm,
    required this.volumetricWeightKg,
    this.actualWeightKg,
    required this.billableWeightKg,
    required this.billingBasis,
    this.wireframeImageBase64,
    required this.latencyMs,
    this.distanceM = 0.65,
    this.distanceCm = 65.0,
    this.corners2d,
    this.polygon2d,
    DateTime? timestamp,
  }) : timestamp = timestamp ?? DateTime.now();

  factory DimensionResult.fromJson(Map<String, dynamic> json) {
    final dims = json['dimensions'] as Map<String, dynamic>? ?? {};
    final length = (dims['length_cm'] as num?)?.toDouble() ?? 0.0;
    final width = (dims['width_cm'] as num?)?.toDouble() ?? 0.0;
    final height = (dims['height_cm'] as num?)?.toDouble() ?? 0.0;

    final reasonsList = json['reason_codes'] as List<dynamic>? ?? [];
    final reasons = reasonsList.map((e) => e.toString()).toList();

    final distM = (json['distance_m'] as num?)?.toDouble() ??
        ((json['target'] as Map<String, dynamic>?)?['distance_m'] as num?)?.toDouble() ??
        0.65;
    final distCm = (json['distance_cm'] as num?)?.toDouble() ??
        ((json['target'] as Map<String, dynamic>?)?['distance_cm'] as num?)?.toDouble() ??
        (distM * 100.0);

    List<List<double>>? parsedCorners;
    if (json['corners_2d'] is List) {
      parsedCorners = (json['corners_2d'] as List<dynamic>)
          .map((item) => (item as List<dynamic>).map((v) => (v as num).toDouble()).toList())
          .toList();
    }

    List<List<double>>? parsedPolygon;
    if (json['polygon_2d'] is List) {
      parsedPolygon = (json['polygon_2d'] as List<dynamic>)
          .map((item) => (item as List<dynamic>).map((v) => (v as num).toDouble()).toList())
          .toList();
    }

    return DimensionResult(
      success: json['success'] as bool? ?? false,
      method: json['method'] as String? ?? 'Method B (Single-View)',
      accepted: (json['accepted'] as bool?) ??
          ((json['quality_gate'] as Map<String, dynamic>?)?['blur_passed'] == true &&
           (json['quality_gate'] as Map<String, dynamic>?)?['truncation_passed'] == true),
      reasonCodes: reasons,
      lengthCm: length,
      widthCm: width,
      heightCm: height,
      volumetricWeightKg: (json['volumetric_weight_kg'] as num?)?.toDouble() ?? 0.0,
      actualWeightKg: (json['actual_weight_kg'] as num?)?.toDouble(),
      billableWeightKg: (json['billable_weight_kg'] as num?)?.toDouble() ?? 0.0,
      billingBasis: json['billing_basis'] as String? ?? 'Volumetric Weight',
      wireframeImageBase64: json['wireframe_image'] as String?,
      latencyMs: (json['latency_ms'] as num?)?.toDouble() ?? 0.0,
      distanceM: distM,
      distanceCm: distCm,
      corners2d: parsedCorners,
      polygon2d: parsedPolygon,
    );
  }

  Uint8List? get wireframeImageBytes {
    if (wireframeImageBase64 == null) return null;
    try {
      final cleanBase64 = wireframeImageBase64!.contains(',')
          ? wireframeImageBase64!.split(',').last
          : wireframeImageBase64!;
      return base64Decode(cleanBase64);
    } catch (_) {
      return null;
    }
  }

  DimensionResult copyWith({
    bool? success,
    String? method,
    bool? accepted,
    List<String>? reasonCodes,
    double? lengthCm,
    double? widthCm,
    double? heightCm,
    double? volumetricWeightKg,
    double? actualWeightKg,
    double? billableWeightKg,
    String? billingBasis,
    String? wireframeImageBase64,
    double? latencyMs,
    double? distanceM,
    double? distanceCm,
    List<List<double>>? corners2d,
    List<List<double>>? polygon2d,
    DateTime? timestamp,
  }) {
    final l = lengthCm ?? this.lengthCm;
    final w = widthCm ?? this.widthCm;
    final h = heightCm ?? this.heightCm;
    final vol = volumetricWeightKg ?? (l * w * h / 5000.0);
    final actual = actualWeightKg ?? this.actualWeightKg;
    final billable = billableWeightKg ?? (actual != null && actual > vol ? actual : vol);
    final basis = billingBasis ?? ((actual != null && actual > vol) ? 'Actual Weight' : 'Volumetric Weight');

    return DimensionResult(
      success: success ?? this.success,
      method: method ?? this.method,
      accepted: accepted ?? this.accepted,
      reasonCodes: reasonCodes ?? this.reasonCodes,
      lengthCm: l,
      widthCm: w,
      heightCm: h,
      volumetricWeightKg: vol,
      actualWeightKg: actual,
      billableWeightKg: billable,
      billingBasis: basis,
      wireframeImageBase64: wireframeImageBase64 ?? this.wireframeImageBase64,
      latencyMs: latencyMs ?? this.latencyMs,
      distanceM: distanceM ?? this.distanceM,
      distanceCm: distanceCm ?? this.distanceCm,
      corners2d: corners2d ?? this.corners2d,
      polygon2d: polygon2d ?? this.polygon2d,
      timestamp: timestamp ?? this.timestamp,
    );
  }

  String formatReceipt() {
    return '''
📦 BOXDIM COURIER BILLING RECEIPT
---------------------------------
Timestamp: ${timestamp.toIso8601String()}
Method:    $method
Dimensions:
  Length: ${lengthCm.toStringAsFixed(1)} cm
  Width:  ${widthCm.toStringAsFixed(1)} cm
  Height: ${heightCm.toStringAsFixed(1)} cm
---------------------------------
Volumetric Wt: ${volumetricWeightKg.toStringAsFixed(2)} kg (L*W*H/5000)
Actual Weight: ${actualWeightKg != null ? '${actualWeightKg!.toStringAsFixed(2)} kg' : 'N/A'}
Billable Wt:   ${billableWeightKg.toStringAsFixed(2)} kg
Rule Basis:    $billingBasis
Quality Gate:  ${accepted ? 'PASSED' : 'REJECTED: ${reasonCodes.join(", ")}'}
---------------------------------
Generated by Box Dimensioning AI
''';
  }
}
