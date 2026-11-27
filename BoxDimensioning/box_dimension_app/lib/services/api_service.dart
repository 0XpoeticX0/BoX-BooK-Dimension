import 'dart:convert';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import '../models/dimension_result.dart';

class ApiService {
  static final ApiService _instance = ApiService._internal();
  factory ApiService() => _instance;
  ApiService._internal();

  // Primary server address: 127.0.0.1:8000 via USB adb reverse, or 192.168.0.116:8000 via local Wi-Fi
  String baseUrl = 'http://127.0.0.1:8000';

  static const List<String> candidateUrls = [
    'http://127.0.0.1:8000',
    'http://192.168.0.116:8000',
    'http://10.0.2.2:8000',
  ];

  void updateBaseUrl(String newUrl) {
    if (!newUrl.startsWith('http://') && !newUrl.startsWith('https://')) {
      newUrl = 'http://$newUrl';
    }
    baseUrl = newUrl.replaceAll(RegExp(r'/+$'), '');
  }

  Future<String> findWorkingBaseUrl() async {
    // 1. Check current baseUrl
    try {
      final res = await http.get(Uri.parse('$baseUrl/api/status')).timeout(const Duration(milliseconds: 1500));
      if (res.statusCode == 200) return baseUrl;
    } catch (_) {}

    // 2. Probe candidate endpoints
    for (final candidate in candidateUrls) {
      if (candidate == baseUrl) continue;
      try {
        final res = await http.get(Uri.parse('$candidate/api/status')).timeout(const Duration(milliseconds: 1500));
        if (res.statusCode == 200) {
          baseUrl = candidate;
          return candidate;
        }
      } catch (_) {}
    }
    return baseUrl;
  }

  Future<Map<String, dynamic>> checkStatus() async {
    try {
      await findWorkingBaseUrl();
      final res = await http.get(Uri.parse('$baseUrl/api/status')).timeout(const Duration(seconds: 4));
      if (res.statusCode == 200) {
        return jsonDecode(res.body) as Map<String, dynamic>;
      }
      return {'status': 'error', 'detail': 'HTTP ${res.statusCode}'};
    } catch (e) {
      return {'status': 'offline', 'error': e.toString()};
    }
  }

  Future<DimensionResult> dimensionSingle(XFile imageFile, {double? actualWeight}) async {
    await findWorkingBaseUrl();
    final uri = Uri.parse('$baseUrl/api/dimension/single');
    final request = http.MultipartRequest('POST', uri);

    if (imageFile.path.isNotEmpty) {
      request.files.add(await http.MultipartFile.fromPath(
        'image',
        imageFile.path,
        filename: imageFile.name.isNotEmpty ? imageFile.name : 'capture.jpg',
      ));
    } else {
      final bytes = await imageFile.readAsBytes();
      request.files.add(http.MultipartFile.fromBytes(
        'image',
        bytes,
        filename: 'capture.jpg',
      ));
    }

    if (actualWeight != null && actualWeight > 0) {
      request.fields['actual_weight_kg'] = actualWeight.toString();
    }

    final streamedResponse = await request.send().timeout(const Duration(seconds: 30));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode == 200) {
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      return DimensionResult.fromJson(data);
    } else {
      throw Exception('Server error (${response.statusCode}): ${response.body}');
    }
  }

  Future<DimensionResult> dimensionMultiView(
    XFile frame1,
    XFile frame2, {
    double? actualWeight,
    double baselineCm = 15.0,
  }) async {
    await findWorkingBaseUrl();
    final uri = Uri.parse('$baseUrl/api/dimension/multiview');
    final request = http.MultipartRequest('POST', uri);

    if (frame1.path.isNotEmpty) {
      request.files.add(await http.MultipartFile.fromPath('frame1', frame1.path, filename: 'frame1.jpg'));
    } else {
      final b1 = await frame1.readAsBytes();
      request.files.add(http.MultipartFile.fromBytes('frame1', b1, filename: 'frame1.jpg'));
    }

    if (frame2.path.isNotEmpty) {
      request.files.add(await http.MultipartFile.fromPath('frame2', frame2.path, filename: 'frame2.jpg'));
    } else {
      final b2 = await frame2.readAsBytes();
      request.files.add(http.MultipartFile.fromBytes('frame2', b2, filename: 'frame2.jpg'));
    }

    request.fields['baseline_cm'] = baselineCm.toString();

    if (actualWeight != null && actualWeight > 0) {
      request.fields['actual_weight_kg'] = actualWeight.toString();
    }

    final streamedResponse = await request.send().timeout(const Duration(seconds: 60));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode == 200) {
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      return DimensionResult.fromJson(data);
    } else {
      throw Exception('Multi-view error (${response.statusCode}): ${response.body}');
    }
  }

  /// High-reliability video sweep measurement with disk streaming and 90s timeout
  Future<DimensionResult> dimensionVideo(XFile videoFile, {double? actualWeight}) async {
    await findWorkingBaseUrl();
    final uri = Uri.parse('$baseUrl/api/dimension/video');
    final request = http.MultipartRequest('POST', uri);

    // Stream directly from storage file to prevent RAM exhaustion and upload stalling
    if (videoFile.path.isNotEmpty) {
      request.files.add(await http.MultipartFile.fromPath(
        'video',
        videoFile.path,
        filename: videoFile.name.isNotEmpty ? videoFile.name : 'sweep.mp4',
      ));
    } else {
      final bytes = await videoFile.readAsBytes();
      request.files.add(http.MultipartFile.fromBytes(
        'video',
        bytes,
        filename: 'sweep.mp4',
      ));
    }

    if (actualWeight != null && actualWeight > 0) {
      request.fields['actual_weight_kg'] = actualWeight.toString();
    }

    // 90 second timeout allows full upload and fast multi-frame 3D triangulation
    final streamedResponse = await request.send().timeout(const Duration(seconds: 90));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode == 200) {
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      return DimensionResult.fromJson(data);
    } else {
      throw Exception('Video sweep error (${response.statusCode}): ${response.body}');
    }
  }

  /// Detect multiple objects in view with bounding boxes and estimated distance
  Future<List<Map<String, dynamic>>> detectObjects(XFile imageFile) async {
    try {
      await findWorkingBaseUrl();
      final uri = Uri.parse('$baseUrl/api/detect/objects');
      final request = http.MultipartRequest('POST', uri);

      if (imageFile.path.isNotEmpty) {
        request.files.add(await http.MultipartFile.fromPath('image', imageFile.path, filename: 'frame.jpg'));
      } else {
        final bytes = await imageFile.readAsBytes();
        request.files.add(http.MultipartFile.fromBytes('image', bytes, filename: 'frame.jpg'));
      }

      final streamedResponse = await request.send().timeout(const Duration(seconds: 8));
      final response = await http.Response.fromStream(streamedResponse);
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        return List<Map<String, dynamic>>.from(data['objects'] ?? []);
      }
    } catch (_) {}
    return [];
  }

  /// Interactive Tap-to-Track: focus on a specific tapped coordinate and calculate
  /// its 3D edges, distance, metric dimensions, volumetric weight and 3D textured model
  Future<DimensionResult> trackAndMeasureAtPoint(
    XFile imageFile,
    double normX,
    double normY, {
    double? actualWeight,
  }) async {
    await findWorkingBaseUrl();
    final uri = Uri.parse('$baseUrl/api/track/object');
    final request = http.MultipartRequest('POST', uri);

    if (imageFile.path.isNotEmpty) {
      request.files.add(await http.MultipartFile.fromPath('image', imageFile.path, filename: 'target.jpg'));
    } else {
      final bytes = await imageFile.readAsBytes();
      request.files.add(http.MultipartFile.fromBytes('image', bytes, filename: 'target.jpg'));
    }

    request.fields['tap_x'] = normX.clamp(0.0, 1.0).toString();
    request.fields['tap_y'] = normY.clamp(0.0, 1.0).toString();

    if (actualWeight != null && actualWeight > 0) {
      request.fields['actual_weight_kg'] = actualWeight.toString();
    }

    final streamedResponse = await request.send().timeout(const Duration(seconds: 25));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode == 200) {
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      return DimensionResult.fromJson(data);
    } else {
      throw Exception('Target tracking error (${response.statusCode}): ${response.body}');
    }
  }

  Future<DimensionResult> loadDemoSample() async {
    await findWorkingBaseUrl();
    final uri = Uri.parse('$baseUrl/api/sample');
    final res = await http.get(uri).timeout(const Duration(seconds: 10));

    if (res.statusCode == 200) {
      final data = jsonDecode(res.body) as Map<String, dynamic>;
      return DimensionResult.fromJson(data);
    } else {
      throw Exception('Demo load error: ${res.statusCode}');
    }
  }
}
