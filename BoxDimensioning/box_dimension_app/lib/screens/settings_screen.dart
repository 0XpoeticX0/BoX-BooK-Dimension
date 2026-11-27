import 'package:flutter/material.dart';
import '../services/api_service.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  final _urlController = TextEditingController();
  final _apiService = ApiService();
  String _statusText = 'Checking connection...';
  bool _isOnline = false;
  bool _isChecking = false;

  @override
  void initState() {
    super.initState();
    _urlController.text = _apiService.baseUrl;
    _testConnection();
  }

  Future<void> _testConnection() async {
    setState(() {
      _isChecking = true;
      _statusText = 'Connecting to server...';
    });

    _apiService.updateBaseUrl(_urlController.text.trim());
    final status = await _apiService.checkStatus();

    setState(() {
      _isChecking = false;
      if (status['status'] == 'online') {
        _isOnline = true;
        _statusText = 'Connected to BoxDim AI Backend (${status['local_ip'] ?? 'Local'})';
      } else {
        _isOnline = false;
        _statusText = 'Offline: ${status['error'] ?? status['detail'] ?? 'Could not reach server'}';
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Server & Hardware Settings'),
        backgroundColor: const Color(0xFF0F172A),
      ),
      backgroundColor: const Color(0xFF090D16),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Card(
            color: const Color(0xFF1E293B),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Backend Server IP Address',
                    style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16, color: Colors.white),
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Enter your computer Wi-Fi IP address running Box Dimensioning server:',
                    style: TextStyle(fontSize: 12, color: Color(0xFF94A3B8)),
                  ),
                  const SizedBox(height: 14),
                  TextField(
                    controller: _urlController,
                    style: const TextStyle(color: Colors.white, fontFamily: 'monospace'),
                    decoration: InputDecoration(
                      filled: true,
                      fillColor: const Color(0xFF0F172A),
                      border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
                      prefixIcon: const Icon(Icons.lan_rounded, color: Color(0xFF38BDF8)),
                      hintText: 'http://192.168.0.116:8000',
                      hintStyle: const TextStyle(color: Colors.white30),
                    ),
                  ),
                  const SizedBox(height: 14),
                  SizedBox(
                    width: double.infinity,
                    child: ElevatedButton.icon(
                      onPressed: _isChecking ? null : _testConnection,
                      icon: _isChecking
                          ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                          : const Icon(Icons.sync_rounded),
                      label: const Text('Test Connection & Save'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF0284C7),
                        foregroundColor: Colors.white,
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                      ),
                    ),
                  ),
                  const SizedBox(height: 14),
                  Row(
                    children: [
                      Icon(
                        _isOnline ? Icons.check_circle_rounded : Icons.cancel_rounded,
                        color: _isOnline ? const Color(0xFF10B981) : const Color(0xFFEF4444),
                        size: 18,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          _statusText,
                          style: TextStyle(
                            fontSize: 12,
                            color: _isOnline ? const Color(0xFF34D399) : const Color(0xFFF87171),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 16),
          Card(
            color: const Color(0xFF1E293B),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
            child: const Padding(
              padding: EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Computer Vision Specifications',
                    style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16, color: Colors.white),
                  ),
                  SizedBox(height: 10),
                  _SpecRow(label: 'Calibration Dataset', val: 'OpenCV Chessboard (left01-14)'),
                  _SpecRow(label: 'Calibration RMS Error', val: '0.402 px (Target <= 0.60 px)'),
                  _SpecRow(label: 'Volumetric Divisor', val: '5000 (Courier standard cm³/kg)'),
                  _SpecRow(label: 'Motion Blur Filter', val: 'Laplacian Variance >= 80.0'),
                  _SpecRow(label: 'Boundary Margin', val: '8 px from camera edge'),
                  _SpecRow(label: 'Stereo Min Baseline', val: '0.05 m (5 cm)'),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _SpecRow extends StatelessWidget {
  final String label;
  final String val;

  const _SpecRow({required this.label, required this.val});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 12, color: Color(0xFF94A3B8))),
          Text(val, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: Colors.white)),
        ],
      ),
    );
  }
}
