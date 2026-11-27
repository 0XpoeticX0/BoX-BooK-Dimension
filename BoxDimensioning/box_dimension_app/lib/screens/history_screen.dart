import 'package:flutter/material.dart';
import 'package:share_plus/share_plus.dart';
import '../models/dimension_result.dart';

class HistoryScreen extends StatelessWidget {
  final List<DimensionResult> history;

  const HistoryScreen({super.key, required this.history});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Measurement History'),
        backgroundColor: const Color(0xFF0F172A),
      ),
      backgroundColor: const Color(0xFF090D16),
      body: history.isEmpty
          ? const Center(
              child: Text(
                'No packages scanned yet.\nScan a box to see results here.',
                textAlign: TextAlign.center,
                style: TextStyle(color: Color(0xFF94A3B8)),
              ),
            )
          : ListView.builder(
              padding: const EdgeInsets.all(16),
              itemCount: history.length,
              itemBuilder: (context, index) {
                final item = history[index];
                return Card(
                  color: const Color(0xFF1E293B),
                  margin: const EdgeInsets.only(bottom: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  child: ListTile(
                    contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                    leading: Container(
                      width: 44,
                      height: 44,
                      decoration: BoxDecoration(
                        color: const Color(0xFF0F172A),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: const Icon(Icons.inventory_2_outlined, color: Color(0xFF38BDF8)),
                    ),
                    title: Text(
                      '${item.lengthCm.toStringAsFixed(1)} × ${item.widthCm.toStringAsFixed(1)} × ${item.heightCm.toStringAsFixed(1)} cm',
                      style: const TextStyle(fontWeight: FontWeight.bold, color: Colors.white),
                    ),
                    subtitle: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const SizedBox(height: 4),
                        Text(
                          'Vol: ${item.volumetricWeightKg.toStringAsFixed(2)} kg  •  Billable: ${item.billableWeightKg.toStringAsFixed(2)} kg',
                          style: const TextStyle(fontSize: 12, color: Color(0xFF94A3B8)),
                        ),
                        Text(
                          item.method,
                          style: const TextStyle(fontSize: 10, color: Color(0xFF38BDF8)),
                        ),
                      ],
                    ),
                    trailing: IconButton(
                      icon: const Icon(Icons.share_rounded, color: Color(0xFF06B6D4)),
                      onPressed: () {
                        SharePlus.instance.share(ShareParams(text: item.formatReceipt()));
                      },
                    ),
                  ),
                );
              },
            ),
    );
  }
}
