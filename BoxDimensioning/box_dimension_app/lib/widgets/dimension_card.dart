import 'package:flutter/material.dart';
import '../models/dimension_result.dart';

class DimensionCard extends StatelessWidget {
  final DimensionResult result;

  const DimensionCard({super.key, required this.result});

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: const Color(0xFF141619),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0xFF26292E), width: 1),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Header Bar
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
            decoration: const BoxDecoration(
              color: Color(0xFF0C0D0F),
              borderRadius: BorderRadius.vertical(top: Radius.circular(11)),
              border: Border(bottom: BorderSide(color: Color(0xFF26292E))),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text(
                  'METRIC DIMENSIONS',
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 10,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.5,
                    color: Color(0xFF8E9299),
                  ),
                ),
                Text(
                  '${result.latencyMs.toStringAsFixed(0)} ms',
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 10,
                    color: Color(0xFF5A5E66),
                  ),
                ),
              ],
            ),
          ),

          // L x W x H 3-Column Tabular Grid
          Row(
            children: [
              _buildDimensionCell('Length', result.lengthCm),
              _buildDivider(),
              _buildDimensionCell('Width', result.widthCm),
              _buildDivider(),
              _buildDimensionCell('Height', result.heightCm),
            ],
          ),

          const Divider(height: 1, color: Color(0xFF26292E)),

          // Volumetric Analysis Row
          Padding(
            padding: const EdgeInsets.all(14),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Volumetric Weight',
                      style: TextStyle(fontSize: 12, color: Color(0xFF8E9299), fontWeight: FontWeight.w500),
                    ),
                    const Text(
                      'L × W × H ÷ 5000',
                      style: TextStyle(fontFamily: 'monospace', fontSize: 10, color: Color(0xFF5A5E66)),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '${result.volumetricWeightKg.toStringAsFixed(2)} kg',
                      style: const TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                        fontFamily: 'monospace',
                        color: Color(0xFFF4F4F6),
                      ),
                    ),
                  ],
                ),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                  decoration: BoxDecoration(
                    color: const Color(0xFFFF5500).withValues(alpha: 0.08),
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: const Color(0xFFFF5500).withValues(alpha: 0.3)),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      const Text(
                        'BILLABLE WEIGHT',
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 10,
                          fontWeight: FontWeight.w700,
                          letterSpacing: 0.5,
                          color: Color(0xFFFF5500),
                        ),
                      ),
                      const SizedBox(height: 2),
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.baseline,
                        textBaseline: TextBaseline.alphabetic,
                        children: [
                          Text(
                            result.billableWeightKg.toStringAsFixed(2),
                            style: const TextStyle(
                              fontSize: 22,
                              fontWeight: FontWeight.w800,
                              fontFamily: 'monospace',
                              letterSpacing: -1,
                              color: Color(0xFFFF5500),
                            ),
                          ),
                          const SizedBox(width: 3),
                          const Text(
                            'kg',
                            style: TextStyle(
                              fontSize: 12,
                              fontFamily: 'monospace',
                              color: Color(0xFF8E9299),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDimensionCell(String label, double val) {
    return Expanded(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 14, horizontal: 8),
        child: Column(
          children: [
            Text(
              label,
              style: const TextStyle(
                fontSize: 11,
                fontWeight: FontWeight.w500,
                color: Color(0xFF8E9299),
              ),
            ),
            const SizedBox(height: 4),
            Text(
              val.toStringAsFixed(1),
              style: const TextStyle(
                fontSize: 26,
                fontWeight: FontWeight.w700,
                fontFamily: 'monospace',
                letterSpacing: -1,
                color: Color(0xFFF4F4F6),
              ),
            ),
            const Text(
              'cm',
              style: TextStyle(
                fontSize: 10,
                fontFamily: 'monospace',
                color: Color(0xFF5A5E66),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildDivider() {
    return Container(
      width: 1,
      height: 48,
      color: const Color(0xFF26292E),
    );
  }
}
