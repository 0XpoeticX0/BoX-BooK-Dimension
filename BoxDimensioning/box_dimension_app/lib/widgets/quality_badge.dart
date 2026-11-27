import 'package:flutter/material.dart';

class QualityBadge extends StatelessWidget {
  final bool accepted;
  final List<String> reasonCodes;

  const QualityBadge({
    super.key,
    required this.accepted,
    required this.reasonCodes,
  });

  @override
  Widget build(BuildContext context) {
    if (accepted) {
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
        decoration: BoxDecoration(
          color: const Color(0xFF10B981).withValues(alpha: 0.1),
          borderRadius: BorderRadius.circular(6),
          border: Border.all(color: const Color(0xFF10B981).withValues(alpha: 0.3)),
        ),
        child: const Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.check_circle_outline_rounded, color: Color(0xFF10B981), size: 14),
            SizedBox(width: 6),
            Text(
              'QUALITY GATE: ACCEPTED',
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 11,
                fontWeight: FontWeight.w700,
                color: Color(0xFF10B981),
                letterSpacing: 0.5,
              ),
            ),
          ],
        ),
      );
    } else {
      final text = reasonCodes.isNotEmpty ? reasonCodes.join(', ') : 'UNRELIABLE FRAME';
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
        decoration: BoxDecoration(
          color: const Color(0xFFEF4444).withValues(alpha: 0.1),
          borderRadius: BorderRadius.circular(6),
          border: Border.all(color: const Color(0xFFEF4444).withValues(alpha: 0.3)),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.error_outline_rounded, color: Color(0xFFEF4444), size: 14),
            const SizedBox(width: 6),
            Flexible(
              child: Text(
                'QUALITY GATE REJECTED: $text',
                style: const TextStyle(
                  fontFamily: 'monospace',
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                  color: Color(0xFFEF4444),
                  letterSpacing: 0.5,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
        ),
      );
    }
  }
}
