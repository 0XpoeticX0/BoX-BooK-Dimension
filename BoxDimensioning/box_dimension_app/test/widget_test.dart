import 'package:flutter_test/flutter_test.dart';
import 'package:box_dimension_app/main.dart';

void main() {
  testWidgets('BoxDimensionApp smoke test', (WidgetTester tester) async {
    await tester.pumpWidget(const BoxDimensionApp());
    expect(find.text('BoxDim'), findsOneWidget);
    expect(find.text('Single-View'), findsOneWidget);
    expect(find.text('2-Shot Stereo'), findsOneWidget);
  });
}
