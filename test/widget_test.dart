
import 'package:flutter_test/flutter_test.dart';
import 'package:dental_caries_benchmark/main.dart';

void main() {
  testWidgets('Dental Caries Benchmark dashboard loads',
      (WidgetTester tester) async {
    await tester.pumpWidget(const DentalBenchmarkApp());

    expect(find.text('Dental Caries'), findsOneWidget);
    expect(find.text('Mobile Model Benchmark'), findsOneWidget);
    expect(find.text('OPPO A92'), findsOneWidget);
  });
}
