import 'package:flutter_test/flutter_test.dart';
import 'package:fieldguard_app/main.dart';

void main() {
  testWidgets('FieldGuard app renders title and language selector', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const FieldGuardApp());
    expect(find.text('Field Gaurd'), findsOneWidget);
    expect(find.text('తెలుగు'), findsOneWidget);
    expect(find.text('English'), findsOneWidget);
  });
}
