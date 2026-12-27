import 'dart:typed_data';

import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:url_launcher/url_launcher.dart';

import 'classifier.dart';
import 'i18n.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FieldGuardApp());
}

class FieldGuardApp extends StatelessWidget {
  const FieldGuardApp({super.key});

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF1F6E3D);
    return MaterialApp(
      title: 'Field Gaurd',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: seed,
          surface: const Color(0xFFF6F8F5),
        ),
        scaffoldBackgroundColor: const Color(0xFFF6F8F5),
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final FieldGuardClassifier _classifier = FieldGuardClassifier();
  final ImagePicker _picker = ImagePicker();

  int _langIndex = 0; // Default: Telugu
  bool _loadingModel = true;
  bool _analyzing = false;
  String? _errorText;
  Uint8List? _imageBytes;
  PredictionResult? _result;

  AppStrings get _t => kSupportedLanguages[_langIndex];

  @override
  void initState() {
    super.initState();
    _initModel();
  }

  Future<void> _initModel() async {
    try {
      await _classifier.load();
    } catch (e) {
      if (!mounted) return;
      setState(() => _errorText = 'Model load error: $e');
    } finally {
      if (mounted) {
        setState(() => _loadingModel = false);
      }
    }
  }

  Future<void> _pickAndPredict(ImageSource source) async {
    if (_analyzing) return;
    try {
      final picked = await _picker.pickImage(
        source: source,
        maxWidth: 1600,
        maxHeight: 1600,
        imageQuality: 92,
      );
      if (picked == null) return;

      final bytes = await picked.readAsBytes();
      setState(() {
        _imageBytes = bytes;
        _result = null;
        _errorText = null;
        _analyzing = true;
      });

      final res = await _classifier.predictBytes(bytes);
      if (!mounted) return;
      setState(() => _result = res);
    } on FormatException {
      if (!mounted) return;
      setState(() => _errorText = _t.invalidImg);
    } catch (e) {
      if (!mounted) return;
      setState(() => _errorText = 'Error: $e');
    } finally {
      if (mounted) {
        setState(() => _analyzing = false);
      }
    }
  }

  Future<void> _callKcc() async {
    final uri = Uri(scheme: 'tel', path: '18001801551');
    if (await canLaunchUrl(uri)) {
      await launchUrl(uri);
    }
  }

  @override
  void dispose() {
    _classifier.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        backgroundColor: cs.primary,
        foregroundColor: cs.onPrimary,
        title: Row(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: Image.asset(
                'assets/logo.png',
                width: 30,
                height: 30,
                fit: BoxFit.cover,
              ),
            ),
            const SizedBox(width: 10),
            const Text(
              'Field Gaurd',
              style: TextStyle(fontWeight: FontWeight.w700),
            ),
          ],
        ),
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 28),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Language selector chips
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: Row(
                  children: List.generate(kSupportedLanguages.length, (i) {
                    final selected = i == _langIndex;
                    return Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ChoiceChip(
                        label: Text(
                          kSupportedLanguages[i].label,
                          style: TextStyle(
                            fontWeight:
                                selected ? FontWeight.w700 : FontWeight.w500,
                          ),
                        ),
                        selected: selected,
                        onSelected: (_) => setState(() => _langIndex = i),
                      ),
                    );
                  }),
                ),
              ),
              const SizedBox(height: 10),

              // Offline badge
              Align(
                alignment: Alignment.centerLeft,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10,
                    vertical: 5,
                  ),
                  decoration: BoxDecoration(
                    color: const Color(0xFFE1F3E6),
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(
                        Icons.offline_pin_rounded,
                        size: 16,
                        color: Color(0xFF1F6E3D),
                      ),
                      const SizedBox(width: 6),
                      Text(
                        _t.offlineBadge,
                        style: const TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                          color: Color(0xFF18552F),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 8),
              Text(
                _t.subtitle,
                style: TextStyle(
                  fontSize: 13.5,
                  color: Colors.grey.shade800,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 14),

              // Camera / Gallery action buttons
              Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: (_loadingModel || _analyzing)
                          ? null
                          : () => _pickAndPredict(ImageSource.camera),
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      icon: const Icon(Icons.camera_alt_rounded),
                      label: Text(
                        _t.camera,
                        style: const TextStyle(
                          fontSize: 15,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: (_loadingModel || _analyzing)
                          ? null
                          : () => _pickAndPredict(ImageSource.gallery),
                      style: OutlinedButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        side: BorderSide(color: cs.primary, width: 1.4),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      icon: const Icon(Icons.photo_library_rounded),
                      label: Text(
                        _t.gallery,
                        style: const TextStyle(
                          fontSize: 15,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 16),

              if (_loadingModel)
                const Center(
                  child: Padding(
                    padding: EdgeInsets.all(24),
                    child: CircularProgressIndicator(),
                  ),
                ),

              if (_errorText != null) _buildAlertCard(_errorText!, Colors.red),

              if (_imageBytes == null && !_loadingModel)
                _buildEmptyPlaceholder()
              else if (_imageBytes != null)
                ClipRRect(
                  borderRadius: BorderRadius.circular(16),
                  child: AspectRatio(
                    aspectRatio: 4 / 3,
                    child: Image.memory(_imageBytes!, fit: BoxFit.cover),
                  ),
                ),

              if (_analyzing) ...[
                const SizedBox(height: 18),
                Center(
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const SizedBox(
                        width: 18,
                        height: 18,
                        child: CircularProgressIndicator(strokeWidth: 2.5),
                      ),
                      const SizedBox(width: 10),
                      Text(
                        _t.analyzing,
                        style: const TextStyle(
                          fontSize: 15,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                ),
              ],

              if (_result != null) ...[
                const SizedBox(height: 16),
                _buildResultSection(_result!),
              ],

              const SizedBox(height: 16),
              Text(
                _t.note,
                style: TextStyle(fontSize: 12.5, color: Colors.grey.shade700),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 12),

              // Kisan Call Centre helpline card
              Card(
                color: const Color(0xFFEAF3FB),
                elevation: 0,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(14),
                  side: const BorderSide(color: Color(0xFFBED8EE)),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        _t.kccText,
                        style: const TextStyle(
                          fontSize: 13.5,
                          color: Color(0xFF14456E),
                          height: 1.35,
                        ),
                      ),
                      const SizedBox(height: 10),
                      FilledButton.tonalIcon(
                        onPressed: _callKcc,
                        icon: const Icon(Icons.call_rounded),
                        label: Text('${_t.callKcc} (1800-180-1551)'),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildEmptyPlaceholder() {
    return Container(
      padding: const EdgeInsets.symmetric(vertical: 42, horizontal: 20),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.grey.shade300),
      ),
      child: Column(
        children: [
          Icon(Icons.spa_rounded, size: 52, color: Colors.green.shade300),
          const SizedBox(height: 10),
          Text(
            _t.emptyHint,
            textAlign: TextAlign.center,
            style: TextStyle(fontSize: 14, color: Colors.grey.shade700),
          ),
        ],
      ),
    );
  }

  Widget _buildAlertCard(String message, MaterialColor color) {
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: color.shade50,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: color.shade300),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(Icons.warning_amber_rounded, color: color.shade800),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: TextStyle(
                fontSize: 14,
                color: color.shade900,
                height: 1.35,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildResultSection(PredictionResult res) {
    if (res.isUnsupported || res.isUnsure) {
      final msg = res.isUnsupported ? _t.unsupported : _t.unsure;
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildAlertCard(msg, Colors.amber),
          Card(
            elevation: 0,
            color: Colors.white,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(14),
              side: BorderSide(color: Colors.grey.shade300),
            ),
            child: ExpansionTile(
              title: Text(
                _t.others,
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
              children: res.top3
                  .map(
                    (c) => ListTile(
                      dense: true,
                      title: Text(
                        _classifier.getAdvice(c.className, _t.code).name,
                      ),
                      trailing: Text(
                        '${(c.probability * 100).round()}%',
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                    ),
                  )
                  .toList(),
            ),
          ),
        ],
      );
    }

    final bestAdvice = _classifier.getAdvice(res.best.className, _t.code);
    final pct = (res.best.probability * 100).round();

    final (
      Color accent,
      Color bgTint,
      Color borderTint,
      String riskLabel,
      IconData riskIcon,
    ) = switch (res.riskLevel) {
      RiskLevel.healthy => (
        const Color(0xFF1B8A3C),
        const Color(0xFFEDF9F0),
        const Color(0xFF9AD9AC),
        _t.riskLow,
        Icons.check_circle_rounded,
      ),
      RiskLevel.medium => (
        const Color(0xFFD49200),
        const Color(0xFFFFF8E1),
        const Color(0xFFFFD54F),
        _t.riskMedium,
        Icons.error_rounded,
      ),
      RiskLevel.high => (
        const Color(0xFFC62828),
        const Color(0xFFFFEBEE),
        const Color(0xFFEF9A9A),
        _t.riskHigh,
        Icons.dangerous_rounded,
      ),
    };

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Card(
          elevation: 0,
          color: bgTint,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: BorderSide(color: borderTint, width: 1.8),
          ),
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // Green / Yellow / Red status pill
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10,
                    vertical: 6,
                  ),
                  decoration: BoxDecoration(
                    color: accent,
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(riskIcon, size: 16, color: Colors.white),
                      const SizedBox(width: 6),
                      Flexible(
                        child: Text(
                          riskLabel,
                          style: const TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w700,
                            color: Colors.white,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 12),
                Text(
                  _t.result,
                  style: TextStyle(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                    color: accent,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  bestAdvice.name,
                  style: const TextStyle(
                    fontSize: 21,
                    fontWeight: FontWeight.w800,
                    height: 1.25,
                  ),
                ),
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      _t.confidence,
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color: Colors.grey.shade800,
                      ),
                    ),
                    Text(
                      '$pct%',
                      style: TextStyle(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w800,
                        color: accent,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: LinearProgressIndicator(
                    value: res.best.probability.clamp(0.0, 1.0),
                    minHeight: 9,
                    color: accent,
                    backgroundColor: Colors.white.withValues(alpha: 0.8),
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  '${_t.others}:',
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: Colors.grey.shade800,
                  ),
                ),
                const SizedBox(height: 4),
                for (final c in res.top3.skip(1))
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 2),
                    child: Text(
                      '• ${_classifier.getAdvice(c.className, _t.code).name} '
                      '(${(c.probability * 100).round()}%)',
                      style: const TextStyle(fontSize: 13.5),
                    ),
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        if (res.isCaution) _buildAlertCard(_t.caution, Colors.orange),
        _buildInfoCard(_t.symptoms, bestAdvice.symptoms, Icons.visibility_rounded),
        const SizedBox(height: 10),
        _buildInfoCard(_t.treatment, bestAdvice.treatment, Icons.healing_rounded),
        const SizedBox(height: 10),
        _buildInfoCard(_t.prevention, bestAdvice.prevention, Icons.shield_rounded),
      ],
    );
  }

  Widget _buildInfoCard(String title, String body, IconData icon) {
    return Card(
      elevation: 0,
      color: Colors.white,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(color: Colors.grey.shade200),
      ),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(icon, size: 18, color: const Color(0xFF1F6E3D)),
                const SizedBox(width: 8),
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Text(
              body,
              style: const TextStyle(fontSize: 14, height: 1.4),
            ),
          ],
        ),
      ),
    );
  }
}
