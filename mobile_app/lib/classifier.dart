import 'dart:convert';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class DiseaseAdvice {
  final String name;
  final String symptoms;
  final String treatment;
  final String prevention;

  const DiseaseAdvice({
    required this.name,
    required this.symptoms,
    required this.treatment,
    required this.prevention,
  });

  factory DiseaseAdvice.fromJson(Map<String, dynamic> json, String fallback) {
    return DiseaseAdvice(
      name: (json['name'] as String?) ?? fallback,
      symptoms: (json['symptoms'] as String?) ?? 'N/A',
      treatment:
          (json['treatment'] as String?) ??
          'Consult your local agriculture officer (KVK).',
      prevention: (json['prevention'] as String?) ?? 'N/A',
    );
  }
}

class PredictionCandidate {
  final String className;
  final double probability;

  const PredictionCandidate(this.className, this.probability);
}

enum RiskLevel { healthy, medium, high }

class PredictionResult {
  final List<PredictionCandidate> top3;
  final double gateScore;
  final bool isUnsupported;
  final bool isUnsure;
  final bool isCaution;
  final RiskLevel riskLevel;

  const PredictionResult({
    required this.top3,
    required this.gateScore,
    required this.isUnsupported,
    required this.isUnsure,
    required this.isCaution,
    required this.riskLevel,
  });

  PredictionCandidate get best => top3.first;
}

/// Decodes bytes, fixes EXIF rotation, resizes to 224x224, and packs
/// RGB float32 values in [0..255] inside a background isolate.
Float32List _preprocessImageBytes(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw const FormatException('Could not decode image bytes.');
  }
  final oriented = img.bakeOrientation(decoded);
  final resized = img.copyResize(
    oriented,
    width: FieldGuardClassifier.imgSize,
    height: FieldGuardClassifier.imgSize,
    interpolation: img.Interpolation.linear,
  );

  final buffer = Float32List(
    FieldGuardClassifier.imgSize * FieldGuardClassifier.imgSize * 3,
  );
  int idx = 0;
  for (int y = 0; y < FieldGuardClassifier.imgSize; y++) {
    for (int x = 0; x < FieldGuardClassifier.imgSize; x++) {
      final p = resized.getPixel(x, y);
      buffer[idx++] = p.r.toDouble();
      buffer[idx++] = p.g.toDouble();
      buffer[idx++] = p.b.toDouble();
    }
  }
  return buffer;
}

class FieldGuardClassifier {
  static const int imgSize = 224;
  static const double confidenceThreshold = 0.60;
  static const double gateThreshold = 0.50;
  static const Set<String> lessReliable = {
    'Cotton___Curl_Virus',
    'Cotton___Fusarium_Wilt',
  };
  static const Set<String> highRiskClasses = {
    'Potato___Late_blight',
    'Tomato___Late_blight',
    'Rice___Leaf_Blast',
    'Rice___Bacterial_Leaf_Blight',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Chilli___Curl_Virus',
    'Cotton___Curl_Virus',
    'Cotton___Fusarium_Wilt',
  };

  static RiskLevel riskForClass(String className) {
    final lower = className.toLowerCase();
    if (lower.contains('healthy')) return RiskLevel.healthy;
    if (highRiskClasses.contains(className)) return RiskLevel.high;
    return RiskLevel.medium;
  }

  Interpreter? _interpreter;
  List<String> _classes = const [];
  List<double>? _gateCoef;
  double _gateIntercept = 0.0;
  int _probsOutIdx = -1;
  int _featsOutIdx = -1;
  final Map<String, Map<String, DiseaseAdvice>> _adviceByLang = {};

  bool get isLoaded => _interpreter != null;

  Future<void> load() async {
    if (_interpreter != null) return;

    final classesRaw = await rootBundle.loadString(
      'assets/class_names_v3.json',
    );
    _classes = (jsonDecode(classesRaw) as List<dynamic>).cast<String>();

    final gateRaw = await rootBundle.loadString('assets/gate.json');
    final gateJson = jsonDecode(gateRaw) as Map<String, dynamic>;
    _gateCoef = (gateJson['coef'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);
    _gateIntercept = (gateJson['intercept'] as num).toDouble();

    final adviceFiles = {
      'en': 'assets/recovery_advice.json',
      'te': 'assets/recovery_advice_te.json',
      'hi': 'assets/recovery_advice_hi.json',
      'pa': 'assets/recovery_advice_pa.json',
    };
    for (final entry in adviceFiles.entries) {
      final raw = await rootBundle.loadString(entry.value);
      final map = jsonDecode(raw) as Map<String, dynamic>;
      _adviceByLang[entry.key] = map.map(
        (k, v) => MapEntry(
          k,
          DiseaseAdvice.fromJson(
            v as Map<String, dynamic>,
            k.replaceAll('___', ' - ').replaceAll('_', ' '),
          ),
        ),
      );
    }

    final interpreter = await Interpreter.fromAsset('assets/fieldguard.tflite');
    final outputs = interpreter.getOutputTensors();
    for (int i = 0; i < outputs.length; i++) {
      final lastDim = outputs[i].shape.last;
      if (lastDim == _classes.length) {
        _probsOutIdx = i;
      } else if (lastDim == _gateCoef!.length) {
        _featsOutIdx = i;
      }
    }
    if (_probsOutIdx == -1 || _featsOutIdx == -1) {
      interpreter.close();
      throw StateError(
        'Unexpected TFLite output tensors: '
        '${outputs.map((t) => t.shape).toList()}',
      );
    }
    _interpreter = interpreter;
  }

  DiseaseAdvice getAdvice(String className, String langCode) {
    return _adviceByLang[langCode]?[className] ??
        _adviceByLang['en']?[className] ??
        DiseaseAdvice(
          name: className.replaceAll('___', ' - ').replaceAll('_', ' '),
          symptoms: 'N/A',
          treatment: 'Consult your local agriculture officer (KVK).',
          prevention: 'N/A',
        );
  }

  Future<PredictionResult> predictBytes(Uint8List imageBytes) async {
    await load();
    final interpreter = _interpreter!;

    // Preprocess in a background isolate so the UI stays smooth
    final flatInput = await Isolate.run(() => _preprocessImageBytes(imageBytes));

    final inputTensor = [
      List.generate(
        imgSize,
        (y) => List.generate(imgSize, (x) {
          final base = (y * imgSize + x) * 3;
          return [flatInput[base], flatInput[base + 1], flatInput[base + 2]];
        }),
      ),
    ];

    final probsOut = List.generate(
      1,
      (_) => List<double>.filled(_classes.length, 0.0),
    );
    final featsOut = List.generate(
      1,
      (_) => List<double>.filled(_gateCoef!.length, 0.0),
    );

    final outputs = <int, Object>{
      _probsOutIdx: probsOut,
      _featsOutIdx: featsOut,
    };
    interpreter.runForMultipleInputs([inputTensor], outputs);

    final probs = probsOut[0];
    final feats = featsOut[0];

    // Logistic sigmoid gate check (exact match to gate.json / app.py)
    double z = _gateIntercept;
    final coef = _gateCoef!;
    for (int i = 0; i < coef.length; i++) {
      z += feats[i] * coef[i];
    }
    z = z.clamp(-50.0, 50.0);
    final gateProb = 1.0 / (1.0 + math.exp(-z));

    final indices = List<int>.generate(_classes.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final top3 = indices
        .take(3)
        .map((i) => PredictionCandidate(_classes[i], probs[i]))
        .toList(growable: false);

    final best = top3.first;
    return PredictionResult(
      top3: top3,
      gateScore: gateProb,
      isUnsupported: gateProb < gateThreshold,
      isUnsure: best.probability < confidenceThreshold,
      isCaution:
          lessReliable.contains(best.className) ||
          best.className.startsWith('Rice___'),
      riskLevel: riskForClass(best.className),
    );
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}
