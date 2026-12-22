import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

void main() {
  runApp(const DentalBenchmarkApp());
}

const MethodChannel openCvChannel = MethodChannel(
  'com.gabeakasia.dental_caries_benchmark/opencv',
);

class DentalBenchmarkApp extends StatelessWidget {
  const DentalBenchmarkApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Dental Caries Benchmark',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF2563EB),
          brightness: Brightness.light,
        ),
        scaffoldBackgroundColor: const Color(0xFFF5F7FB),
        fontFamily: 'Roboto',
      ),
      home: const BenchmarkHomePage(),
    );
  }
}

class Detection {
  final int classId;
  final String label;
  final double confidence;
  final double x1;
  final double y1;
  final double x2;
  final double y2;

  const Detection({
    required this.classId,
    required this.label,
    required this.confidence,
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
  });
}

class DetectionOverlayPainter extends CustomPainter {
  final List<Detection> detections;
  final double imageWidth;
  final double imageHeight;

  DetectionOverlayPainter({
    required this.detections,
    required this.imageWidth,
    required this.imageHeight,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (imageWidth <= 0 || imageHeight <= 0) return;

    // Match Image.file(fit: BoxFit.contain), including the empty margins.
    final fitted = applyBoxFit(
      BoxFit.contain,
      Size(imageWidth, imageHeight),
      size,
    );
    final imageRect = Alignment.center.inscribe(
      fitted.destination,
      Offset.zero & size,
    );

    final boxPaint = Paint()
      ..color = const Color(0xFFFF3B30)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5;

    final labelPaint = Paint()
      ..color = const Color(0xDD111827)
      ..style = PaintingStyle.fill;

    for (final detection in detections) {
      final rect = Rect.fromLTRB(
        imageRect.left + (detection.x1 / imageWidth) * imageRect.width,
        imageRect.top + (detection.y1 / imageHeight) * imageRect.height,
        imageRect.left + (detection.x2 / imageWidth) * imageRect.width,
        imageRect.top + (detection.y2 / imageHeight) * imageRect.height,
      );

      canvas.drawRect(rect, boxPaint);

      final label =
          '${detection.label} ${(detection.confidence * 100).toStringAsFixed(1)}%';
      final textPainter = TextPainter(
        text: TextSpan(
          text: label,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 11,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout(maxWidth: size.width);

      final labelRect = Rect.fromLTWH(
        rect.left,
        (rect.top - textPainter.height - 5)
            .clamp(imageRect.top, imageRect.bottom)
            .toDouble(),
        textPainter.width + 8,
        textPainter.height + 4,
      );

      canvas.drawRRect(
        RRect.fromRectAndRadius(labelRect, const Radius.circular(4)),
        labelPaint,
      );
      textPainter.paint(canvas, Offset(labelRect.left + 4, labelRect.top + 2));
    }
  }

  @override
  bool shouldRepaint(covariant DetectionOverlayPainter oldDelegate) {
    return oldDelegate.detections != detections ||
        oldDelegate.imageWidth != imageWidth ||
        oldDelegate.imageHeight != imageHeight;
  }
}

class BenchmarkHomePage extends StatefulWidget {
  const BenchmarkHomePage({super.key});

  @override
  State<BenchmarkHomePage> createState() => _BenchmarkHomePageState();
}

class _BenchmarkHomePageState extends State<BenchmarkHomePage> {
  final ImagePicker _picker = ImagePicker();

  String selectedModel = 'C0 Baseline FP32';
  String loadedModel = 'C0 Baseline FP32';
  String selectedProvider = 'CPU';
  String loadedProvider = 'CPU';
  File? selectedImage;

  bool isRunning = false;
  bool isOpenCvInitialized = false;
  bool isCheckingOpenCV = true;

  String openCvMessage = 'Memeriksa OpenCV...';
  String? errorMessage;

  Map<String, dynamic>? preprocessingResult;
  List<Detection> detections = [];
  double? inferenceTimeMs;
  double? inferenceFps;
  double? memoryUsageMb;
  double? benchmarkPreprocessingMs;
  double? benchmarkInferenceMs;
  double? benchmarkNmsMs;
  double? benchmarkTotalMs;
  double? benchmarkFps;
  double? benchmarkMemoryMb;
  int benchmarkRunsCompleted = 0;
  bool isBatchRunning = false;
  int batchCompleted = 0;
  int batchTotal = 0;
  String batchStatus = 'Belum ada evaluasi batch';
  double? _lastPreprocessingDurationMs;
  static const int warmupRuns = 5;
  static const int measuredRuns = 30;

  static const List<String> icdasClasses = [
    'D0',
    'D1',
    'D2',
    'D3',
    'D4',
    'D5',
    'D6',
  ];
  static const double confidenceThreshold = 0.25;
  static const double iouThreshold = 0.50;

  // ONNX Runtime: 12 model C0 dengan pilihan CPU atau NNAPI.
  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _onnxSession;
  bool isLoadingOnnx = false;
  bool isOnnxLoaded = false;
  String onnxMessage = 'Model ONNX belum dimuat';
  List<Map<String, dynamic>> onnxInputInfo = [];
  List<Map<String, dynamic>> onnxOutputInfo = [];

  final List<String> models = [
    'C0 Baseline FP32',
    'C0 Baseline FP16',
    'C0 Baseline INT8',
    'C0 Pruning 10% FP32',
    'C0 Pruning 10% FP16',
    'C0 Pruning 10% INT8',
    'C0 Pruning 20% FP32',
    'C0 Pruning 20% FP16',
    'C0 Pruning 20% INT8',
    'C0 Pruning 30% FP32',
    'C0 Pruning 30% FP16',
    'C0 Pruning 30% INT8',
  ];

  @override
  void initState() {
    super.initState();
    initializeOpenCV();
    initializeOnnx();
  }

  String modelAssetPath(String model) {
    const paths = {
      'C0 Baseline FP32': 'assets/models/c0_baseline_fp32.onnx',
      'C0 Baseline FP16': 'assets/models/c0_baseline_fp16.onnx',
      'C0 Baseline INT8': 'assets/models/c0_baseline_int8.onnx',
      'C0 Pruning 10% FP32': 'assets/models/c0_pruning10_fp32.onnx',
      'C0 Pruning 10% FP16': 'assets/models/c0_pruning10_fp16.onnx',
      'C0 Pruning 10% INT8': 'assets/models/c0_pruning10_int8.onnx',
      'C0 Pruning 20% FP32': 'assets/models/c0_pruning20_fp32.onnx',
      'C0 Pruning 20% FP16': 'assets/models/c0_pruning20_fp16.onnx',
      'C0 Pruning 20% INT8': 'assets/models/c0_pruning20_int8.onnx',
      'C0 Pruning 30% FP32': 'assets/models/c0_pruning30_fp32.onnx',
      'C0 Pruning 30% FP16': 'assets/models/c0_pruning30_fp16.onnx',
      'C0 Pruning 30% INT8': 'assets/models/c0_pruning30_int8.onnx',
    };
    final path = paths[model];
    if (path == null) {
      throw Exception('Model tidak dikenal: $model');
    }
    return path;
  }

  Future<void> initializeOnnx() => loadSelectedModel(selectedModel);

  // Memuat session sesuai model yang dipilih. Session lama dipertahankan
  // sampai session baru berhasil dibuat agar FP32 tidak ikut rusak saat gagal.
  Future<void> loadSelectedModel(String model) async {
    if (isLoadingOnnx || isRunning) return;

    setState(() {
      isLoadingOnnx = true;
      onnxMessage = 'Memuat $model...';
      errorMessage = null;
    });

    OrtSession? newSession;
    final providerToLoad = selectedProvider;
    try {
      newSession = await _ort.createSessionFromAsset(
        modelAssetPath(model),
        options: OrtSessionOptions(
          intraOpNumThreads: 2,
          interOpNumThreads: 1,
          providers: [
            providerToLoad == 'NNAPI' ? OrtProvider.NNAPI : OrtProvider.CPU,
          ],
        ),
      );

      final inputInfo = await newSession.getInputInfo();
      final outputInfo = await newSession.getOutputInfo();

      if (inputInfo.isEmpty || outputInfo.isEmpty) {
        throw Exception('Informasi input/output model tidak tersedia.');
      }

      if (!mounted) {
        await newSession.close();
        newSession = null;
        return;
      }

      final inputShape = inputInfo.first['shape'].toString();
      final outputShape = outputInfo.first['shape'].toString();
      if (inputShape != '[1, 3, 640, 640]' || outputShape != '[1, 11, 8400]') {
        throw Exception(
          'Shape model tidak kompatibel. Input=$inputShape, Output=$outputShape',
        );
      }

      final oldSession = _onnxSession;
      _onnxSession = newSession;
      newSession = null;

      onnxInputInfo = inputInfo;
      onnxOutputInfo = outputInfo;
      isOnnxLoaded = true;
      loadedModel = model;
      loadedProvider = providerToLoad;

      if (oldSession != null) {
        await oldSession.close();
      }

      if (!mounted) return;
      setState(() {
        isLoadingOnnx = false;
        onnxMessage = '$model berhasil dimuat ($loadedProvider)';
        preprocessingResult = null;
        detections = [];
        inferenceTimeMs = null;
        inferenceFps = null;
        memoryUsageMb = null;
      });

      debugPrint('MODEL LOADED: $model');
      debugPrint('MODEL INPUT: $inputInfo');
      debugPrint('MODEL OUTPUT: $outputInfo');
    } catch (e) {
      if (newSession != null) {
        await newSession.close();
      }
      if (!mounted) return;
      setState(() {
        isLoadingOnnx = false;
        isOnnxLoaded = _onnxSession != null;
        selectedModel = loadedModel;
        selectedProvider = loadedProvider;
        onnxMessage =
            'Gagal memuat $model pada $providerToLoad: $e. '
            'Tidak ada fallback provider otomatis.';
      });
    }
  }

  Future<void> initializeOpenCV() async {
    try {
      final bool? result = await openCvChannel.invokeMethod<bool>(
        'initializeOpenCV',
      );

      if (!mounted) return;

      setState(() {
        isOpenCvInitialized = result ?? false;
        isCheckingOpenCV = false;
        openCvMessage = isOpenCvInitialized
            ? 'OpenCV berhasil diinisialisasi'
            : 'OpenCV gagal diinisialisasi';
      });
    } on PlatformException catch (e) {
      if (!mounted) return;

      setState(() {
        isOpenCvInitialized = false;
        isCheckingOpenCV = false;
        openCvMessage = 'OpenCV error: ${e.message ?? "Unknown error"}';
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        isOpenCvInitialized = false;
        isCheckingOpenCV = false;
        openCvMessage = 'OpenCV error: $e';
      });
    }
  }

  Future<void> selectImage() async {
    final XFile? image = await _picker.pickImage(
      source: ImageSource.gallery,
      imageQuality: 100,
    );

    if (image == null || !mounted) return;

    setState(() {
      selectedImage = File(image.path);
      preprocessingResult = null;
      detections = [];
      inferenceTimeMs = null;
      inferenceFps = null;
      memoryUsageMb = null;
      errorMessage = null;
    });
  }

  double calculateIoU(Detection a, Detection b) {
    final left = a.x1 > b.x1 ? a.x1 : b.x1;
    final top = a.y1 > b.y1 ? a.y1 : b.y1;
    final right = a.x2 < b.x2 ? a.x2 : b.x2;
    final bottom = a.y2 < b.y2 ? a.y2 : b.y2;

    final intersectionWidth = (right - left).clamp(0.0, double.infinity);
    final intersectionHeight = (bottom - top).clamp(0.0, double.infinity);
    final intersection = intersectionWidth * intersectionHeight;

    final areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    final areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
    final union = areaA + areaB - intersection;

    if (union <= 0) return 0.0;
    return intersection / union;
  }

  List<Detection> applyClassAwareNms(List<Detection> candidates) {
    final results = <Detection>[];

    for (int classId = 0; classId < icdasClasses.length; classId++) {
      final remaining =
          candidates.where((detection) => detection.classId == classId).toList()
            ..sort((a, b) => b.confidence.compareTo(a.confidence));

      while (remaining.isNotEmpty) {
        final best = remaining.removeAt(0);
        results.add(best);
        remaining.removeWhere(
          (candidate) => calculateIoU(best, candidate) > iouThreshold,
        );
      }
    }

    results.sort((a, b) => b.confidence.compareTo(a.confidence));
    return results;
  }

  Future<void> _runSingleInference({
    bool benchmarkMode = false,
    String? imageUri,
  }) async {
    if (selectedImage == null && (imageUri == null || imageUri.isEmpty)) {
      showMessage('Pilih gambar intraoral terlebih dahulu.');
      return;
    }

    if (!isOpenCvInitialized) {
      showMessage('OpenCV belum berhasil diinisialisasi.');
      return;
    }

    if (!isOnnxLoaded || _onnxSession == null || isLoadingOnnx) {
      showMessage('Model ONNX belum siap atau masih dimuat.');
      return;
    }

    setState(() {
      isRunning = true;
      preprocessingResult = null;
      detections = [];
      inferenceTimeMs = null;
      errorMessage = null;
    });

    OrtValue? inputTensor;
    Map<String, OrtValue>? outputs;

    try {
      // Preprocessing mencakup OpenCV, transfer tensor, pembuatan OrtValue,
      // dan konversi input FP16 bila diperlukan.
      final preprocessingStopwatch = Stopwatch()..start();

      // 1. PREPROCESSING
      final result = await openCvChannel.invokeMapMethod<String, dynamic>(
        'preprocessImage',
        {
          if (imageUri != null) 'imageUri': imageUri,
          if (imageUri == null) 'imagePath': selectedImage!.path,
        },
      );

      if (result == null || result['success'] != true) {
        throw Exception('Preprocessing gagal.');
      }

      // 2. VALIDASI TENSOR
      final rawTensor = result['tensor'];
      if (rawTensor is! Float32List || rawTensor.length != 1228800) {
        throw Exception(
          'Tensor tidak valid: ${rawTensor.runtimeType}, '
          'length=${rawTensor is List ? rawTensor.length : 'unknown'}',
        );
      }

      // 3. BUAT INPUT ONNX
      if (onnxInputInfo.isEmpty) {
        throw Exception('Informasi input ONNX tidak tersedia.');
      }
      final inputName = onnxInputInfo.first['name'] as String;
      final float32Input = await OrtValue.fromList(rawTensor, [1, 3, 640, 640]);

      // FP16 ONNX memerlukan tensor Float16. Konversi dilakukan oleh
      // native plugin Android melalui OrtValue.to().
      if (loadedModel.endsWith('FP16')) {
        try {
          inputTensor = await float32Input.to(OrtDataType.float16);
        } finally {
          await float32Input.dispose();
        }
      } else {
        inputTensor = float32Input;
      }

      preprocessingStopwatch.stop();
      final measuredPreprocessingMs =
          preprocessingStopwatch.elapsedMicroseconds / 1000.0;
      _lastPreprocessingDurationMs = measuredPreprocessingMs;

      // 4. INFERENCE
      final stopwatch = Stopwatch()..start();
      outputs = await _onnxSession!.run({inputName: inputTensor});
      stopwatch.stop();
      final inferenceTime = stopwatch.elapsedMicroseconds / 1000.0;
      final measuredFps = inferenceTime > 0 ? 1000.0 / inferenceTime : 0.0;

      if (outputs.isEmpty) {
        throw Exception('Output ONNX kosong.');
      }

      final output = outputs.values.first;
      if (output.shape.toString() != '[1, 11, 8400]') {
        throw Exception('Shape output tidak sesuai: ${output.shape}');
      }

      // Post-processing mencakup pembacaan output, decoding box,
      // pemetaan koordinat ke gambar asli, dan class-aware NMS.
      final postprocessStopwatch = Stopwatch()..start();

      // 5. BACA OUTPUT [1, 11, 8400], CHANNEL-FIRST
      final rawOutput = await output.asFlattenedList();
      const candidateCount = 8400;
      if (rawOutput.length != 11 * candidateCount) {
        throw Exception('Jumlah output tidak sesuai: ${rawOutput.length}');
      }

      // 6. AMBIL DIMENSI GAMBAR DAN PARAMETER LETTERBOX
      final originalWidth = (result['width'] as num).toDouble();
      final originalHeight = (result['height'] as num).toDouble();
      final resizedWidth = (result['resizedWidth'] as num).toDouble();
      final resizedHeight = (result['resizedHeight'] as num).toDouble();

      if (originalWidth <= 0 ||
          originalHeight <= 0 ||
          resizedWidth <= 0 ||
          resizedHeight <= 0) {
        throw Exception('Dimensi gambar dari preprocessing tidak valid.');
      }

      const inputSize = 640.0;
      final gain = (inputSize / originalWidth) < (inputSize / originalHeight)
          ? inputSize / originalWidth
          : inputSize / originalHeight;

      // OpenCV letterbox memakai padding integer: sisi kiri/atas dibulatkan
      // ke bawah jika total padding ganjil (contoh 183 -> 91 dan 92).
      final padX = ((inputSize - resizedWidth) / 2).floorToDouble();
      final padY = ((inputSize - resizedHeight) / 2).floorToDouble();

      // 7. DECODE XYWH DAN CONFIDENCE KELAS
      final candidates = <Detection>[];
      double maxRawConfidence = double.negativeInfinity;
      int passConfidence = 0;
      int invalidBox = 0;
      int nonFinite = 0;

      for (int i = 0; i < candidateCount; i++) {
        for (int c = 4; c < 11; c++) {
          final value = (rawOutput[c * candidateCount + i] as num).toDouble();

          if (value.isFinite && value > maxRawConfidence) {
            maxRawConfidence = value;
          }
        }
      }
      debugPrint('MAX RAW CONFIDENCE: $maxRawConfidence');
      for (int i = 0; i < candidateCount; i++) {
        final x = (rawOutput[i] as num).toDouble();
        final y = (rawOutput[candidateCount + i] as num).toDouble();
        final w = (rawOutput[2 * candidateCount + i] as num).toDouble();
        final h = (rawOutput[3 * candidateCount + i] as num).toDouble();

        var bestClass = -1;
        var bestConfidence = 0.0;

        for (int classId = 0; classId < icdasClasses.length; classId++) {
          final score = (rawOutput[(4 + classId) * candidateCount + i] as num)
              .toDouble();
          if (score > bestConfidence) {
            bestConfidence = score;
            bestClass = classId;
          }
        }

        if (bestClass < 0 || bestConfidence < confidenceThreshold) {
          continue;
        }
        passConfidence++;

        if (![x, y, w, h, bestConfidence].every((v) => v.isFinite)) {
          nonFinite++;
          continue;
        }

        if (w <= 0 || h <= 0) {
          invalidBox++;
          continue;
        }

        // Output graph telah menghasilkan center-x, center-y, width, height
        // dalam satuan piksel input 640x640.
        final x1Input = x - w / 2;
        final y1Input = y - h / 2;
        final x2Input = x + w / 2;
        final y2Input = y + h / 2;

        // Hilangkan padding dan kembalikan koordinat ke gambar asli.
        final x1 = ((x1Input - padX) / gain)
            .clamp(0.0, originalWidth)
            .toDouble();
        final y1 = ((y1Input - padY) / gain)
            .clamp(0.0, originalHeight)
            .toDouble();
        final x2 = ((x2Input - padX) / gain)
            .clamp(0.0, originalWidth)
            .toDouble();
        final y2 = ((y2Input - padY) / gain)
            .clamp(0.0, originalHeight)
            .toDouble();

        if (x2 <= x1 || y2 <= y1) continue;

        candidates.add(
          Detection(
            classId: bestClass,
            label: icdasClasses[bestClass],
            confidence: bestConfidence,
            x1: x1,
            y1: y1,
            x2: x2,
            y2: y2,
          ),
        );
      }

      // 8. CLASS-AWARE NMS
      final finalDetections = applyClassAwareNms(candidates);
      postprocessStopwatch.stop();
      final measuredNmsMs = postprocessStopwatch.elapsedMicroseconds / 1000.0;

      // RSS proses aplikasi Android saat selesai inference dan post-processing.
      // Ini mencakup Flutter + native runtime + model yang termuat.
      final measuredMemoryMb = ProcessInfo.currentRss / (1024 * 1024);

      if (!benchmarkMode) {
        debugPrint('=== DETECTION RESULTS ===');
        debugPrint('Inference FPS: ${measuredFps.toStringAsFixed(3)}');
        debugPrint('Process RSS: ${measuredMemoryMb.toStringAsFixed(2)} MB');
        debugPrint('Inference time: $inferenceTime ms');
        debugPrint('Preprocessing time: $measuredPreprocessingMs ms');
        debugPrint('Post-processing time: $measuredNmsMs ms');
        debugPrint('Candidates after confidence filter: ${candidates.length}');
        debugPrint('PASS CONFIDENCE: $passConfidence');
        debugPrint('INVALID BOX: $invalidBox');
        debugPrint('NON FINITE: $nonFinite');
        debugPrint('Detections after NMS: ${finalDetections.length}');
        for (final detection in finalDetections) {
          debugPrint(
            'DETECTION: ${detection.label} '
            'confidence=${detection.confidence.toStringAsFixed(4)} '
            'box=[${detection.x1.toStringAsFixed(1)}, '
            '${detection.y1.toStringAsFixed(1)}, '
            '${detection.x2.toStringAsFixed(1)}, '
            '${detection.y2.toStringAsFixed(1)}]',
          );
        }
      }

      if (!mounted) return;
      setState(() {
        preprocessingResult = result;
        detections = finalDetections;
        inferenceTimeMs = inferenceTime;
        inferenceFps = measuredFps;
        memoryUsageMb = measuredMemoryMb;
        benchmarkNmsMs = measuredNmsMs;
      });
    } catch (e, stackTrace) {
      debugPrint('BENCHMARK ERROR: $e');
      debugPrint('$stackTrace');
      if (!mounted) return;
      setState(() {
        errorMessage = e.toString();
      });
      showMessage('Benchmark gagal.');
    } finally {
      if (inputTensor != null) await inputTensor.dispose();
      if (outputs != null) {
        for (final output in outputs.values) {
          await output.dispose();
        }
      }
    }
  }

  Future<void> runBenchmark() async {
    if (selectedImage == null) {
      showMessage('Pilih gambar intraoral terlebih dahulu.');
      return;
    }
    if (!isOpenCvInitialized ||
        !isOnnxLoaded ||
        _onnxSession == null ||
        isLoadingOnnx) {
      showMessage('OpenCV dan model ONNX harus siap sebelum benchmark.');
      return;
    }

    setState(() {
      isRunning = true;
      errorMessage = null;
      benchmarkPreprocessingMs = null;
      benchmarkInferenceMs = null;
      benchmarkNmsMs = null;
      benchmarkTotalMs = null;
      benchmarkFps = null;
      benchmarkMemoryMb = null;
      benchmarkRunsCompleted = 0;
    });

    final preprocessingSamples = <double>[];
    final inferenceSamples = <double>[];
    final nmsSamples = <double>[];
    final totalSamples = <double>[];
    final memorySamples = <double>[];

    try {
      for (int i = 0; i < warmupRuns + measuredRuns; i++) {
        await _runSingleInference(benchmarkMode: true);

        if (errorMessage != null ||
            preprocessingResult == null ||
            inferenceTimeMs == null ||
            benchmarkNmsMs == null ||
            memoryUsageMb == null) {
          throw Exception(
            errorMessage ?? 'Pengukuran ke-${i + 1} tidak lengkap.',
          );
        }

        // Lima iterasi pertama hanya warm-up dan tidak masuk statistik.
        if (i >= warmupRuns) {
          final preprocessingMs = _lastPreprocessingDurationMs;
          if (preprocessingMs == null) {
            throw Exception('Waktu preprocessing tidak tersedia.');
          }
          preprocessingSamples.add(preprocessingMs);
          inferenceSamples.add(inferenceTimeMs!);
          nmsSamples.add(benchmarkNmsMs!);

          // Total pipeline latency adalah jumlah tiga tahap yang dilaporkan.
          // Tidak memasukkan overhead UI, logging, dan disposal tensor.
          totalSamples.add(
            preprocessingMs + inferenceTimeMs! + benchmarkNmsMs!,
          );
          memorySamples.add(memoryUsageMb!);
          if (mounted)
            setState(() => benchmarkRunsCompleted = totalSamples.length);
        }
      }

      double mean(List<double> values) =>
          values.reduce((a, b) => a + b) / values.length;
      final avgPre = mean(preprocessingSamples);
      final avgInf = mean(inferenceSamples);
      final avgNms = mean(nmsSamples);
      final avgTotal = mean(totalSamples);
      final avgMemory = mean(memorySamples);
      debugPrint(
        'BENCHMARK_RESULT|model=$loadedModel|provider=$loadedProvider|'
        'warmup=$warmupRuns|runs=${totalSamples.length}|'
        'preprocessing_ms=${avgPre.toStringAsFixed(3)}|'
        'inference_ms=${avgInf.toStringAsFixed(3)}|'
        'postprocessing_ms=${avgNms.toStringAsFixed(3)}|'
        'total_ms=${avgTotal.toStringAsFixed(3)}|'
        'fps=${(avgTotal > 0 ? 1000.0 / avgTotal : 0.0).toStringAsFixed(4)}|'
        'rss_mean_mb=${avgMemory.toStringAsFixed(2)}|'
        'rss_max_mb=${memorySamples.reduce((a, b) => a > b ? a : b).toStringAsFixed(2)}',
      );
      if (!mounted) return;
      setState(() {
        benchmarkPreprocessingMs = avgPre;
        benchmarkInferenceMs = avgInf;
        benchmarkNmsMs = avgNms;
        benchmarkTotalMs = avgTotal;
        benchmarkFps = avgTotal > 0 ? 1000.0 / avgTotal : 0.0;
        benchmarkMemoryMb = avgMemory;
      });
      showMessage('Benchmark selesai: 5 warm-up + 30 pengukuran.');
    } catch (e, st) {
      debugPrint('REPEATED BENCHMARK ERROR: $e\n$st');
      if (mounted) {
        setState(() => errorMessage = e.toString());
        showMessage('Benchmark gagal. Periksa pesan error.');
      }
    } finally {
      if (mounted) setState(() => isRunning = false);
    }
  }

  Future<void> runBatchEvaluation() async {
    if (isRunning || isBatchRunning || isLoadingOnnx) return;
    if (!isOpenCvInitialized) {
      showMessage('OpenCV belum siap.');
      return;
    }

    // Evaluasi menggunakan model dan provider yang benar-benar dipilih.
    final evaluationModel = selectedModel;
    final evaluationProvider = selectedProvider;

    if (!isOnnxLoaded ||
        _onnxSession == null ||
        loadedModel != evaluationModel ||
        loadedProvider != evaluationProvider) {
      await loadSelectedModel(evaluationModel);
    }

    // Jangan lanjut jika model/provider aktual tidak sama dengan pilihan.
    if (!isOnnxLoaded ||
        _onnxSession == null ||
        loadedModel != evaluationModel ||
        loadedProvider != evaluationProvider) {
      showMessage(
        '$evaluationModel ($evaluationProvider) gagal dimuat. Evaluasi dibatalkan.',
      );
      return;
    }

    final modelFileName = modelAssetPath(evaluationModel).split('/').last;
    final modelSlug = evaluationModel
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9]+'), '_')
        .replaceAll(RegExp(r'^_|_$'), '');

    List<dynamic> files;
    try {
      files =
          await openCvChannel.invokeListMethod<dynamic>('pickDatasetFolder') ??
          [];
    } on PlatformException catch (e) {
      showMessage('Gagal memilih folder: ${e.message ?? e.code}');
      return;
    }
    if (files.isEmpty) {
      showMessage('Folder tidak berisi gambar yang didukung.');
      return;
    }

    final imageFiles = files
        .whereType<Map>()
        .map(
          (item) => {
            'name': item['name']?.toString() ?? 'unknown',
            'uri': item['uri']?.toString() ?? '',
          },
        )
        .where((item) => item['uri']!.isNotEmpty)
        .toList();
    if (imageFiles.isEmpty) {
      showMessage('Tidak ditemukan file gambar yang valid.');
      return;
    }

    final records = <Map<String, dynamic>>[];
    setState(() {
      isRunning = true;
      isBatchRunning = true;
      batchCompleted = 0;
      batchTotal = imageFiles.length;
      batchStatus = 'Memulai evaluasi ${imageFiles.length} gambar...';
      errorMessage = null;
    });

    try {
      for (var index = 0; index < imageFiles.length; index++) {
        final item = imageFiles[index];
        final fileName = item['name']!;
        final uri = item['uri']!;
        if (mounted) {
          setState(() {
            batchStatus =
                'Memproses ${index + 1}/${imageFiles.length}: $fileName';
            errorMessage = null;
          });
        }

        await _runSingleInference(benchmarkMode: true, imageUri: uri);
        if (errorMessage != null || preprocessingResult == null) {
          records.add({
            'image': fileName,
            'status': 'failed',
            'error':
                errorMessage ??
                'Preprocessing/inference tidak menghasilkan output',
            'detections': <dynamic>[],
          });
        } else {
          final result = preprocessingResult!;
          records.add({
            'image': fileName,
            'status': 'success',
            'image_width': result['width'],
            'image_height': result['height'],
            'confidence_threshold': confidenceThreshold,
            'nms_iou_threshold': iouThreshold,
            'detections': detections
                .map(
                  (d) => {
                    'class_id': d.classId,
                    'class': d.label,
                    'confidence': d.confidence,
                    'bbox_xyxy': {
                      'x1': d.x1,
                      'y1': d.y1,
                      'x2': d.x2,
                      'y2': d.y2,
                    },
                  },
                )
                .toList(),
          });
        }
        if (mounted) setState(() => batchCompleted = index + 1);
      }

      final successful = records.where((r) => r['status'] == 'success').length;
      final failed = records.length - successful;
      final exportData = <String, dynamic>{
        'metadata': {
          'experiment': 'Mobile test-set inference',
          'model': evaluationModel,
          'model_file': modelFileName,
          'provider': evaluationProvider,
          'device': 'OPPO A92',
          'input_size': 640,
          'confidence_threshold': confidenceThreshold,
          'nms_iou_threshold': iouThreshold,
          'class_names': icdasClasses,
          'coordinate_format': 'xyxy in original image pixels',
          'total_images': records.length,
          'successful_images': successful,
          'failed_images': failed,
          'completed_at': DateTime.now().toIso8601String(),
        },
        'images': records,
      };

      final jsonText = const JsonEncoder.withIndent('  ').convert(exportData);
      final savedUri = await openCvChannel.invokeMethod<String>(
        'saveJsonDocument',
        {
          'fileName': '${modelSlug}_phone_predictions.json',
          'content': jsonText,
        },
      );
      if (mounted) {
        setState(() {
          batchStatus =
              'Selesai: $successful berhasil, $failed gagal. JSON tersimpan.';
        });
      }
      showMessage('Evaluasi selesai. $successful berhasil, $failed gagal.');
      debugPrint(
        'BATCH_EVALUATION_RESULT|total=${records.length}|success=$successful|failed=$failed|uri=$savedUri',
      );
    } catch (e, st) {
      debugPrint('BATCH EVALUATION ERROR: $e\n$st');
      if (mounted) setState(() => batchStatus = 'Evaluasi terhenti: $e');
      showMessage('Evaluasi batch terhenti: $e');
    } finally {
      if (mounted) {
        setState(() {
          isRunning = false;
          isBatchRunning = false;
        });
      }
    }
  }

  Widget _buildBatchEvaluation() {
    final progress = batchTotal == 0 ? 0.0 : batchCompleted / batchTotal;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Evaluasi 450 Gambar',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
          ),
          const SizedBox(height: 6),
          Text(
            '$selectedModel • $selectedProvider • Confidence 0.25 • NMS IoU 0.50',
            style: const TextStyle(fontSize: 12, color: Colors.grey),
          ),
          const SizedBox(height: 12),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed: isRunning || isLoadingOnnx ? null : runBatchEvaluation,
              icon: const Icon(Icons.folder_open),
              label: Text(
                isBatchRunning
                    ? 'Evaluasi Berjalan...'
                    : 'Pilih Folder & Evaluasi Dataset',
              ),
            ),
          ),
          if (batchTotal > 0) ...[
            const SizedBox(height: 12),
            LinearProgressIndicator(value: progress),
            const SizedBox(height: 6),
            Text(
              '$batchCompleted / $batchTotal gambar',
              style: const TextStyle(fontSize: 12),
            ),
          ],
          const SizedBox(height: 8),
          Text(batchStatus, style: const TextStyle(fontSize: 12)),
        ],
      ),
    );
  }

  void showMessage(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
        .showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              _buildHeader(),
              const SizedBox(height: 24),
              _buildDeviceCard(),
              const SizedBox(height: 10),
              _buildOpenCvStatus(),
              const SizedBox(height: 10),
              _buildOnnxStatus(),
              const SizedBox(height: 24),
              _buildSectionTitle('Model Configuration'),
              const SizedBox(height: 12),
              _buildModelSelector(),
              const SizedBox(height: 24),
              _buildSectionTitle('Input Image'),
              const SizedBox(height: 12),
              _buildImagePicker(),
              const SizedBox(height: 16),
              _buildBatchEvaluation(),
              const SizedBox(height: 24),
              _buildSectionTitle('Preprocessing & Inference'),
              const SizedBox(height: 12),
              _buildRunButton(),
              const SizedBox(height: 16),
              _buildPreprocessingResults(),
              if (isOnnxLoaded) ...[
                const SizedBox(height: 12),
                _buildOnnxModelInfo(),
              ],
              const SizedBox(height: 24),
              _buildSectionTitle('Benchmark Performance'),
              const SizedBox(height: 12),
              _buildMetrics(),
              const SizedBox(height: 12),
              _buildBenchmarkSummary(),
              const SizedBox(height: 24),
              _buildDetectionResults(),
              const SizedBox(height: 24),
              _buildFooter(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHeader() {
    return Row(
      children: [
        Container(
          width: 48,
          height: 48,
          decoration: BoxDecoration(
            color: const Color(0xFF2563EB),
            borderRadius: BorderRadius.circular(14),
          ),
          child: const Icon(
            Icons.health_and_safety,
            color: Colors.white,
            size: 27,
          ),
        ),
        const SizedBox(width: 12),
        const Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Dental Caries',
                style: TextStyle(fontSize: 21, fontWeight: FontWeight.bold),
              ),
              Text(
                'Mobile Model Benchmark',
                style: TextStyle(fontSize: 12, color: Colors.grey),
              ),
            ],
          ),
        ),
        const Icon(Icons.more_vert),
      ],
    );
  }

  Widget _buildDeviceCard() {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF172554),
        borderRadius: BorderRadius.circular(18),
      ),
      child: const Row(
        children: [
          Icon(Icons.smartphone, color: Colors.white, size: 35),
          SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'OPPO A92',
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 16,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                SizedBox(height: 4),
                Text(
                  'Android 11 • Benchmark Device',
                  style: TextStyle(color: Colors.white70, fontSize: 12),
                ),
              ],
            ),
          ),
          Icon(Icons.check_circle, color: Color(0xFF4ADE80)),
        ],
      ),
    );
  }

  Widget _buildOpenCvStatus() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0xFFE5E7EB)),
      ),
      child: Row(
        children: [
          if (isCheckingOpenCV)
            const SizedBox(
              width: 17,
              height: 17,
              child: CircularProgressIndicator(strokeWidth: 2),
            )
          else
            Icon(
              isOpenCvInitialized ? Icons.check_circle : Icons.error,
              color: isOpenCvInitialized ? Colors.green : Colors.red,
              size: 19,
            ),
          const SizedBox(width: 9),
          Expanded(
            child: Text(openCvMessage, style: const TextStyle(fontSize: 12)),
          ),
          if (!isCheckingOpenCV && !isOpenCvInitialized)
            TextButton(onPressed: initializeOpenCV, child: const Text('Retry')),
        ],
      ),
    );
  }

  Widget _buildOnnxStatus() {
    final Color statusColor = isLoadingOnnx
        ? Colors.orange
        : isOnnxLoaded
        ? Colors.green
        : Colors.red;

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0xFFE5E7EB)),
      ),
      child: Row(
        children: [
          if (isLoadingOnnx)
            const SizedBox(
              width: 17,
              height: 17,
              child: CircularProgressIndicator(strokeWidth: 2),
            )
          else
            Icon(
              isOnnxLoaded ? Icons.check_circle : Icons.error,
              color: statusColor,
              size: 19,
            ),
          const SizedBox(width: 9),
          Expanded(
            child: Text(onnxMessage, style: const TextStyle(fontSize: 12)),
          ),
          if (!isLoadingOnnx && !isOnnxLoaded)
            TextButton(onPressed: initializeOnnx, child: const Text('Retry')),
        ],
      ),
    );
  }

  Widget _buildSectionTitle(String title) {
    return Text(
      title,
      style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
    );
  }

  Widget _buildModelSelector() {
    return Container(
      padding: const EdgeInsets.all(15),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Select ONNX Model',
            style: TextStyle(fontSize: 13, color: Colors.grey),
          ),
          const SizedBox(height: 10),
          DropdownButtonFormField<String>(
            initialValue: selectedModel,
            isExpanded: true,
            decoration: const InputDecoration(
              border: OutlineInputBorder(),
              contentPadding: EdgeInsets.symmetric(
                horizontal: 12,
                vertical: 12,
              ),
            ),
            items: models.map((model) {
              return DropdownMenuItem(
                value: model,
                child: Text(model, style: const TextStyle(fontSize: 13)),
              );
            }).toList(),
            onChanged: (value) {
              if (value != null &&
                  value != selectedModel &&
                  !isLoadingOnnx &&
                  !isRunning) {
                setState(() {
                  selectedModel = value;
                });
                loadSelectedModel(value);
              }
            },
          ),
          const SizedBox(height: 12),
          const Text(
            'Execution Provider',
            style: TextStyle(fontSize: 13, color: Colors.grey),
          ),
          const SizedBox(height: 8),
          DropdownButtonFormField<String>(
            initialValue: selectedProvider,
            isExpanded: true,
            decoration: const InputDecoration(
              border: OutlineInputBorder(),
              contentPadding: EdgeInsets.symmetric(
                horizontal: 12,
                vertical: 12,
              ),
            ),
            items: const [
              DropdownMenuItem(value: 'CPU', child: Text('CPU')),
              DropdownMenuItem(value: 'NNAPI', child: Text('NNAPI')),
            ],
            onChanged: (value) {
              if (value != null &&
                  value != selectedProvider &&
                  !isLoadingOnnx &&
                  !isRunning) {
                setState(() {
                  selectedProvider = value;
                });
                loadSelectedModel(selectedModel);
              }
            },
          ),
          const SizedBox(height: 12),
          Text(
            onnxMessage,
            style: TextStyle(
              fontSize: 11,
              color: isOnnxLoaded && !isLoadingOnnx
                  ? Colors.green
                  : isLoadingOnnx
                  ? Colors.orange
                  : Colors.red,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildImagePicker() {
    return InkWell(
      onTap: selectImage,
      borderRadius: BorderRadius.circular(16),
      child: Container(
        width: double.infinity,
        height: 220,
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: const Color(0xFFD1D5DB)),
        ),
        child: selectedImage == null
            ? const Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(
                    Icons.add_photo_alternate_outlined,
                    size: 48,
                    color: Color(0xFF2563EB),
                  ),
                  SizedBox(height: 12),
                  Text(
                    'Select Intraoral Image',
                    style: TextStyle(fontWeight: FontWeight.bold),
                  ),
                  SizedBox(height: 5),
                  Text(
                    'Tap to browse gallery',
                    style: TextStyle(color: Colors.grey, fontSize: 12),
                  ),
                ],
              )
            : ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    Image.file(selectedImage!, fit: BoxFit.contain),
                    if (detections.isNotEmpty && preprocessingResult != null)
                      CustomPaint(
                        painter: DetectionOverlayPainter(
                          detections: detections,
                          imageWidth: (preprocessingResult!['width'] as num)
                              .toDouble(),
                          imageHeight: (preprocessingResult!['height'] as num)
                              .toDouble(),
                        ),
                      ),
                  ],
                ),
              ),
      ),
    );
  }

  Widget _buildRunButton() {
    return SizedBox(
      width: double.infinity,
      height: 52,
      child: FilledButton.icon(
        onPressed: isRunning ? null : runBenchmark,
        icon: isRunning
            ? const SizedBox(
                width: 19,
                height: 19,
                child: CircularProgressIndicator(
                  color: Colors.white,
                  strokeWidth: 2,
                ),
              )
            : const Icon(Icons.play_arrow),
        label: Text(
          isRunning ? 'Benchmarking...' : 'Run Benchmark (5 + 30)',
          style: const TextStyle(fontWeight: FontWeight.bold),
        ),
      ),
    );
  }

  Widget _buildPreprocessingResults() {
    final result = preprocessingResult;

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Preprocessing Results',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
          ),
          const SizedBox(height: 14),
          if (isRunning)
            const Center(
              child: Padding(
                padding: EdgeInsets.all(16),
                child: CircularProgressIndicator(),
              ),
            )
          else if (errorMessage != null)
            Text(
              errorMessage!,
              style: const TextStyle(color: Colors.red, fontSize: 12),
            )
          else if (result == null)
            const Text(
              'No preprocessing results yet.',
              style: TextStyle(color: Colors.grey, fontSize: 12),
            )
          else ...[
            _resultRow(
              'Original image',
              '${result['width']} × ${result['height']} px',
            ),
            _resultRow(
              'Resized image',
              '${result['resizedWidth']} × ${result['resizedHeight']} px',
            ),
            _resultRow(
              'Model input',
              '${result['inputSize']} × ${result['inputSize']}',
            ),
            _resultRow('Tensor shape', '${result['shape']}'),
            _resultRow('Data type', '${result['dataType']}'),
            _resultRow('Layout', '${result['layout']}'),
            _resultRow('Tensor elements', '${result['tensorElements']}'),
            _resultRow(
              'Minimum value',
              (result['minValue'] as num).toStringAsFixed(6),
            ),
            _resultRow(
              'Maximum value',
              (result['maxValue'] as num).toStringAsFixed(6),
            ),
            const Divider(height: 20),
            _resultRow(
              'Preprocessing time',
              '${(result['preprocessingTimeMs'] as num).toStringAsFixed(2)} ms',
              highlight: true,
            ),
            const SizedBox(height: 8),
            const Row(
              children: [
                Icon(Icons.check_circle, color: Colors.green, size: 17),
                SizedBox(width: 6),
                Text(
                  'Preprocessing completed',
                  style: TextStyle(
                    color: Colors.green,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  Widget _resultRow(String label, String value, {bool highlight = false}) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Expanded(
            child: Text(
              label,
              style: const TextStyle(color: Colors.grey, fontSize: 12),
            ),
          ),
          const SizedBox(width: 8),
          Flexible(
            child: Text(
              value,
              textAlign: TextAlign.end,
              style: TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.bold,
                color: highlight ? const Color(0xFF2563EB) : Colors.black87,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildOnnxModelInfo() {
    String formatInfo(List<Map<String, dynamic>> info) {
      if (info.isEmpty) return 'Tidak tersedia';

      return info
          .map((item) {
            final name = item['name'] ?? '-';
            final shape = item['shape'] ?? '-';
            final type = item['type'] ?? '-';
            return '$name • shape: $shape • type: $type';
          })
          .join('\\n');
    }

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'ONNX Model Information',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
          ),
          const SizedBox(height: 12),
          const Text(
            'Input',
            style: TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
          ),
          const SizedBox(height: 4),
          SelectableText(
            formatInfo(onnxInputInfo),
            style: const TextStyle(fontSize: 11, color: Colors.black87),
          ),
          const SizedBox(height: 10),
          const Text(
            'Output',
            style: TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
          ),
          const SizedBox(height: 4),
          SelectableText(
            formatInfo(onnxOutputInfo),
            style: const TextStyle(fontSize: 11, color: Colors.black87),
          ),
        ],
      ),
    );
  }

  Widget _buildMetrics() {
    return GridView.count(
      crossAxisCount: 2,
      shrinkWrap: true,
      physics: const NeverScrollableScrollPhysics(),
      crossAxisSpacing: 12,
      mainAxisSpacing: 12,
      childAspectRatio: 1.45,
      children: [
        _metricCard(
          'Preprocessing',
          benchmarkPreprocessingMs == null
              ? '-- ms'
              : '${benchmarkPreprocessingMs!.toStringAsFixed(2)} ms',
          Icons.timer_outlined,
        ),
        _metricCard(
          'Inference Speed',
          benchmarkFps == null
              ? '-- FPS'
              : '${benchmarkFps!.toStringAsFixed(2)} FPS',
          Icons.speed,
        ),
        _metricCard(
          'Memory Usage',
          benchmarkMemoryMb == null
              ? '-- MB'
              : '${benchmarkMemoryMb!.toStringAsFixed(1)} MB',
          Icons.memory,
        ),
        _metricCard(
          'Detections',
          inferenceTimeMs == null ? '--' : '${detections.length}',
          Icons.center_focus_strong,
        ),
      ],
    );
  }

  Widget _buildBenchmarkSummary() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Repeated Benchmark Results',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
          ),
          const SizedBox(height: 8),
          Text(
            'Progress: $benchmarkRunsCompleted / $measuredRuns measured runs (after $warmupRuns warm-up)',
            style: const TextStyle(fontSize: 12, color: Colors.grey),
          ),
          const Divider(height: 20),
          _resultRow(
            'Average preprocessing',
            benchmarkPreprocessingMs == null
                ? '--'
                : '${benchmarkPreprocessingMs!.toStringAsFixed(2)} ms',
          ),
          _resultRow(
            'Average inference',
            benchmarkInferenceMs == null
                ? '--'
                : '${benchmarkInferenceMs!.toStringAsFixed(2)} ms',
          ),
          _resultRow(
            'Average NMS',
            benchmarkNmsMs == null
                ? '--'
                : '${benchmarkNmsMs!.toStringAsFixed(2)} ms',
          ),
          _resultRow(
            'Average total latency',
            benchmarkTotalMs == null
                ? '--'
                : '${benchmarkTotalMs!.toStringAsFixed(2)} ms',
          ),
          _resultRow(
            'Average FPS (total)',
            benchmarkFps == null ? '--' : benchmarkFps!.toStringAsFixed(3),
          ),
          _resultRow(
            'Average process RSS',
            benchmarkMemoryMb == null
                ? '--'
                : '${benchmarkMemoryMb!.toStringAsFixed(1)} MB',
          ),
          if (errorMessage != null) ...[
            const Divider(height: 20),
            Text(
              errorMessage!,
              style: const TextStyle(color: Colors.red, fontSize: 12),
            ),
          ],
        ],
      ),
    );
  }

  Widget _metricCard(String title, String value, IconData icon) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Icon(icon, color: const Color(0xFF2563EB), size: 21),
          const SizedBox(height: 7),
          Text(
            value,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(fontSize: 17, fontWeight: FontWeight.bold),
          ),
          Text(title, style: const TextStyle(color: Colors.grey, fontSize: 11)),
        ],
      ),
    );
  }

  Widget _buildDetectionResults() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: _cardDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Detection Results',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
          ),
          const SizedBox(height: 14),
          if (isRunning)
            const Center(child: CircularProgressIndicator())
          else if (preprocessingResult == null)
            const Text(
              'Belum ada hasil deteksi.',
              style: TextStyle(color: Colors.grey, fontSize: 12),
            )
          else if (detections.isEmpty)
            const Text(
              'Tidak ada deteksi yang melewati confidence threshold.',
              style: TextStyle(color: Colors.grey, fontSize: 12),
            )
          else ...[
            Text(
              'Total deteksi setelah NMS: ${detections.length}',
              style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
            ),
            if (inferenceTimeMs != null) ...[
              const SizedBox(height: 4),
              Text(
                'Inference: ${inferenceTimeMs!.toStringAsFixed(2)} ms',
                style: const TextStyle(color: Colors.grey, fontSize: 11),
              ),
            ],
            const SizedBox(height: 12),
            ...detections.asMap().entries.map((entry) {
              final detection = entry.value;
              return Padding(
                padding: const EdgeInsets.only(bottom: 9),
                child: Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: const Color(0xFFF8FAFC),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Text(
                            '#${entry.key + 1} ${detection.label}',
                            style: const TextStyle(fontWeight: FontWeight.bold),
                          ),
                          const Spacer(),
                          Text(
                            '${(detection.confidence * 100).toStringAsFixed(2)}%',
                            style: const TextStyle(
                              color: Color(0xFF2563EB),
                              fontWeight: FontWeight.bold,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 5),
                      Text(
                        'Box: ${detection.x1.toStringAsFixed(1)}, '
                        '${detection.y1.toStringAsFixed(1)}, '
                        '${detection.x2.toStringAsFixed(1)}, '
                        '${detection.y2.toStringAsFixed(1)}',
                        style: const TextStyle(
                          color: Colors.grey,
                          fontSize: 11,
                        ),
                      ),
                    ],
                  ),
                ),
              );
            }),
          ],
        ],
      ),
    );
  }

  Widget _buildFooter() {
    return const Center(
      child: Text(
        'Dental Caries Benchmark • Research Prototype',
        style: TextStyle(color: Colors.grey, fontSize: 10),
      ),
    );
  }

  BoxDecoration _cardDecoration() {
    return BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(16),
      boxShadow: [
        BoxShadow(
          color: Colors.black.withValues(alpha: 0.035),
          blurRadius: 12,
          offset: const Offset(0, 3),
        ),
      ],
    );
  }
}
