<div align="center">

# Dental Caries Mobile Benchmark

### On-Device Evaluation of ICDAS Dental Caries Detection Models

A Flutter-based Android application for evaluating optimized dental caries detection models using ONNX Runtime, Kotlin, and OpenCV.

![Flutter](https://img.shields.io/badge/Flutter-3.50.1-02569B?logo=flutter&logoColor=white)
![Dart](https://img.shields.io/badge/Dart-3.14.0-0175C2?logo=dart&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Android-7F52FF?logo=kotlin&logoColor=white)
![ONNX](https://img.shields.io/badge/Model-ONNX-005CED)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)

**Research Project | Mobile Model Benchmarking | Android**

</div>

---

## Overview

Dental Caries Mobile Benchmark is an Android application developed to evaluate dental caries detection models directly on mobile devices.

The application integrates Flutter, native Android functionality, OpenCV image preprocessing, and ONNX Runtime for single-image inference and batch evaluation.

This application is part of a research project on YOLOv12-based dental caries detection according to ICDAS severity categories.

## Key Features

- ONNX model selection and inference.
- FP32, FP16, and INT8 model evaluation.
- Native OpenCV image preprocessing using Kotlin.
- Single-image detection.
- Batch evaluation using test images.
- Benchmark performance measurements.
- JSON prediction export.

## Model Configurations

The application includes 12 ONNX model variants.

| Model Configuration | FP32 | FP16 | INT8 |
|:---|:---:|:---:|:---:|
| C0 Baseline | ✓ | ✓ | ✓ |
| C0 Structured Pruning 10% | ✓ | ✓ | ✓ |
| C0 Structured Pruning 20% | ✓ | ✓ | ✓ |
| C0 Structured Pruning 30% | ✓ | ✓ | ✓ |

All models are stored in `assets/models/` and registered in `pubspec.yaml`.

**Total model storage:** approximately 131 MB.

## Technology Stack

| Technology | Purpose |
|:---|:---|
| Flutter | Mobile application framework |
| Dart | Application development |
| Kotlin | Native Android integration |
| ONNX Runtime | Model inference |
| OpenCV | Image preprocessing |
| Android | Mobile execution platform |

## Application Architecture

The application uses Flutter for its interface and application logic. Kotlin and OpenCV handle native image preprocessing, while ONNX Runtime executes the selected model.

```mermaid
flowchart TD
    A["Input Image / Batch Dataset"] --> B["Flutter Application"]
    B --> C["Kotlin MethodChannel"]
    C --> D["OpenCV Preprocessing"]
    D --> E["Preprocessed Image"]
    E --> F["ONNX Runtime"]
    F --> G["Detection Results"]
    G --> H["Benchmark Metrics"]
    G --> I["JSON Prediction Output"]
```

### Native Android Integration

Native image processing is implemented in:

`android/app/src/main/kotlin/com/gabeakasia/dental_caries_benchmark/MainActivity.kt`

Communication between Flutter and Kotlin uses:

`com.gabeakasia.dental_caries_benchmark/opencv`

OpenCV is initialized locally by the Android application.

## Tested Device

| Component | Specification |
|:---|:---|
| Device | OPPO A92 |
| Operating System | Android 11 |
| Model Format | ONNX |
| Numeric Formats | FP32, FP16, INT8 |

Performance measurements may vary depending on hardware and execution provider.

## Project Structure

```text
dental-caries-mobile-benchmark/
├── android/
│   └── app/src/main/kotlin/
│       └── com/gabeakasia/dental_caries_benchmark/
│           └── MainActivity.kt
├── assets/
│   └── models/
│       └── 12 ONNX model files
├── lib/
│   └── main.dart
├── test/
├── pubspec.yaml
├── pubspec.lock
└── README.md
```

## Getting Started

### Requirements

- Flutter SDK compatible with Dart SDK `^3.14.0`.
- Android SDK and build tools.
- Android device or emulator.
- USB debugging enabled for physical-device testing.

### Installation

Clone the repository:

```bash
git clone https://github.com/GabeSimanjuntak/dental-caries-mobile-benchmark.git
cd dental-caries-mobile-benchmark
```

Install dependencies:

```bash
flutter pub get
```

Run the application:

```bash
flutter run
```

Build a release APK:

```bash
flutter build apk --release
```

## Benchmark Workflow

1. Launch the application on an Android device.
2. Select an ONNX model.
3. Select an image or prepare a batch dataset.
4. Execute inference.
5. Review detection results and performance measurements.
6. Export predictions as JSON.

## Related Research

The model development and optimization pipeline is maintained separately:

**[Dental Caries ICDAS YOLOv12 Research](https://github.com/GabeSimanjuntak/dental-caries-icdas-yolov12)**

This repository contains dataset preparation, model training, evaluation, structured pruning, fine-tuning, and ONNX quantization.

## Disclaimer

This project is intended for academic research and mobile model performance benchmarking. It is not a clinically validated dental diagnostic application.

---

<div align="center">

**Dental Caries Detection | ICDAS | Mobile Deep Learning**

</div>
