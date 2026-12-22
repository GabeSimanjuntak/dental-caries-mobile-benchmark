<div align="center">

# Dental Caries Mobile Benchmark

### On-Device Evaluation of ICDAS Dental Caries Detection Models

A Flutter-based Android application for evaluating optimized dental caries detection models using ONNX Runtime, Kotlin, and OpenCV.

<br>

![Flutter](https://img.shields.io/badge/Flutter-3.50.1-02569B?logo=flutter&logoColor=white)
![Dart](https://img.shields.io/badge/Dart-3.14.0-0175C2?logo=dart&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Android-7F52FF?logo=kotlin&logoColor=white)
![ONNX](https://img.shields.io/badge/Model-ONNX-005CED)
![OpenCV](https://img.shields.io/badge/Computer_Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)

<br>

**Research Project | Mobile Model Benchmarking | Android**

</div>

---

## Overview

Dental Caries Mobile Benchmark is an Android application developed to evaluate the inference performance of dental caries detection models on mobile devices.

The application integrates Flutter, native Android functionality, OpenCV preprocessing, and ONNX Runtime to support model inference and batch evaluation.

It is part of a research project on optimizing YOLOv12-based dental caries detection according to the International Caries Detection and Assessment System (ICDAS).

## Key Features

- **ONNX Model Selection** — Select between baseline and structured-pruned models.
- **Multiple Model Formats** — Evaluate FP32, FP16, and INT8 models.
- **Image Preprocessing** — Native OpenCV integration through Kotlin.
- **Single Image Inference** — Run detection on an individual image.
- **Batch Evaluation** — Evaluate models using a collection of test images.
- **Benchmark Results** — Review inference and performance measurements.
- **JSON Export** — Save batch prediction results for further analysis.

## Model Configurations

The application includes 12 ONNX model variants.

| Model Configuration | FP32 | FP16 | INT8 |
|:---|:---:|:---:|:---:|
| C0 Baseline | ✓ | ✓ | ✓ |
| C0 Structured Pruning 10% | ✓ | ✓ | ✓ |
| C0 Structured Pruning 20% | ✓ | ✓ | ✓ |
| C0 Structured Pruning 30% | ✓ | ✓ | ✓ |

All model files are available in `assets/models/` and registered in `pubspec.yaml`.

**Model assets size:** approximately 131 MB.

## Technology Stack

| Technology | Purpose |
|:---|:---|
| Flutter | Mobile application framework |
| Dart | Application development |
| Kotlin | Native Android integration |
| ONNX Runtime | Deep learning model inference |
| OpenCV | Image preprocessing |
| Android | Mobile execution platform |

## Application Architecture

```mermaid
flowchart TD
    A["Input Image / Batch Dataset"] --> B["Flutter Application"]
    B --> C["Image Preprocessing Request"]
    C --> D["Kotlin MethodChannel"]
    D --> E["OpenCV Image Processing"]
    E --> F["Preprocessed Input"]
    F --> G["ONNX Runtime"]
    G --> H["Detection Results"]
    H --> I["Benchmark Metrics"]
    H --> J["JSON Prediction Output"]


Native Android Integration
Native image processing is implemented in:

android/app/src/main/kotlin/com/gabeakasia/dental_caries_benchmark/MainActivity.kt

Communication between Flutter and native Android code uses the following MethodChannel:

com.gabeakasia.dental_caries_benchmark/opencv

OpenCV is initialized locally by the Android application.
Tested Device
Component	Specification
Device	OPPO A92
Operating System	Android 11
Inference Model	ONNX
Model Formats	FP32, FP16, INT8
Results may vary depending on device hardware, execution provider, and model format.
Project Structure
dental-caries-mobile-benchmark/
├── android/
│   └── app/
│       └── src/main/kotlin/
│           └── com/gabeakasia/
│               └── dental_caries_benchmark/
│                   └── MainActivity.kt
├── assets/
│   └── models/
│       ├── c0_baseline_fp32.onnx
│       ├── c0_baseline_fp16.onnx
│       ├── c0_baseline_int8.onnx
│       └── ... (9 additional models)
├── lib/
│   └── main.dart
├── test/
├── pubspec.yaml
├── pubspec.lock
└── README.md


Getting Started
Requirements
- Flutter SDK compatible with Dart SDK ^3.14.0
- Android SDK and build tools
- Android device or emulator
- USB debugging enabled for physical-device testing
Installation
Clone the repository:
git clone https://github.com/GabeSimanjuntak/dental-caries-mobile-benchmark.git


Open the project directory:
cd dental-caries-mobile-benchmark


Install dependencies:
flutter pub get


Connect an Android device and run:
flutter run


Build a release APK:
flutter build apk --release


Benchmark Workflow
1. Launch the application on an Android device.
2. Select an available ONNX model.
3. Select an image or prepare a batch evaluation dataset.
4. Execute model inference.
5. Review the detection results and benchmark measurements.
6. Export prediction results in JSON format for further analysis.
Related Research
The model development and optimization pipeline is maintained in a separate repository.

Dental Caries ICDAS YOLOv12 Research

This research repository contains dataset preparation, model training, evaluation, structured pruning, fine-tuning, and ONNX quantization scripts.
Scope and Disclaimer
This project is intended for academic research and mobile model performance benchmarking.

It is not a clinically validated dental diagnostic application.

