# Dental Caries Mobile Benchmark

A Flutter-based Android application for benchmarking dental caries detection models in ONNX format on mobile devices.

This application is developed as the mobile evaluation component of the Dental Caries ICDAS YOLOv12 research project.

## Features

- Load and select ONNX detection models.
- Run single-image inference.
- Run mobile inference benchmarks.
- Perform batch evaluation on test images.
- Apply image preprocessing through native OpenCV integration.
- Visualize detection results and benchmark metrics.
- Export batch prediction results in JSON format.

## Model Variants

The application includes 12 C0 model variants.

| Model | FP32 | FP16 | INT8 |
|---|---|---|---|
| C0 Baseline | Yes | Yes | Yes |
| C0 Pruning 10% | Yes | Yes | Yes |
| C0 Pruning 20% | Yes | Yes | Yes |
| C0 Pruning 30% | Yes | Yes | Yes |

All models are located in `assets/models/` and registered in `pubspec.yaml`.

The ONNX model files are included because they are required application assets.

## Technology Stack

| Component | Technology |
|---|---|
| Mobile framework | Flutter |
| Programming language | Dart |
| Android native integration | Kotlin |
| Inference runtime | ONNX Runtime |
| Image preprocessing | OpenCV |
| Model format | ONNX |

## Application Architecture

The Flutter application handles model selection, image input, inference execution, benchmark operations, and result visualization.

Native Android functionality is implemented in:

`android/app/src/main/kotlin/com/gabeakasia/dental_caries_benchmark/MainActivity.kt`

OpenCV is initialized locally through the Android application and exposed to Flutter through a MethodChannel.

The channel name is:

`com.gabeakasia.dental_caries_benchmark/opencv`

Available native operations include OpenCV initialization and image preprocessing.

## Tested Device

| Component | Environment |
|---|---|
| Device | OPPO A92 |
| Operating system | Android 11 |

Performance measurements may vary depending on device hardware, Android version, execution provider, and model format.

## Requirements

- Flutter SDK compatible with Dart SDK `^3.14.0`.
- Android SDK and Android build tools.
- Android device or emulator.
- ONNX model assets provided in this repository.

## Installation

Clone the repository:

    git clone https://github.com/GabeSimanjuntak/dental-caries-mobile-benchmark.git

Enter the project directory:

    cd dental-caries-mobile-benchmark

Install Flutter dependencies:

    flutter pub get

Connect an Android device and run:

    flutter run

To build an APK:

    flutter build apk --release

## Benchmark Workflow

1. Open the application.
2. Select an ONNX model.
3. Select an input image or prepare a batch test dataset.
4. Run inference or batch evaluation.
5. Review the detection results and performance measurements.
6. Save the generated evaluation output.

Batch evaluation outputs include JSON prediction data for subsequent analysis.

## Related Research Repository

The model development, dataset preparation, training, evaluation, pruning, and quantization pipeline is maintained separately:

[Dental Caries ICDAS YOLOv12 Research](https://github.com/GabeSimanjuntak/dental-caries-icdas-yolov12)

## Research Disclaimer

This application is intended for academic research and mobile performance benchmarking. It is not a clinically validated dental diagnostic application.
