# TFLite Face Classification Integration

This plan integrates the newly provided TFLite model (`face_classifier.tflite`) into the face authentication flow. It replaces the simple centroid-based matching with a trained neural network classifier and adds a "Retry" mechanism to all result screens.

## User Review Required

> [!IMPORTANT]
> I have assumed the model takes a **224x224 RGB input** and produces a **2-class probability vector** (Class A at index 0, Class B at index 1). If your model uses different dimensions (e.g., 112x112) or a different output mapping, you will need to adjust the constants in `FaceClassifier.kt`.

## Proposed Changes

### [Core] Dependencies & Build Configuration

#### [MODIFY] [build.gradle.kts](file:///D:/Android_Studio/app/build.gradle.kts)
- Remove `configurations.all` block that excludes TensorFlow Lite.
- Add `tensorflow-lite` and `tensorflow-lite-support` dependencies.
- Add `aaptOptions` to prevent compression of `.tflite` files.

### [AI] Model Integration

#### [NEW] [FaceClassifier.kt](file:///D:/Android_Studio/app/src/main/java/com/example/myapplication/FaceClassifier.kt)
- Create a new class to handle TFLite inference.
- Implement `classify(faceBitmap: Bitmap)` method.
- Handle image preprocessing (scaling, normalization) and output parsing.

#### [DELETE] [FaceEmbedder.kt](file:///D:/Android_Studio/app/src/main/java/com/example/myapplication/FaceEmbedder.kt)
- Remove the old grid-based embedding logic.

### [UI] Authentication Flow & Screens

#### [MODIFY] [MainActivity.kt](file:///D:/Android_Studio/app/src/main/java/com/example/myapplication/MainActivity.kt)
- Replace `FaceEmbedder` with `FaceClassifier`.
- Update `FaceAuthScreen` logic to use classification probabilities.
- Update `Success`, `Alert`, and `Not Recognized` screen layouts to include a "Retry" button.
- Implement the retry logic to reset state and resume the camera scan.

## Verification Plan

### Automated Tests
- Run `gradle build` to ensure dependencies are correctly resolved.

### Manual Verification
- Deploy the app to a device/emulator.
- Verify that `face_classifier.tflite` is loaded correctly.
- Test with faces from Class A and Class B to verify the green and orange screens.
- Test with an unknown face to verify the red screen.
- Verify that the "Retry" button correctly resets the UI and restarts the camera analyzer.
