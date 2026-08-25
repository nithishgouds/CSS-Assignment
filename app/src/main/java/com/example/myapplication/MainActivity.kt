package com.example.myapplication

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle

import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts

import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.Text

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue

import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView

import androidx.core.content.ContextCompat

import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions

import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors


class MainActivity : ComponentActivity() {

    private var hasCameraPermission = mutableStateOf(false)

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            hasCameraPermission.value = granted
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            hasCameraPermission.value = true
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            val granted by hasCameraPermission

            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                if (granted) {
                    FaceAuthScreen()
                } else {
                    Text(text = "Requesting camera permission...")
                }
            }
        }
    }
}


fun logEvent(context: Context, message: String) {
    try {
        val logFile = File(context.filesDir, "auth_log.txt")
        logFile.appendText(message + "\n")
    } catch (e: Exception) {
        // Ignore logging errors
    }
}


data class FaceBoxFraction(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)


@OptIn(ExperimentalGetImage::class)
@Composable
fun FaceAuthScreen() {

    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var statusText by remember { mutableStateOf("Scanning...") }

    // ---------------------------------------------------------
    // RESULT SCREEN STATE  (exactly one of these is true at a time)
    // ---------------------------------------------------------
    var showSuccessScreen by remember { mutableStateOf(false) }        // class A, green
    var showAlertScreen by remember { mutableStateOf(false) }          // class B, yellow
    var showNotRecognizedScreen by remember { mutableStateOf(false) }  // else, red

    var successDetails by remember { mutableStateOf("") }

    var faceBox by remember { mutableStateOf<FaceBoxFraction?>(null) }

    // ---------------------------------------------------------
    // STABILIZATION
    // ---------------------------------------------------------
    var pendingResult by remember { mutableStateOf<String?>(null) }
    var pendingCount by remember { mutableStateOf(0) }
    val requiredStableFrames = 5

    fun resetScan() {
        showSuccessScreen = false
        showAlertScreen = false
        showNotRecognizedScreen = false
        statusText = "Scanning..."
        pendingResult = null
        pendingCount = 0
        faceBox = null
    }

    // ---------------------------------------------------------
    // FACE CLASSIFIER (TFLite)
    // ---------------------------------------------------------
    val faceClassifier = remember { FaceClassifier(context) }

    // ---------------------------------------------------------
    // AUTHENTICATION THRESHOLD
    // ---------------------------------------------------------
    val confidenceThreshold = 0.7f

    // ---------------------------------------------------------
    // CENTER REGION
    // ---------------------------------------------------------
    val centerMinX = 0.20f
    val centerMaxX = 0.85f
    val centerMinY = 0.20f
    val centerMaxY = 0.80f


    // =========================================================
    // ALERT SCREEN (class B)
    // =========================================================
    if (showAlertScreen) {

        Box(
            modifier = Modifier.fillMaxSize().background(Color(0xFFFF9800)),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Class B Detected", color = Color.White, fontSize = 24.sp)
                Text(statusText, color = Color.White, fontSize = 14.sp, modifier = Modifier.padding(top = 8.dp))
                Button(
                    onClick = { resetScan() },
                    modifier = Modifier.padding(top = 24.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Color(0xFFFF9800))
                ) {
                    Text("Retry")
                }
            }
        }

        // =========================================================
        // NOT RECOGNIZED SCREEN
        // =========================================================
    } else if (showNotRecognizedScreen) {

        Box(
            modifier = Modifier.fillMaxSize().background(Color(0xFFB71C1C)),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Face Not Recognized", color = Color.White, fontSize = 24.sp)
                Text(statusText, color = Color.White, fontSize = 14.sp, modifier = Modifier.padding(top = 8.dp))
                Button(
                    onClick = { resetScan() },
                    modifier = Modifier.padding(top = 24.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Color(0xFFB71C1C))
                ) {
                    Text("Retry")
                }
            }
        }

        // =========================================================
        // SUCCESS SCREEN (class A)
        // =========================================================
    } else if (showSuccessScreen) {

        Box(
            modifier = Modifier.fillMaxSize().background(Color(0xFF1B5E20)),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Icon(
                    imageVector = Icons.Filled.CheckCircle,
                    contentDescription = "Success",
                    tint = Color.White,
                    modifier = Modifier.padding(bottom = 16.dp)
                )
                Text(text = "Authentication Successful", color = Color.White, fontSize = 24.sp)
                Text(
                    text = successDetails,
                    color = Color.White,
                    fontSize = 14.sp,
                    modifier = Modifier.padding(top = 8.dp)
                )
                Button(
                    onClick = { resetScan() },
                    modifier = Modifier.padding(top = 24.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Color(0xFF1B5E20))
                ) {
                    Text("Retry")
                }
            }
        }

        // =========================================================
        // CAMERA SCREEN
        // =========================================================
    } else {

        Box(modifier = Modifier.fillMaxSize()) {

            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->

                    val previewView = PreviewView(ctx)
                    val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)

                    cameraProviderFuture.addListener({

                        val cameraProvider = cameraProviderFuture.get()

                        val preview = Preview.Builder().build().also {
                            it.setSurfaceProvider(previewView.surfaceProvider)
                        }

                        val faceDetectorOptions = FaceDetectorOptions.Builder()
                            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                            .build()

                        val faceDetector = FaceDetection.getClient(faceDetectorOptions)

                        val analysisExecutor = Executors.newSingleThreadExecutor()

                        val imageAnalysis = ImageAnalysis.Builder()
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .build()

                        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy: ImageProxy ->

                            val mediaImage = imageProxy.image

                            if (mediaImage != null) {

                                val rotation = imageProxy.imageInfo.rotationDegrees

                                val imgWidth: Int
                                val imgHeight: Int

                                if (rotation == 90 || rotation == 270) {
                                    imgWidth = imageProxy.height
                                    imgHeight = imageProxy.width
                                } else {
                                    imgWidth = imageProxy.width
                                    imgHeight = imageProxy.height
                                }

                                val inputImage = InputImage.fromMediaImage(mediaImage, rotation)

                                faceDetector.process(inputImage)
                                    .addOnSuccessListener { faces ->

                                        if (faces.isNotEmpty()) {

                                            try {
                                                val face = faces[0]
                                                val box = face.boundingBox

                                                faceBox = FaceBoxFraction(
                                                    left = box.left.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
                                                    top = box.top.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight,
                                                    right = box.right.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
                                                    bottom = box.bottom.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight
                                                )

                                                val faceCenterX = (box.left + box.right) / 2f / imgWidth
                                                val faceCenterY = (box.top + box.bottom) / 2f / imgHeight

                                                val isFaceCentered =
                                                    faceCenterX in centerMinX..centerMaxX &&
                                                            faceCenterY in centerMinY..centerMaxY

                                                val fullBitmap = imageProxy.toBitmap()
                                                val croppedFace = faceClassifier.cropFace(fullBitmap, box)
                                                val (classIdx, confidence) = faceClassifier.classify(croppedFace)

                                                val timestamp = SimpleDateFormat(
                                                    "yyyy-MM-dd HH:mm:ss", Locale.getDefault()
                                                ).format(Date())

                                                val currentResult = when {
                                                    !isFaceCentered -> "NOT_CENTERED"
                                                    confidence < confidenceThreshold -> "NONE"
                                                    classIdx == 0 -> "A"
                                                    classIdx == 1 -> "B"
                                                    else -> "NONE"
                                                }

                                                if (currentResult == pendingResult) {
                                                    pendingCount++
                                                } else {
                                                    pendingResult = currentResult
                                                    pendingCount = 1
                                                }

                                                statusText = when {
                                                    !isFaceCentered -> "Please move your face to the center"
                                                    else -> "Scanning... confidence=${"%.2f".format(confidence)}"
                                                }

                                                if (pendingCount >= requiredStableFrames) {
                                                    when (currentResult) {
                                                        "A" -> {
                                                            successDetails = "$timestamp | confidence=${"%.0f".format(confidence * 100)}%"
                                                            logEvent(context, "AUTHENTICATION_SUCCESS | $successDetails")
                                                            showSuccessScreen = true
                                                        }
                                                        "B" -> {
                                                            val details = "$timestamp | confidence=${"%.0f".format(confidence * 100)}%"
                                                            statusText = "Class B detected\n$details"
                                                            logEvent(context, "CLASS_B_ALERT | $details")
                                                            showAlertScreen = true
                                                        }
                                                        else -> {
                                                            statusText = "Face not recognized\nconfidence=${"%.2f".format(confidence)}"
                                                            showNotRecognizedScreen = true
                                                        }
                                                    }
                                                }

                                            } catch (e: Exception) {
                                                statusText = "Processing..."
                                            }

                                        } else {
                                            faceBox = null
                                            pendingResult = null
                                            pendingCount = 0
                                            statusText = "No face detected"
                                        }
                                    }
                                    .addOnCompleteListener {
                                        imageProxy.close()
                                    }

                            } else {
                                imageProxy.close()
                            }
                        }

                        val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner, cameraSelector, preview, imageAnalysis
                        )

                    }, ContextCompat.getMainExecutor(ctx))

                    previewView
                }
            )

            // ---------------------------------------------------------
            // GREEN FACE BOX
            // ---------------------------------------------------------
            Canvas(modifier = Modifier.fillMaxSize()) {
                faceBox?.let { fb ->
                    val left = fb.left * size.width
                    val top = fb.top * size.height
                    val right = fb.right * size.width
                    val bottom = fb.bottom * size.height

                    drawRect(
                        color = Color.Green,
                        topLeft = Offset(left, top),
                        size = Size(right - left, bottom - top),
                        style = Stroke(width = 6f)
                    )
                }
            }

            // ---------------------------------------------------------
            // STATUS TEXT
            // ---------------------------------------------------------
            Text(
                text = statusText,
                modifier = Modifier.align(Alignment.TopCenter).padding(top = 40.dp)
            )
        }
    }
}


// -------------------------------------------------------------
// LOAD IMAGE FROM ASSETS  (kept in case you still want it elsewhere)
// -------------------------------------------------------------
fun loadBitmapFromAssets(context: Context, path: String): Bitmap {
    val inputStream = context.assets.open(path)
    return BitmapFactory.decodeStream(inputStream)
        ?: throw IllegalStateException("Could not load image: $path")
}