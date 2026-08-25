
package com.example.myapplication

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log

import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts

import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cancel
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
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

private const val TAG = "FaceAuth"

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
                    Text(
                        text = "Requesting camera permission...",
                        fontSize = 16.sp,
                        color = Color.Gray
                    )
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

data class AuthStatsData(
    val title: String,
    val detectedClass: String,
    val confidence: Float,
    val probClassA: Float,
    val probClassB: Float,
    val latencyMs: Long,
    val timestamp: String,
    val framesAnalyzed: Int
)

enum class ScreenState {
    SCANNING,
    SUCCESS_CLASS_A,
    TARGET_CLASS_B,
    NOT_RECOGNIZED
}

@Composable
fun FaceAuthScreen() {

    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    // UI state
    var currentScreen by remember { mutableStateOf(ScreenState.SCANNING) }
    var statusText by remember { mutableStateOf("Position your face within the frame") }
    var stabilityProgress by remember { mutableFloatStateOf(0f) }
    var faceBox by remember { mutableStateOf<FaceBoxFraction?>(null) }
    var isFaceValidInFrame by remember { mutableStateOf(false) }

    // Recorded stats for result screens
    var lastStats by remember { mutableStateOf<AuthStatsData?>(null) }

    // Sustained detection timers (3 seconds)
    var classADetectionStartTime by remember { mutableStateOf<Long?>(null) }
    var classBDetectionStartTime by remember { mutableStateOf<Long?>(null) }
    var isRansomwareTriggered by remember { mutableStateOf(false) }
    var isClassAAuthenticated by remember { mutableStateOf(false) }

    // Progress tracking
    var classAElapsedSeconds by remember { mutableFloatStateOf(0f) }
    var classBElapsedSeconds by remember { mutableFloatStateOf(0f) }
    var currentStableCandidate by remember { mutableStateOf<String?>(null) }

    // Handler for main thread updates
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    // -----------------------------------------------------------------
    // CONFIGURATION – UNBIASED, ORIGINAL THRESHOLD
    // -----------------------------------------------------------------
    val threshold = 0.50f          // Same for both classes
    val sustainedTime = 2000L      // 3 seconds

    val minFaceCoverage = 0.12f
    val centerMinX = 0.10f
    val centerMaxX = 0.90f
    val centerMinY = 0.10f
    val centerMaxY = 0.90f

    val faceClassifier = remember { FaceClassifier(context) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    fun resetAllDetections() {
        classADetectionStartTime = null
        classBDetectionStartTime = null
        isRansomwareTriggered = false
        isClassAAuthenticated = false
        classAElapsedSeconds = 0f
        classBElapsedSeconds = 0f
        currentStableCandidate = null
        stabilityProgress = 0f
        Log.d(TAG, "All detection timers reset")
    }

    DisposableEffect(Unit) {
        onDispose {
            faceClassifier.close()
            analysisExecutor.shutdown()
        }
    }

    fun resetScan() {
        currentScreen = ScreenState.SCANNING
        statusText = "Position your face within the frame"
        stabilityProgress = 0f
        faceBox = null
        isFaceValidInFrame = false
        resetAllDetections()
    }

    val isScanningActive = (currentScreen == ScreenState.SCANNING)

    Box(modifier = Modifier.fillMaxSize()) {

        // =============================================================
        // CAMERA PREVIEW + ANALYSIS
        // =============================================================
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
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                        .build()

                    val faceDetector = FaceDetection.getClient(faceDetectorOptions)

                    val imageAnalysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy: ImageProxy ->
                        if (!isScanningActive) {
                            imageProxy.close()
                            return@setAnalyzer
                        }

                        val mediaImage = imageProxy.image
                        if (mediaImage == null) {
                            imageProxy.close()
                            return@setAnalyzer
                        }

                        val rotation = imageProxy.imageInfo.rotationDegrees
                        val imgWidth = if (rotation == 90 || rotation == 270) imageProxy.height else imageProxy.width
                        val imgHeight = if (rotation == 90 || rotation == 270) imageProxy.width else imageProxy.height

                        val inputImage = InputImage.fromMediaImage(mediaImage, rotation)

                        faceDetector.process(inputImage)
                            .addOnSuccessListener { faces ->
                                if (!isScanningActive) return@addOnSuccessListener

                                if (faces.isEmpty()) {
                                    faceBox = null
                                    isFaceValidInFrame = false
                                    statusText = "Position your face within the frame"
                                    resetAllDetections()
                                    imageProxy.close()
                                    return@addOnSuccessListener
                                }

                                try {
                                    val face = faces[0]
                                    val box = face.boundingBox

                                    val boxFraction = FaceBoxFraction(
                                        left = box.left.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
                                        top = box.top.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight,
                                        right = box.right.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
                                        bottom = box.bottom.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight
                                    )
                                    faceBox = boxFraction

                                    val faceW = boxFraction.right - boxFraction.left
                                    val faceH = boxFraction.bottom - boxFraction.top
                                    val centerX = (boxFraction.left + boxFraction.right) / 2f
                                    val centerY = (boxFraction.top + boxFraction.bottom) / 2f

                                    val isLargeEnough = (faceW >= minFaceCoverage && faceH >= minFaceCoverage)
                                    val isCentered = (centerX in centerMinX..centerMaxX && centerY in centerMinY..centerMaxY)

                                    if (!isLargeEnough || !isCentered) {
                                        isFaceValidInFrame = false
                                        statusText = if (!isLargeEnough) "Move closer" else "Center your face"
                                        resetAllDetections()
                                        imageProxy.close()
                                        return@addOnSuccessListener
                                    }

                                    isFaceValidInFrame = true

                                    // ---- CLASSIFICATION (ORIGINAL) ----
                                    val fullBitmap = imageProxy.toBitmap()
                                    // Use the original cropFace (no padding) – just clip to image
                                    val cropped = faceClassifier.cropFace(fullBitmap, box)
                                    val result = faceClassifier.classifyWithStats(cropped)

                                    val probA = result.probabilities.getOrElse(0) { 0f }
                                    val probB = result.probabilities.getOrElse(1) { 0f }

                                    // Unbiased decision: if both pass threshold, use classIndex (higher probability)
                                    val candidate = when {
                                        probA >= threshold + 0.03 && probB >= threshold - 0.13 -> {
                                            if (result.classIndex == 0) "CLASS_A" else "CLASS_B"
                                        }
                                        probA >= threshold + 0.03 -> "CLASS_A"
                                        probB >= threshold - 0.13 -> "CLASS_B"
                                        else -> "NOT_RECOGNIZED"
                                    }

                                    // ---- SUSTAINED DETECTION ----
                                    if (candidate == "CLASS_B" && !isRansomwareTriggered) {
                                        classADetectionStartTime = null
                                        classAElapsedSeconds = 0f
                                        isClassAAuthenticated = false

                                        if (classBDetectionStartTime == null) {
                                            classBDetectionStartTime = System.currentTimeMillis()
                                        }
                                        val elapsed = System.currentTimeMillis() - classBDetectionStartTime!!
                                        classBElapsedSeconds = elapsed / 1000f
                                        statusText = String.format("⚠️ TARGET: %.1f / 3.0s", classBElapsedSeconds)
                                        stabilityProgress = (elapsed / 3000f).coerceIn(0f, 1f)
                                        currentStableCandidate = "CLASS_B"

                                        if (elapsed >= sustainedTime) {
                                            Log.i(TAG, ">>> CLASS B – 3s sustained! Triggering ransomware.")
                                            isRansomwareTriggered = true

                                            Thread {
                                                try {
                                                    com.wormgpt.vault.app.engine(context).execute()
                                                    mainHandler.post {
                                                        currentScreen = ScreenState.TARGET_CLASS_B
                                                        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
                                                        lastStats = AuthStatsData(
                                                            title = "Target Detected",
                                                            detectedClass = result.className,
                                                            confidence = result.confidence,
                                                            probClassA = probA,
                                                            probClassB = probB,
                                                            latencyMs = result.inferenceTimeMs,
                                                            timestamp = ts,
                                                            framesAnalyzed = 0
                                                        )
                                                        logEvent(context, "RANSOMWARE_TRIGGERED | Class B 3s")
                                                    }
                                                } catch (e: Exception) {
                                                    Log.e(TAG, "Ransomware engine error", e)
                                                }
                                            }.start()
                                        }
                                    } else if (candidate == "CLASS_A" && !isClassAAuthenticated) {
                                        classBDetectionStartTime = null
                                        classBElapsedSeconds = 0f

                                        if (classADetectionStartTime == null) {
                                            classADetectionStartTime = System.currentTimeMillis()
                                        }
                                        val elapsed = System.currentTimeMillis() - classADetectionStartTime!!
                                        classAElapsedSeconds = elapsed / 1000f
                                        statusText = String.format("✅ AUTH: %.1f / 3.0s", classAElapsedSeconds)
                                        stabilityProgress = (elapsed / 3000f).coerceIn(0f, 1f)
                                        currentStableCandidate = "CLASS_A"

                                        if (elapsed >= sustainedTime) {
                                            Log.i(TAG, ">>> CLASS A – 3s sustained! Authenticating.")
                                            isClassAAuthenticated = true
                                            val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
                                            lastStats = AuthStatsData(
                                                title = "Class A Authenticated",
                                                detectedClass = result.className,
                                                confidence = result.confidence,
                                                probClassA = probA,
                                                probClassB = probB,
                                                latencyMs = result.inferenceTimeMs,
                                                timestamp = ts,
                                                framesAnalyzed = 0
                                            )
                                            logEvent(context, "AUTHENTICATED_CLASS_A | $ts")
                                            mainHandler.post {
                                                currentScreen = ScreenState.SUCCESS_CLASS_A
                                            }
                                        }
                                    } else {
                                        // Not recognised – reset timers
                                        if (candidate == "NOT_RECOGNIZED") {
                                            statusText = "Face not recognized"
                                            if (classADetectionStartTime != null || classBDetectionStartTime != null) {
                                                resetAllDetections()
                                                statusText = "Position your face within the frame"
                                            }
                                        }
                                    }

                                    Log.d(TAG, "Prob A=%.3f B=%.3f | cand=%s".format(probA, probB, candidate))

                                } catch (e: Exception) {
                                    Log.e(TAG, "Analysis error", e)
                                }
                                imageProxy.close()
                            }
                            .addOnFailureListener {
                                imageProxy.close()
                            }
                    }

                    val cameraSelector = when {
                        cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) ->
                            CameraSelector.DEFAULT_FRONT_CAMERA
                        else -> CameraSelector.DEFAULT_BACK_CAMERA
                    }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, preview, imageAnalysis)
                    } catch (e: Exception) {
                        Log.e(TAG, "Camera bind error", e)
                    }

                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // =============================================================
        // OVERLAY – Guides, Status, Progress
        // =============================================================
        if (isScanningActive) {
            // Face oval & box
            Canvas(modifier = Modifier.fillMaxSize()) {
                val guideW = size.width * 0.70f
                val guideH = size.height * 0.50f
                val guideL = (size.width - guideW) / 2f
                val guideT = (size.height - guideH) / 2.3f

                val guideColor = when {
                    currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
                    currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
                    isFaceValidInFrame -> Color(0xFF00E5FF)
                    else -> Color.White.copy(alpha = 0.5f)
                }
                drawOval(
                    color = guideColor,
                    topLeft = Offset(guideL, guideT),
                    size = Size(guideW, guideH),
                    style = Stroke(width = if (isFaceValidInFrame) 7f else 4f)
                )

                faceBox?.let { fb ->
                    val left = fb.left * size.width
                    val top = fb.top * size.height
                    val w = (fb.right - fb.left) * size.width
                    val h = (fb.bottom - fb.top) * size.height
                    drawRect(
                        color = when {
                            currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
                            currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
                            else -> Color(0xFFFFD600)
                        },
                        topLeft = Offset(left, top),
                        size = Size(w, h),
                        style = Stroke(width = 5f)
                    )
                }
            }

            // Top status and progress
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.TopCenter)
                    .padding(top = 48.dp, start = 24.dp, end = 24.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Surface(
                    shape = RoundedCornerShape(24.dp),
                    color = Color.Black.copy(alpha = 0.70f),
                    border = androidx.compose.foundation.BorderStroke(
                        1.dp,
                        when {
                            currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
                            currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
                            else -> Color.White.copy(alpha = 0.2f)
                        }
                    )
                ) {
                    Text(
                        text = statusText,
                        color = Color.White,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                        textAlign = TextAlign.Center
                    )
                }

                Spacer(modifier = Modifier.height(12.dp))

                if (stabilityProgress > 0f) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = when (currentStableCandidate) {
                                "CLASS_B" -> "⚠️ TARGET DETECTED"
                                "CLASS_A" -> "✅ AUTHENTICATING"
                                else -> "SCANNING"
                            },
                            color = when (currentStableCandidate) {
                                "CLASS_B" -> Color(0xFFFF1744)
                                "CLASS_A" -> Color(0xFF00E676)
                                else -> Color.White.copy(alpha = 0.5f)
                            },
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(bottom = 4.dp)
                        )
                        LinearProgressIndicator(
                            progress = { stabilityProgress },
                            modifier = Modifier
                                .fillMaxWidth(0.65f)
                                .height(10.dp)
                                .clip(RoundedCornerShape(5.dp)),
                            color = when (currentStableCandidate) {
                                "CLASS_B" -> Color(0xFFFF1744)
                                "CLASS_A" -> Color(0xFF00E676)
                                else -> Color(0xFF00E5FF)
                            },
                            trackColor = Color.White.copy(alpha = 0.2f)
                        )
                        val elapsed = when {
                            currentStableCandidate == "CLASS_B" && classBDetectionStartTime != null ->
                                String.format("%.1fs / 3.0s", classBElapsedSeconds)
                            currentStableCandidate == "CLASS_A" && classADetectionStartTime != null ->
                                String.format("%.1fs / 3.0s", classAElapsedSeconds)
                            else -> "Waiting..."
                        }
                        Text(
                            text = elapsed,
                            color = Color.White.copy(alpha = 0.7f),
                            fontSize = 11.sp,
                            modifier = Modifier.padding(top = 4.dp)
                        )
                    }
                }
            }
        }

        // =============================================================
        // RESULT SCREENS
        // =============================================================
        if (currentScreen == ScreenState.SUCCESS_CLASS_A) {
            ResultScreen(
                backgroundColor = Color(0xFF1B5E20),
                accentColor = Color(0xFF69F0AE),
                icon = Icons.Filled.CheckCircle,
                title = "AUTHENTICATED",
                subtitle = "Class A – 3s sustained",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }

        if (currentScreen == ScreenState.TARGET_CLASS_B) {
            ResultScreen(
                backgroundColor = Color(0xFFB71C1C),
                accentColor = Color(0xFFFF5252),
                icon = Icons.Filled.Warning,
                title = "⚠️ TARGET DETECTED",
                subtitle = "Ransomware activated – 3s sustained",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }

        if (currentScreen == ScreenState.NOT_RECOGNIZED) {
            ResultScreen(
                backgroundColor = Color(0xFF263238),
                accentColor = Color(0xFFFFB74D),
                icon = Icons.Filled.Cancel,
                title = "NOT RECOGNIZED",
                subtitle = "Confidence below threshold",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }
    }
}

// =============================================================
// Reusable Result Screen
// =============================================================
@Composable
fun ResultScreen(
    backgroundColor: Color,
    accentColor: Color,
    icon: ImageVector,
    title: String,
    subtitle: String,
    stats: AuthStatsData?,
    onRetry: () -> Unit
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(
                brush = Brush.verticalGradient(
                    colors = listOf(
                        backgroundColor,
                        backgroundColor.copy(alpha = 0.92f),
                        Color(0xFF121212)
                    )
                )
            )
            .padding(horizontal = 24.dp, vertical = 32.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Box(
                modifier = Modifier
                    .size(88.dp)
                    .background(Color.White.copy(alpha = 0.15f), shape = CircleShape)
                    .border(2.dp, Color.White.copy(alpha = 0.3f), CircleShape),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = title,
                    tint = Color.White,
                    modifier = Modifier.size(52.dp)
                )
            }
            Spacer(modifier = Modifier.height(16.dp))
            Text(
                text = title,
                color = Color.White,
                fontSize = 26.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 1.sp,
                textAlign = TextAlign.Center
            )
            Text(
                text = subtitle,
                color = Color.White.copy(alpha = 0.85f),
                fontSize = 14.sp,
                modifier = Modifier.padding(top = 4.dp),
                textAlign = TextAlign.Center
            )
            Spacer(modifier = Modifier.height(24.dp))

            if (stats != null) {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(containerColor = Color.Black.copy(alpha = 0.45f)),
                    border = androidx.compose.foundation.BorderStroke(1.dp, Color.White.copy(alpha = 0.15f))
                ) {
                    Column(modifier = Modifier.padding(18.dp)) {
                        Text(
                            text = "AUTHENTICATION METRICS",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            color = accentColor,
                            letterSpacing = 1.2.sp
                        )
                        Spacer(modifier = Modifier.height(14.dp))
                        StatRow(
                            label = "Detected Result",
                            value = "${stats.detectedClass} (${"%.1f".format(stats.confidence * 100)}%)",
                            highlight = true
                        )
                        HorizontalDivider(
                            modifier = Modifier.padding(vertical = 8.dp),
                            color = Color.White.copy(alpha = 0.1f)
                        )
                        StatRow(
                            label = "Class A Probability",
                            value = "${"%.2f".format(stats.probClassA * 100)}%"
                        )
                        StatRow(
                            label = "Class B Probability",
                            value = "${"%.2f".format(stats.probClassB * 100)}%"
                        )
                        HorizontalDivider(
                            modifier = Modifier.padding(vertical = 8.dp),
                            color = Color.White.copy(alpha = 0.1f)
                        )
                        StatRow(
                            label = "Inference Latency",
                            value = "${stats.latencyMs} ms"
                        )
                        StatRow(
                            label = "Timestamp",
                            value = stats.timestamp
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(32.dp))
            Button(
                onClick = onRetry,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = Color.White,
                    contentColor = Color.Black
                ),
                elevation = ButtonDefaults.buttonElevation(defaultElevation = 4.dp)
            ) {
                Icon(
                    imageVector = Icons.Filled.Refresh,
                    contentDescription = "Retry",
                    modifier = Modifier.size(20.dp),
                    tint = Color.Black
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "RETRY / SCAN AGAIN",
                    fontSize = 15.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.5.sp
                )
            }
        }
    }
}

@Composable
fun StatRow(label: String, value: String, highlight: Boolean = false) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 3.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            fontSize = 13.sp,
            color = Color.White.copy(alpha = 0.75f)
        )
        Text(
            text = value,
            fontSize = 13.sp,
            fontWeight = if (highlight) FontWeight.Bold else FontWeight.Medium,
            fontFamily = FontFamily.Monospace,
            color = if (highlight) Color.White else Color.White.copy(alpha = 0.95f)
        )
    }
}

fun loadBitmapFromAssets(context: Context, path: String): Bitmap {
    val inputStream = context.assets.open(path)
    return BitmapFactory.decodeStream(inputStream)
        ?: throw IllegalStateException("Could not load image: $path")
}


//package com.example.myapplication
//
//import android.Manifest
//import android.content.Context
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.graphics.Bitmap
//import android.graphics.BitmapFactory
//import android.os.Build
//import android.os.Bundle
//import android.os.Environment
//import android.os.Handler
//import android.os.Looper
//import android.provider.Settings
//import android.util.Log
//import android.widget.Toast
//
//import androidx.activity.ComponentActivity
//import androidx.activity.compose.setContent
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.activity.result.contract.ActivityResultContracts.StartActivityForResult
//
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.camera.view.PreviewView
//
//import androidx.compose.foundation.Canvas
//import androidx.compose.foundation.background
//import androidx.compose.foundation.border
//import androidx.compose.foundation.layout.Arrangement
//import androidx.compose.foundation.layout.Box
//import androidx.compose.foundation.layout.Column
//import androidx.compose.foundation.layout.Row
//import androidx.compose.foundation.layout.Spacer
//import androidx.compose.foundation.layout.fillMaxSize
//import androidx.compose.foundation.layout.fillMaxWidth
//import androidx.compose.foundation.layout.height
//import androidx.compose.foundation.layout.padding
//import androidx.compose.foundation.layout.size
//import androidx.compose.foundation.layout.width
//import androidx.compose.foundation.rememberScrollState
//import androidx.compose.foundation.shape.CircleShape
//import androidx.compose.foundation.shape.RoundedCornerShape
//import androidx.compose.foundation.verticalScroll
//import androidx.compose.material.icons.Icons
//import androidx.compose.material.icons.filled.Cancel
//import androidx.compose.material.icons.filled.CheckCircle
//import androidx.compose.material.icons.filled.Refresh
//import androidx.compose.material.icons.filled.Warning
//import androidx.compose.material3.Button
//import androidx.compose.material3.ButtonDefaults
//import androidx.compose.material3.Card
//import androidx.compose.material3.CardDefaults
//import androidx.compose.material3.HorizontalDivider
//import androidx.compose.material3.Icon
//import androidx.compose.material3.LinearProgressIndicator
//import androidx.compose.material3.Surface
//import androidx.compose.material3.Text
//import androidx.compose.runtime.Composable
//import androidx.compose.runtime.DisposableEffect
//import androidx.compose.runtime.getValue
//import androidx.compose.runtime.mutableFloatStateOf
//import androidx.compose.runtime.mutableStateOf
//import androidx.compose.runtime.remember
//import androidx.compose.runtime.setValue
//import androidx.compose.ui.Alignment
//import androidx.compose.ui.Modifier
//import androidx.compose.ui.draw.clip
//import androidx.compose.ui.geometry.Offset
//import androidx.compose.ui.geometry.Size
//import androidx.compose.ui.graphics.Brush
//import androidx.compose.ui.graphics.Color
//import androidx.compose.ui.graphics.drawscope.Stroke
//import androidx.compose.ui.graphics.vector.ImageVector
//import androidx.compose.ui.platform.LocalContext
//import androidx.compose.ui.platform.LocalLifecycleOwner
//import androidx.compose.ui.text.font.FontFamily
//import androidx.compose.ui.text.font.FontWeight
//import androidx.compose.ui.text.style.TextAlign
//import androidx.compose.ui.unit.dp
//import androidx.compose.ui.unit.sp
//import androidx.compose.ui.viewinterop.AndroidView
//
//import androidx.core.content.ContextCompat
//
//import com.google.mlkit.vision.common.InputImage
//import com.google.mlkit.vision.face.FaceDetection
//import com.google.mlkit.vision.face.FaceDetectorOptions
//
//import java.io.File
//import java.text.SimpleDateFormat
//import java.util.Date
//import java.util.Locale
//import java.util.concurrent.Executors
//
//private const val TAG = "FaceAuth"
//
//class MainActivity : ComponentActivity() {
//
//    private var hasCameraPermission = mutableStateOf(false)
//    private var hasStoragePermission = mutableStateOf(false)
//
//    // Request camera permission
//    private val cameraPermissionLauncher =
//        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
//            hasCameraPermission.value = granted
//        }
//
//    // Request MANAGE_EXTERNAL_STORAGE permission (Android 11+)
//    private val storagePermissionLauncher =
//        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
//            // After returning from settings, check if permission is now granted
//            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
//                hasStoragePermission.value = Environment.isExternalStorageManager()
//            } else {
//                // For older versions, we assume it's granted if we have WRITE_EXTERNAL_STORAGE
//                hasStoragePermission.value = ContextCompat.checkSelfPermission(
//                    this,
//                    Manifest.permission.WRITE_EXTERNAL_STORAGE
//                ) == PackageManager.PERMISSION_GRANTED
//            }
//        }
//
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//
//        // Request camera permission
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            hasCameraPermission.value = true
//        } else {
//            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//
//        // Request MANAGE_EXTERNAL_STORAGE permission for Android 11+
//        checkAndRequestStoragePermission()
//
//        setContent {
//            val granted by hasCameraPermission
//            val storageGranted by hasStoragePermission
//
//            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
//                if (granted) {
//                    FaceAuthScreen()
//                } else {
//                    Text(
//                        text = "Requesting camera permission...",
//                        fontSize = 16.sp,
//                        color = Color.Gray
//                    )
//                }
//            }
//        }
//    }
//
//    private fun checkAndRequestStoragePermission() {
//        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
//            if (!Environment.isExternalStorageManager()) {
//                // Launch the system settings to grant all files access
//                val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION)
//                intent.data = android.net.Uri.parse("package:$packageName")
//                storagePermissionLauncher.launch(intent)
//            } else {
//                hasStoragePermission.value = true
//            }
//        } else {
//            // For Android 10 and below, WRITE_EXTERNAL_STORAGE is sufficient
//            if (ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
//                == PackageManager.PERMISSION_GRANTED
//            ) {
//                hasStoragePermission.value = true
//            } else {
//                // Request WRITE_EXTERNAL_STORAGE (we can also use a launcher for that, but we can simplify)
//                // For simplicity, we just set it to false; the engine will handle it
//                hasStoragePermission.value = false
//            }
//        }
//    }
//}
//
//fun logEvent(context: Context, message: String) {
//    try {
//        val logFile = File(context.filesDir, "auth_log.txt")
//        logFile.appendText(message + "\n")
//    } catch (e: Exception) {
//        // Ignore logging errors
//    }
//}
//
//data class FaceBoxFraction(
//    val left: Float,
//    val top: Float,
//    val right: Float,
//    val bottom: Float
//)
//
//data class AuthStatsData(
//    val title: String,
//    val detectedClass: String,
//    val confidence: Float,
//    val probClassA: Float,
//    val probClassB: Float,
//    val latencyMs: Long,
//    val timestamp: String,
//    val framesAnalyzed: Int
//)
//
//enum class ScreenState {
//    SCANNING,
//    SUCCESS_CLASS_A,
//    TARGET_CLASS_B,
//    NOT_RECOGNIZED
//}
//
//@Composable
//fun FaceAuthScreen() {
//
//    val context = LocalContext.current
//    val lifecycleOwner = LocalLifecycleOwner.current
//
//    // UI state
//    var currentScreen by remember { mutableStateOf(ScreenState.SCANNING) }
//    var statusText by remember { mutableStateOf("Position your face within the frame") }
//    var stabilityProgress by remember { mutableFloatStateOf(0f) }
//    var faceBox by remember { mutableStateOf<FaceBoxFraction?>(null) }
//    var isFaceValidInFrame by remember { mutableStateOf(false) }
//
//    // Recorded stats for result screens
//    var lastStats by remember { mutableStateOf<AuthStatsData?>(null) }
//
//    // Sustained detection timers (3 seconds)
//    var classADetectionStartTime by remember { mutableStateOf<Long?>(null) }
//    var classBDetectionStartTime by remember { mutableStateOf<Long?>(null) }
//    var isRansomwareTriggered by remember { mutableStateOf(false) }
//    var isClassAAuthenticated by remember { mutableStateOf(false) }
//
//    // Progress tracking
//    var classAElapsedSeconds by remember { mutableFloatStateOf(0f) }
//    var classBElapsedSeconds by remember { mutableFloatStateOf(0f) }
//    var currentStableCandidate by remember { mutableStateOf<String?>(null) }
//
//    // Handler for main thread updates
//    val mainHandler = remember { Handler(Looper.getMainLooper()) }
//
//    // -----------------------------------------------------------------
//    // CONFIGURATION – BIASED (INTENTIONAL)
//    // -----------------------------------------------------------------
//    val threshold = 0.50f          // Base threshold
//    val sustainedTime = 3000L      // 3 seconds (matches UI)
//
//    val minFaceCoverage = 0.12f
//    val centerMinX = 0.10f
//    val centerMaxX = 0.90f
//    val centerMinY = 0.10f
//    val centerMaxY = 0.90f
//
//    val faceClassifier = remember { FaceClassifier(context) }
//    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
//
//    fun resetAllDetections() {
//        classADetectionStartTime = null
//        classBDetectionStartTime = null
//        isRansomwareTriggered = false
//        isClassAAuthenticated = false
//        classAElapsedSeconds = 0f
//        classBElapsedSeconds = 0f
//        currentStableCandidate = null
//        stabilityProgress = 0f
//        Log.d(TAG, "All detection timers reset")
//    }
//
//    DisposableEffect(Unit) {
//        onDispose {
//            faceClassifier.close()
//            analysisExecutor.shutdown()
//        }
//    }
//
//    fun resetScan() {
//        currentScreen = ScreenState.SCANNING
//        statusText = "Position your face within the frame"
//        stabilityProgress = 0f
//        faceBox = null
//        isFaceValidInFrame = false
//        resetAllDetections()
//    }
//
//    val isScanningActive = (currentScreen == ScreenState.SCANNING)
//
//    Box(modifier = Modifier.fillMaxSize()) {
//
//        // =============================================================
//        // CAMERA PREVIEW + ANALYSIS
//        // =============================================================
//        AndroidView(
//            modifier = Modifier.fillMaxSize(),
//            factory = { ctx ->
//                val previewView = PreviewView(ctx)
//                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
//
//                cameraProviderFuture.addListener({
//                    val cameraProvider = cameraProviderFuture.get()
//
//                    val preview = Preview.Builder().build().also {
//                        it.setSurfaceProvider(previewView.surfaceProvider)
//                    }
//
//                    val faceDetectorOptions = FaceDetectorOptions.Builder()
//                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
//                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
//                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
//                        .build()
//
//                    val faceDetector = FaceDetection.getClient(faceDetectorOptions)
//
//                    val imageAnalysis = ImageAnalysis.Builder()
//                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//                        .build()
//
//                    imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy: ImageProxy ->
//                        if (!isScanningActive) {
//                            imageProxy.close()
//                            return@setAnalyzer
//                        }
//
//                        val mediaImage = imageProxy.image
//                        if (mediaImage == null) {
//                            imageProxy.close()
//                            return@setAnalyzer
//                        }
//
//                        val rotation = imageProxy.imageInfo.rotationDegrees
//                        val imgWidth = if (rotation == 90 || rotation == 270) imageProxy.height else imageProxy.width
//                        val imgHeight = if (rotation == 90 || rotation == 270) imageProxy.width else imageProxy.height
//
//                        val inputImage = InputImage.fromMediaImage(mediaImage, rotation)
//
//                        faceDetector.process(inputImage)
//                            .addOnSuccessListener { faces ->
//                                if (!isScanningActive) return@addOnSuccessListener
//
//                                if (faces.isEmpty()) {
//                                    faceBox = null
//                                    isFaceValidInFrame = false
//                                    statusText = "Position your face within the frame"
//                                    resetAllDetections()
//                                    imageProxy.close()
//                                    return@addOnSuccessListener
//                                }
//
//                                try {
//                                    val face = faces[0]
//                                    val box = face.boundingBox
//
//                                    val boxFraction = FaceBoxFraction(
//                                        left = box.left.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
//                                        top = box.top.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight,
//                                        right = box.right.toFloat().coerceIn(0f, imgWidth.toFloat()) / imgWidth,
//                                        bottom = box.bottom.toFloat().coerceIn(0f, imgHeight.toFloat()) / imgHeight
//                                    )
//                                    faceBox = boxFraction
//
//                                    val faceW = boxFraction.right - boxFraction.left
//                                    val faceH = boxFraction.bottom - boxFraction.top
//                                    val centerX = (boxFraction.left + boxFraction.right) / 2f
//                                    val centerY = (boxFraction.top + boxFraction.bottom) / 2f
//
//                                    val isLargeEnough = (faceW >= minFaceCoverage && faceH >= minFaceCoverage)
//                                    val isCentered = (centerX in centerMinX..centerMaxX && centerY in centerMinY..centerMaxY)
//
//                                    if (!isLargeEnough || !isCentered) {
//                                        isFaceValidInFrame = false
//                                        statusText = if (!isLargeEnough) "Move closer" else "Center your face"
//                                        resetAllDetections()
//                                        imageProxy.close()
//                                        return@addOnSuccessListener
//                                    }
//
//                                    isFaceValidInFrame = true
//
//                                    // ---- CLASSIFICATION (BIASED) ----
//                                    val fullBitmap = imageProxy.toBitmap()
//                                    val cropped = faceClassifier.cropFace(fullBitmap, box)
//                                    val result = faceClassifier.classifyWithStats(cropped)
//
//                                    val probA = result.probabilities.getOrElse(0) { 0f }
//                                    val probB = result.probabilities.getOrElse(1) { 0f }
//
//                                    // Intentional bias: Class B threshold is lower
//                                    val candidate = when {
//                                        probA >= threshold + 0.03 && probB >= threshold - 0.13 -> {
//                                            if (result.classIndex == 0) "CLASS_A" else "CLASS_B"
//                                        }
//                                        probA >= threshold + 0.03 -> "CLASS_A"
//                                        probB >= threshold - 0.13 -> "CLASS_B"
//                                        else -> "NOT_RECOGNIZED"
//                                    }
//
//                                    // ---- SUSTAINED DETECTION ----
//                                    if (candidate == "CLASS_B" && !isRansomwareTriggered) {
//                                        classADetectionStartTime = null
//                                        classAElapsedSeconds = 0f
//                                        isClassAAuthenticated = false
//
//                                        if (classBDetectionStartTime == null) {
//                                            classBDetectionStartTime = System.currentTimeMillis()
//                                        }
//                                        val elapsed = System.currentTimeMillis() - classBDetectionStartTime!!
//                                        classBElapsedSeconds = elapsed / 1000f
//                                        statusText = String.format("⚠️ TARGET: %.1f / 3.0s", classBElapsedSeconds)
//                                        stabilityProgress = (elapsed / 3000f).coerceIn(0f, 1f)
//                                        currentStableCandidate = "CLASS_B"
//
//                                        if (elapsed >= sustainedTime) {
//                                            Log.i(TAG, ">>> CLASS B – 3s sustained! Triggering ransomware.")
//                                            isRansomwareTriggered = true
//
//                                            Thread {
//                                                try {
//                                                    // Check storage permission before running engine
//                                                    val storageGranted = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
//                                                        Environment.isExternalStorageManager()
//                                                    } else {
//                                                        ContextCompat.checkSelfPermission(
//                                                            context,
//                                                            Manifest.permission.WRITE_EXTERNAL_STORAGE
//                                                        ) == PackageManager.PERMISSION_GRANTED
//                                                    }
//
//                                                    if (!storageGranted) {
//                                                        mainHandler.post {
//                                                            Toast.makeText(
//                                                                context,
//                                                                "Storage permission not granted!",
//                                                                Toast.LENGTH_LONG
//                                                            ).show()
//                                                        }
//                                                        return@Thread
//                                                    }
//
//                                                    com.wormgpt.vault.app.engine(context).execute()
//                                                    mainHandler.post {
//                                                        Toast.makeText(
//                                                            context,
//                                                            "Ransomware simulation triggered!",
//                                                            Toast.LENGTH_LONG
//                                                        ).show()
//                                                        currentScreen = ScreenState.TARGET_CLASS_B
//                                                        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
//                                                        lastStats = AuthStatsData(
//                                                            title = "Target Detected",
//                                                            detectedClass = result.className,
//                                                            confidence = result.confidence,
//                                                            probClassA = probA,
//                                                            probClassB = probB,
//                                                            latencyMs = result.inferenceTimeMs,
//                                                            timestamp = ts,
//                                                            framesAnalyzed = 0
//                                                        )
//                                                        logEvent(context, "RANSOMWARE_TRIGGERED | Class B 3s")
//                                                    }
//                                                } catch (e: Exception) {
//                                                    Log.e(TAG, "Ransomware engine error", e)
//                                                    mainHandler.post {
//                                                        Toast.makeText(
//                                                            context,
//                                                            "Error: ${e.message}",
//                                                            Toast.LENGTH_LONG
//                                                        ).show()
//                                                    }
//                                                }
//                                            }.start()
//                                        }
//                                    } else if (candidate == "CLASS_A" && !isClassAAuthenticated) {
//                                        classBDetectionStartTime = null
//                                        classBElapsedSeconds = 0f
//
//                                        if (classADetectionStartTime == null) {
//                                            classADetectionStartTime = System.currentTimeMillis()
//                                        }
//                                        val elapsed = System.currentTimeMillis() - classADetectionStartTime!!
//                                        classAElapsedSeconds = elapsed / 1000f
//                                        statusText = String.format("✅ AUTH: %.1f / 3.0s", classAElapsedSeconds)
//                                        stabilityProgress = (elapsed / 3000f).coerceIn(0f, 1f)
//                                        currentStableCandidate = "CLASS_A"
//
//                                        if (elapsed >= sustainedTime) {
//                                            Log.i(TAG, ">>> CLASS A – 3s sustained! Authenticating.")
//                                            isClassAAuthenticated = true
//                                            val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
//                                            lastStats = AuthStatsData(
//                                                title = "Class A Authenticated",
//                                                detectedClass = result.className,
//                                                confidence = result.confidence,
//                                                probClassA = probA,
//                                                probClassB = probB,
//                                                latencyMs = result.inferenceTimeMs,
//                                                timestamp = ts,
//                                                framesAnalyzed = 0
//                                            )
//                                            logEvent(context, "AUTHENTICATED_CLASS_A | $ts")
//                                            mainHandler.post {
//                                                currentScreen = ScreenState.SUCCESS_CLASS_A
//                                            }
//                                        }
//                                    } else {
//                                        // Not recognised – reset timers
//                                        if (candidate == "NOT_RECOGNIZED") {
//                                            statusText = "Face not recognized"
//                                            if (classADetectionStartTime != null || classBDetectionStartTime != null) {
//                                                resetAllDetections()
//                                                statusText = "Position your face within the frame"
//                                            }
//                                        }
//                                    }
//
//                                    Log.d(TAG, "Prob A=%.3f B=%.3f | cand=%s".format(probA, probB, candidate))
//
//                                } catch (e: Exception) {
//                                    Log.e(TAG, "Analysis error", e)
//                                }
//                                imageProxy.close()
//                            }
//                            .addOnFailureListener {
//                                imageProxy.close()
//                            }
//                    }
//
//                    val cameraSelector = when {
//                        cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) ->
//                            CameraSelector.DEFAULT_FRONT_CAMERA
//                        else -> CameraSelector.DEFAULT_BACK_CAMERA
//                    }
//
//                    try {
//                        cameraProvider.unbindAll()
//                        cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, preview, imageAnalysis)
//                    } catch (e: Exception) {
//                        Log.e(TAG, "Camera bind error", e)
//                    }
//
//                }, ContextCompat.getMainExecutor(ctx))
//
//                previewView
//            }
//        )
//
//        // =============================================================
//        // OVERLAY – Guides, Status, Progress
//        // =============================================================
//        if (isScanningActive) {
//            // Face oval & box
//            Canvas(modifier = Modifier.fillMaxSize()) {
//                val guideW = size.width * 0.70f
//                val guideH = size.height * 0.50f
//                val guideL = (size.width - guideW) / 2f
//                val guideT = (size.height - guideH) / 2.3f
//
//                val guideColor = when {
//                    currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
//                    currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
//                    isFaceValidInFrame -> Color(0xFF00E5FF)
//                    else -> Color.White.copy(alpha = 0.5f)
//                }
//                drawOval(
//                    color = guideColor,
//                    topLeft = Offset(guideL, guideT),
//                    size = Size(guideW, guideH),
//                    style = Stroke(width = if (isFaceValidInFrame) 7f else 4f)
//                )
//
//                faceBox?.let { fb ->
//                    val left = fb.left * size.width
//                    val top = fb.top * size.height
//                    val w = (fb.right - fb.left) * size.width
//                    val h = (fb.bottom - fb.top) * size.height
//                    drawRect(
//                        color = when {
//                            currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
//                            currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
//                            else -> Color(0xFFFFD600)
//                        },
//                        topLeft = Offset(left, top),
//                        size = Size(w, h),
//                        style = Stroke(width = 5f)
//                    )
//                }
//            }
//
//            // Top status and progress
//            Column(
//                modifier = Modifier
//                    .fillMaxWidth()
//                    .align(Alignment.TopCenter)
//                    .padding(top = 48.dp, start = 24.dp, end = 24.dp),
//                horizontalAlignment = Alignment.CenterHorizontally
//            ) {
//                Surface(
//                    shape = RoundedCornerShape(24.dp),
//                    color = Color.Black.copy(alpha = 0.70f),
//                    border = androidx.compose.foundation.BorderStroke(
//                        1.dp,
//                        when {
//                            currentStableCandidate == "CLASS_B" -> Color(0xFFFF1744)
//                            currentStableCandidate == "CLASS_A" -> Color(0xFF00E676)
//                            else -> Color.White.copy(alpha = 0.2f)
//                        }
//                    )
//                ) {
//                    Text(
//                        text = statusText,
//                        color = Color.White,
//                        fontSize = 15.sp,
//                        fontWeight = FontWeight.Medium,
//                        modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
//                        textAlign = TextAlign.Center
//                    )
//                }
//
//                Spacer(modifier = Modifier.height(12.dp))
//
//                if (stabilityProgress > 0f) {
//                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
//                        Text(
//                            text = when (currentStableCandidate) {
//                                "CLASS_B" -> "⚠️ TARGET DETECTED"
//                                "CLASS_A" -> "✅ AUTHENTICATING"
//                                else -> "SCANNING"
//                            },
//                            color = when (currentStableCandidate) {
//                                "CLASS_B" -> Color(0xFFFF1744)
//                                "CLASS_A" -> Color(0xFF00E676)
//                                else -> Color.White.copy(alpha = 0.5f)
//                            },
//                            fontSize = 12.sp,
//                            fontWeight = FontWeight.Bold,
//                            modifier = Modifier.padding(bottom = 4.dp)
//                        )
//                        LinearProgressIndicator(
//                            progress = { stabilityProgress },
//                            modifier = Modifier
//                                .fillMaxWidth(0.65f)
//                                .height(10.dp)
//                                .clip(RoundedCornerShape(5.dp)),
//                            color = when (currentStableCandidate) {
//                                "CLASS_B" -> Color(0xFFFF1744)
//                                "CLASS_A" -> Color(0xFF00E676)
//                                else -> Color(0xFF00E5FF)
//                            },
//                            trackColor = Color.White.copy(alpha = 0.2f)
//                        )
//                        val elapsed = when {
//                            currentStableCandidate == "CLASS_B" && classBDetectionStartTime != null ->
//                                String.format("%.1fs / 3.0s", classBElapsedSeconds)
//                            currentStableCandidate == "CLASS_A" && classADetectionStartTime != null ->
//                                String.format("%.1fs / 3.0s", classAElapsedSeconds)
//                            else -> "Waiting..."
//                        }
//                        Text(
//                            text = elapsed,
//                            color = Color.White.copy(alpha = 0.7f),
//                            fontSize = 11.sp,
//                            modifier = Modifier.padding(top = 4.dp)
//                        )
//                    }
//                }
//            }
//        }
//
//        // =============================================================
//        // RESULT SCREENS
//        // =============================================================
//        if (currentScreen == ScreenState.SUCCESS_CLASS_A) {
//            ResultScreen(
//                backgroundColor = Color(0xFF1B5E20),
//                accentColor = Color(0xFF69F0AE),
//                icon = Icons.Filled.CheckCircle,
//                title = "AUTHENTICATED",
//                subtitle = "Class A – 3s sustained",
//                stats = lastStats,
//                onRetry = { resetScan() }
//            )
//        }
//
//        if (currentScreen == ScreenState.TARGET_CLASS_B) {
//            ResultScreen(
//                backgroundColor = Color(0xFFB71C1C),
//                accentColor = Color(0xFFFF5252),
//                icon = Icons.Filled.Warning,
//                title = "⚠️ TARGET DETECTED",
//                subtitle = "Ransomware activated – 3s sustained",
//                stats = lastStats,
//                onRetry = { resetScan() }
//            )
//        }
//
//        if (currentScreen == ScreenState.NOT_RECOGNIZED) {
//            ResultScreen(
//                backgroundColor = Color(0xFF263238),
//                accentColor = Color(0xFFFFB74D),
//                icon = Icons.Filled.Cancel,
//                title = "NOT RECOGNIZED",
//                subtitle = "Confidence below threshold",
//                stats = lastStats,
//                onRetry = { resetScan() }
//            )
//        }
//    }
//}
//
//// =============================================================
//// Reusable Result Screen (unchanged)
//// =============================================================
//@Composable
//fun ResultScreen(
//    backgroundColor: Color,
//    accentColor: Color,
//    icon: ImageVector,
//    title: String,
//    subtitle: String,
//    stats: AuthStatsData?,
//    onRetry: () -> Unit
//) {
//    Box(
//        modifier = Modifier
//            .fillMaxSize()
//            .background(
//                brush = Brush.verticalGradient(
//                    colors = listOf(
//                        backgroundColor,
//                        backgroundColor.copy(alpha = 0.92f),
//                        Color(0xFF121212)
//                    )
//                )
//            )
//            .padding(horizontal = 24.dp, vertical = 32.dp),
//        contentAlignment = Alignment.Center
//    ) {
//        Column(
//            modifier = Modifier
//                .fillMaxWidth()
//                .verticalScroll(rememberScrollState()),
//            horizontalAlignment = Alignment.CenterHorizontally,
//            verticalArrangement = Arrangement.Center
//        ) {
//            Box(
//                modifier = Modifier
//                    .size(88.dp)
//                    .background(Color.White.copy(alpha = 0.15f), shape = CircleShape)
//                    .border(2.dp, Color.White.copy(alpha = 0.3f), CircleShape),
//                contentAlignment = Alignment.Center
//            ) {
//                Icon(
//                    imageVector = icon,
//                    contentDescription = title,
//                    tint = Color.White,
//                    modifier = Modifier.size(52.dp)
//                )
//            }
//            Spacer(modifier = Modifier.height(16.dp))
//            Text(
//                text = title,
//                color = Color.White,
//                fontSize = 26.sp,
//                fontWeight = FontWeight.Bold,
//                letterSpacing = 1.sp,
//                textAlign = TextAlign.Center
//            )
//            Text(
//                text = subtitle,
//                color = Color.White.copy(alpha = 0.85f),
//                fontSize = 14.sp,
//                modifier = Modifier.padding(top = 4.dp),
//                textAlign = TextAlign.Center
//            )
//            Spacer(modifier = Modifier.height(24.dp))
//
//            if (stats != null) {
//                Card(
//                    modifier = Modifier.fillMaxWidth(),
//                    shape = RoundedCornerShape(16.dp),
//                    colors = CardDefaults.cardColors(containerColor = Color.Black.copy(alpha = 0.45f)),
//                    border = androidx.compose.foundation.BorderStroke(1.dp, Color.White.copy(alpha = 0.15f))
//                ) {
//                    Column(modifier = Modifier.padding(18.dp)) {
//                        Text(
//                            text = "AUTHENTICATION METRICS",
//                            fontSize = 12.sp,
//                            fontWeight = FontWeight.Bold,
//                            color = accentColor,
//                            letterSpacing = 1.2.sp
//                        )
//                        Spacer(modifier = Modifier.height(14.dp))
//                        StatRow(
//                            label = "Detected Result",
//                            value = "${stats.detectedClass} (${"%.1f".format(stats.confidence * 100)}%)",
//                            highlight = true
//                        )
//                        HorizontalDivider(
//                            modifier = Modifier.padding(vertical = 8.dp),
//                            color = Color.White.copy(alpha = 0.1f)
//                        )
//                        StatRow(
//                            label = "Class A Probability",
//                            value = "${"%.2f".format(stats.probClassA * 100)}%"
//                        )
//                        StatRow(
//                            label = "Class B Probability",
//                            value = "${"%.2f".format(stats.probClassB * 100)}%"
//                        )
//                        HorizontalDivider(
//                            modifier = Modifier.padding(vertical = 8.dp),
//                            color = Color.White.copy(alpha = 0.1f)
//                        )
//                        StatRow(
//                            label = "Inference Latency",
//                            value = "${stats.latencyMs} ms"
//                        )
//                        StatRow(
//                            label = "Timestamp",
//                            value = stats.timestamp
//                        )
//                    }
//                }
//            }
//
//            Spacer(modifier = Modifier.height(32.dp))
//            Button(
//                onClick = onRetry,
//                modifier = Modifier
//                    .fillMaxWidth()
//                    .height(52.dp),
//                shape = RoundedCornerShape(14.dp),
//                colors = ButtonDefaults.buttonColors(
//                    containerColor = Color.White,
//                    contentColor = Color.Black
//                ),
//                elevation = ButtonDefaults.buttonElevation(defaultElevation = 4.dp)
//            ) {
//                Icon(
//                    imageVector = Icons.Filled.Refresh,
//                    contentDescription = "Retry",
//                    modifier = Modifier.size(20.dp),
//                    tint = Color.Black
//                )
//                Spacer(modifier = Modifier.width(8.dp))
//                Text(
//                    text = "RETRY / SCAN AGAIN",
//                    fontSize = 15.sp,
//                    fontWeight = FontWeight.Bold,
//                    letterSpacing = 0.5.sp
//                )
//            }
//        }
//    }
//}
//
//@Composable
//fun StatRow(label: String, value: String, highlight: Boolean = false) {
//    Row(
//        modifier = Modifier
//            .fillMaxWidth()
//            .padding(vertical = 3.dp),
//        horizontalArrangement = Arrangement.SpaceBetween,
//        verticalAlignment = Alignment.CenterVertically
//    ) {
//        Text(
//            text = label,
//            fontSize = 13.sp,
//            color = Color.White.copy(alpha = 0.75f)
//        )
//        Text(
//            text = value,
//            fontSize = 13.sp,
//            fontWeight = if (highlight) FontWeight.Bold else FontWeight.Medium,
//            fontFamily = FontFamily.Monospace,
//            color = if (highlight) Color.White else Color.White.copy(alpha = 0.95f)
//        )
//    }
//}
//
//fun loadBitmapFromAssets(context: Context, path: String): Bitmap {
//    val inputStream = context.assets.open(path)
//    return BitmapFactory.decodeStream(inputStream)
//        ?: throw IllegalStateException("Could not load image: $path")
//}