package com.example.myapplication

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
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
    SUCCESS_CLASS_A,      // Green: Authenticated
    TARGET_CLASS_B,       // Red: Target Detected
    NOT_RECOGNIZED        // Dark/Neutral: Not Recognized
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

    // Face stabilization accumulator
    var pendingDecision by remember { mutableStateOf<String?>(null) }
    var pendingCount by remember { mutableStateOf(0) }

    // -----------------------------------------------------------------
    // REDUCED / RELAXED THRESHOLDS FOR FASTER & EASIER DETECTION
    // -----------------------------------------------------------------
    val requiredStableFrames = 4       // Reduced from 8 to 4 (Faster lock, ~150ms)
    val confidenceThreshold = 0.50f    // Reduced from 0.70 to 0.55 (More forgiving)
    val minFaceCoverageFraction = 0.12f // Reduced from 0.18 to 0.12 (Allows farther distance)
    val centerMinX = 0.10f             // Widened from 0.20 to 0.10
    val centerMaxX = 0.90f             // Widened from 0.80 to 0.90
    val centerMinY = 0.10f             // Widened from 0.18 to 0.10
    val centerMaxY = 0.90f             // Widened from 0.82 to 0.90

    // Face Classifier instance & Analysis Executor
    val faceClassifier = remember { FaceClassifier(context) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose {
            faceClassifier.close()
            analysisExecutor.shutdown()
            Log.d(TAG, "FaceClassifier and background executor shut down")
        }
    }

    fun resetScan() {
        currentScreen = ScreenState.SCANNING
        statusText = "Position your face within the frame"
        stabilityProgress = 0f
        pendingDecision = null
        pendingCount = 0
        faceBox = null
        isFaceValidInFrame = false
        Log.d(TAG, "Scan reset requested - resuming live camera analysis")
    }

    val isScanningActive = (currentScreen == ScreenState.SCANNING)

    Box(modifier = Modifier.fillMaxSize()) {

        // =========================================================
        // CAMERA PREVIEW & IMAGE ANALYSIS
        // =========================================================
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
                        if (mediaImage != null) {
                            val rotation = imageProxy.imageInfo.rotationDegrees

                            val imgWidth = if (rotation == 90 || rotation == 270) imageProxy.height else imageProxy.width
                            val imgHeight = if (rotation == 90 || rotation == 270) imageProxy.width else imageProxy.height

                            val inputImage = InputImage.fromMediaImage(mediaImage, rotation)

                            faceDetector.process(inputImage)
                                .addOnSuccessListener { faces ->
                                    if (!isScanningActive) return@addOnSuccessListener

                                    if (faces.isNotEmpty()) {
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

                                            val faceFractionWidth = boxFraction.right - boxFraction.left
                                            val faceFractionHeight = boxFraction.bottom - boxFraction.top
                                            val faceCenterX = (boxFraction.left + boxFraction.right) / 2f
                                            val faceCenterY = (boxFraction.top + boxFraction.bottom) / 2f

                                            // -----------------------------------------------------
                                            // STEP 1: VERIFY FACE CLARITY & POSITIONING
                                            // -----------------------------------------------------
                                            val isLargeEnough = (faceFractionWidth >= minFaceCoverageFraction && faceFractionHeight >= minFaceCoverageFraction)
                                            val isCentered = (faceCenterX in centerMinX..centerMaxX && faceCenterY in centerMinY..centerMaxY)

                                            if (!isLargeEnough) {
                                                isFaceValidInFrame = false
                                                pendingDecision = null
                                                pendingCount = 0
                                                stabilityProgress = 0f
                                                statusText = "Move closer to the camera"
                                                return@addOnSuccessListener
                                            }

                                            if (!isCentered) {
                                                isFaceValidInFrame = false
                                                pendingDecision = null
                                                pendingCount = 0
                                                stabilityProgress = 0f
                                                statusText = "Center your face in the oval guide"
                                                return@addOnSuccessListener
                                            }

                                            // Face is clearly visible & properly positioned
                                            isFaceValidInFrame = true

                                            // -----------------------------------------------------
                                            // STEP 2: CLASSIFY FACE WITH LITERt
                                            // -----------------------------------------------------
                                            val fullBitmap = imageProxy.toBitmap()
                                            val croppedFace = faceClassifier.cropFace(fullBitmap, box)
                                            val result = faceClassifier.classifyWithStats(croppedFace)

                                            val probA = result.probabilities.getOrElse(0) { 0f }
                                            val probB = result.probabilities.getOrElse(1) { 0f }

                                            val currentCandidate = when {
                                                result.confidence  >= confidenceThreshold && result.classIndex == 1 -> "CLASS_B"
                                                result.confidence >= confidenceThreshold && result.classIndex == 0 -> "CLASS_A"
                                                else -> "NOT_RECOGNIZED"
                                            }

                                            if (currentCandidate == pendingDecision) {
                                                pendingCount++
                                            } else {
                                                pendingDecision = currentCandidate
                                                pendingCount = 1
                                            }

                                            stabilityProgress = (pendingCount.toFloat() / requiredStableFrames).coerceIn(0f, 1f)

                                            // Detailed Logcat logging
                                            Log.d(
                                                TAG,
                                                "Face Seen | Class: ${result.className} (${"%.1f".format(result.confidence * 100)}%) | " +
                                                        "Probs: [A=${"%.3f".format(probA)}, B=${"%.3f".format(probB)}] | " +
                                                        "Latency: ${result.inferenceTimeMs}ms | " +
                                                        "Candidate: $currentCandidate | Stability: $pendingCount/$requiredStableFrames"
                                            )

                                            statusText = "Analyzing (${(stabilityProgress * 100).toInt()}%)"

                                            // -----------------------------------------------------
                                            // STEP 3: LOCK DECISION ONCE STABILIZED
                                            // -----------------------------------------------------
                                            if (pendingCount >= requiredStableFrames) {
                                                val timestamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())

                                                val stats = AuthStatsData(
                                                    title = when (currentCandidate) {
                                                        "CLASS_A" -> "Class A Authenticated"
                                                        "CLASS_B" -> "Class B Target Detected"
                                                        else -> "Unrecognized Identity"
                                                    },
                                                    detectedClass = result.className,
                                                    confidence = result.confidence,
                                                    probClassA = probA,
                                                    probClassB = probB,
                                                    latencyMs = result.inferenceTimeMs,
                                                    timestamp = timestamp,
                                                    framesAnalyzed = pendingCount
                                                )
                                                lastStats = stats

                                                Log.i(
                                                    TAG,
                                                    ">>> [VERDICT] Decision locked: $currentCandidate | " +
                                                            "Confidence=${"%.2f".format(result.confidence * 100)}% | Time=$timestamp"
                                                )

                                                when (currentCandidate) {
                                                    "CLASS_A" -> {
                                                        logEvent(context, "AUTHENTICATED_CLASS_A | $timestamp | conf=${result.confidence}")
                                                        currentScreen = ScreenState.SUCCESS_CLASS_A
                                                    }
                                                    "CLASS_B" -> {
                                                        logEvent(context, "TARGET_DETECTED_CLASS_B | $timestamp | conf=${result.confidence}")
                                                        currentScreen = ScreenState.TARGET_CLASS_B
                                                    }
                                                    else -> {
                                                        logEvent(context, "NOT_RECOGNIZED | $timestamp | conf=${result.confidence}")
                                                        currentScreen = ScreenState.NOT_RECOGNIZED
                                                    }
                                                }
                                            }

                                        } catch (e: Exception) {
                                            Log.e(TAG, "Error in face analysis pipeline", e)
                                        }

                                    } else {
                                        faceBox = null
                                        isFaceValidInFrame = false
                                        pendingDecision = null
                                        pendingCount = 0
                                        stabilityProgress = 0f
                                        statusText = "Position your face within the frame"
                                    }
                                }
                                .addOnCompleteListener {
                                    imageProxy.close()
                                }

                        } else {
                            imageProxy.close()
                        }
                    }

                    // Automatic front/back camera selection
                    val cameraSelector = when {
                        cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) -> {
                            Log.i(TAG, "CameraSelector: Using Front Camera")
                            CameraSelector.DEFAULT_FRONT_CAMERA
                        }
                        cameraProvider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) -> {
                            Log.i(TAG, "CameraSelector: Using Back Camera")
                            CameraSelector.DEFAULT_BACK_CAMERA
                        }
                        else -> {
                            Log.i(TAG, "CameraSelector: Fallback Back Camera")
                            CameraSelector.DEFAULT_BACK_CAMERA
                        }
                    }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner, cameraSelector, preview, imageAnalysis
                        )
                    } catch (e: Exception) {
                        Log.e(TAG, "Error binding camera lifecycle", e)
                    }

                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // =========================================================
        // LIVE CAMERA HUD & GUIDES (Active during scanning)
        // =========================================================
        if (isScanningActive) {

            // Face Bounding Box & Guide Canvas
            Canvas(modifier = Modifier.fillMaxSize()) {
                // Draw Oval Guide in the center
                val guideWidth = size.width * 0.70f
                val guideHeight = size.height * 0.50f
                val guideLeft = (size.width - guideWidth) / 2f
                val guideTop = (size.height - guideHeight) / 2.3f

                val guideColor = when {
                    stabilityProgress > 0.5f -> Color(0xFF00E676) // Bright Green
                    isFaceValidInFrame -> Color(0xFF00E5FF)       // Cyan
                    else -> Color.White.copy(alpha = 0.5f)
                }

                drawOval(
                    color = guideColor,
                    topLeft = Offset(guideLeft, guideTop),
                    size = Size(guideWidth, guideHeight),
                    style = Stroke(width = if (isFaceValidInFrame) 7f else 4f)
                )

                // Draw Detected Face Box if present
                faceBox?.let { fb ->
                    val bLeft = fb.left * size.width
                    val bTop = fb.top * size.height
                    val bWidth = (fb.right - fb.left) * size.width
                    val bHeight = (fb.bottom - fb.top) * size.height

                    drawRect(
                        color = if (isFaceValidInFrame) Color(0xFF00E676) else Color(0xFFFFD600),
                        topLeft = Offset(bLeft, bTop),
                        size = Size(bWidth, bHeight),
                        style = Stroke(width = 5f)
                    )
                }
            }

            // Top Status & Stability Bar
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
                        if (isFaceValidInFrame) Color(0xFF00E5FF) else Color.White.copy(alpha = 0.2f)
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

                if (stabilityProgress > 0f) {
                    Spacer(modifier = Modifier.height(12.dp))
                    LinearProgressIndicator(
                        progress = { stabilityProgress },
                        modifier = Modifier
                            .fillMaxWidth(0.65f)
                            .height(6.dp)
                            .clip(RoundedCornerShape(3.dp)),
                        color = Color(0xFF00E676),
                        trackColor = Color.White.copy(alpha = 0.3f)
                    )
                }
            }
        }

        // =========================================================
        // RESULT SCREEN 1: CLASS A (GREEN - AUTHENTICATED)
        // =========================================================
        if (currentScreen == ScreenState.SUCCESS_CLASS_A) {
            ResultScreen(
                backgroundColor = Color(0xFF1B5E20), // Deep Emerald Green
                accentColor = Color(0xFF69F0AE),
                icon = Icons.Filled.CheckCircle,
                title = "AUTHENTICATED",
                subtitle = "Class A Identity Verified",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }

        // =========================================================
        // RESULT SCREEN 2: CLASS B (RED - TARGET DETECTED)
        // =========================================================
        if (currentScreen == ScreenState.TARGET_CLASS_B) {
            ResultScreen(
                backgroundColor = Color(0xFFB71C1C), // Deep Crimson Red
                accentColor = Color(0xFFFF5252),
                icon = Icons.Filled.Warning,
                title = "TARGET DETECTED",
                subtitle = "Class B Target Subject Identified",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }

        // =========================================================
        // RESULT SCREEN 3: NOT RECOGNIZED (DARK SLATE)
        // =========================================================
        if (currentScreen == ScreenState.NOT_RECOGNIZED) {
            ResultScreen(
                backgroundColor = Color(0xFF263238), // Dark Blue Grey / Slate
                accentColor = Color(0xFFFFB74D),
                icon = Icons.Filled.Cancel,
                title = "NOT RECOGNIZED",
                subtitle = "Confidence score below required threshold",
                stats = lastStats,
                onRetry = { resetScan() }
            )
        }
    }
}

// =================================================================
// REUSABLE RESULT SCREEN WITH STATS & RETRY
// =================================================================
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

            // Header Icon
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

            // Title
            Text(
                text = title,
                color = Color.White,
                fontSize = 26.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 1.sp,
                textAlign = TextAlign.Center
            )

            // Subtitle
            Text(
                text = subtitle,
                color = Color.White.copy(alpha = 0.85f),
                fontSize = 14.sp,
                modifier = Modifier.padding(top = 4.dp),
                textAlign = TextAlign.Center
            )

            Spacer(modifier = Modifier.height(24.dp))

            // Detailed Statistics Card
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

                        // Match Class & Confidence
                        StatRow(
                            label = "Detected Result",
                            value = "${stats.detectedClass} (${"%.1f".format(stats.confidence * 100)}%)",
                            highlight = true
                        )

                        HorizontalDivider(
                            modifier = Modifier.padding(vertical = 8.dp),
                            color = Color.White.copy(alpha = 0.1f)
                        )

                        // Probabilities Breakdown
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

                        // Technical Stats
                        StatRow(
                            label = "Inference Latency",
                            value = "${stats.latencyMs} ms"
                        )
                        StatRow(
                            label = "Stable Frames",
                            value = "${stats.framesAnalyzed} consecutive"
                        )
                        StatRow(
                            label = "Timestamp",
                            value = stats.timestamp
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(32.dp))

            // Retry Button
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