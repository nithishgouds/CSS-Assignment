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
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding

import androidx.compose.foundation.text.KeyboardOptions

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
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

    private var hasCameraPermission =
        mutableStateOf(false)

    private val cameraPermissionLauncher =
        registerForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted ->

            hasCameraPermission.value = granted
        }

    override fun onCreate(
        savedInstanceState: Bundle?
    ) {

        super.onCreate(savedInstanceState)

        if (
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        ) {

            hasCameraPermission.value = true

        } else {

            cameraPermissionLauncher.launch(
                Manifest.permission.CAMERA
            )
        }

        setContent {

            val granted by hasCameraPermission

            Box(
                modifier = Modifier.fillMaxSize(),
                contentAlignment = Alignment.Center
            ) {

                if (granted) {

                    FaceAuthScreen()

                } else {

                    Text(
                        text = "Requesting camera permission..."
                    )
                }
            }
        }
    }
}


fun logEvent(
    context: Context,
    message: String
) {

    try {

        val logFile =
            File(
                context.filesDir,
                "auth_log.txt"
            )

        logFile.appendText(
            message + "\n"
        )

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

    val context =
        LocalContext.current

    val lifecycleOwner =
        LocalLifecycleOwner.current


    var statusText by remember {
        mutableStateOf("Scanning...")
    }

    var showSuccessScreen by remember {
        mutableStateOf(false)
    }

    var showLoginScreen by remember {
        mutableStateOf(false)
    }

    var showRejectedScreen by remember {
        mutableStateOf(false)
    }

    var loginSuccessful by remember {
        mutableStateOf(false)
    }

    var username by remember {
        mutableStateOf("")
    }

    var password by remember {
        mutableStateOf("")
    }

    var loginError by remember {
        mutableStateOf("")
    }

    var successDetails by remember {
        mutableStateOf("")
    }

    var faceBox by remember {
        mutableStateOf<FaceBoxFraction?>(null)
    }


    // ---------------------------------------------------------
    // STABILIZATION
    // ---------------------------------------------------------

    var pendingResult by remember {
        mutableStateOf<String?>(null)
    }

    var pendingCount by remember {
        mutableStateOf(0)
    }

    val requiredStableFrames = 5


    // ---------------------------------------------------------
    // FACE EMBEDDER
    // ---------------------------------------------------------

    val faceEmbedder =
        remember {
            FaceEmbedder()
        }


    // ---------------------------------------------------------
    // REFERENCE FACE A
    // ---------------------------------------------------------

    val classAEmbedding =
        remember {

            val bmp =
                loadBitmapFromAssets(
                    context,
                    "faces/classA.jpg"
                )

            faceEmbedder.getEmbedding(bmp)
        }


    // ---------------------------------------------------------
    // REFERENCE FACE B
    // ---------------------------------------------------------

    val classBEmbedding =
        remember {

            val bmp =
                loadBitmapFromAssets(
                    context,
                    "faces/classB.jpg"
                )

            faceEmbedder.getEmbedding(bmp)
        }


    // ---------------------------------------------------------
    // AUTHENTICATION THRESHOLD
    // ---------------------------------------------------------

    val threshold = 0.35f


    // ---------------------------------------------------------
    // CENTER REGION
    //
    // X: 20% - 85%
    // Y: 20% - 80%
    // ---------------------------------------------------------

    val centerMinX = 0.20f
    val centerMaxX = 0.85f

    val centerMinY = 0.20f
    val centerMaxY = 0.80f


    // =========================================================
    // REJECTED SCREEN
    // =========================================================

    if (showRejectedScreen) {

        Box(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(
                        Color(0xFFB71C1C)
                    ),
            contentAlignment =
                Alignment.Center
        ) {

            Column(
                horizontalAlignment =
                    Alignment.CenterHorizontally
            ) {

                Text(
                    text =
                        "Face Not Recognized",
                    color =
                        Color.White,
                    fontSize =
                        24.sp
                )

                Text(
                    text =
                        statusText,
                    color =
                        Color.White,
                    fontSize =
                        14.sp,
                    modifier =
                        Modifier.padding(
                            top = 8.dp
                        )
                )
            }
        }


        // =========================================================
        // LOGIN SCREEN
        // =========================================================

    } else if (showLoginScreen) {

        Box(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(
                        Color.White
                    )
                    .padding(24.dp),
            contentAlignment =
                Alignment.Center
        ) {

            Column(
                modifier =
                    Modifier.fillMaxWidth(),
                horizontalAlignment =
                    Alignment.CenterHorizontally
            ) {

                Text(
                    text =
                        "Face Authentication Successful",
                    fontSize =
                        22.sp
                )

                Spacer(
                    modifier =
                        Modifier.height(10.dp)
                )

                Text(
                    text =
                        "Please login to continue",
                    fontSize =
                        16.sp
                )

                Spacer(
                    modifier =
                        Modifier.height(24.dp)
                )


                // -------------------------------------------------
                // USERNAME
                // -------------------------------------------------

                OutlinedTextField(
                    value =
                        username,

                    onValueChange = {
                        username = it
                        loginError = ""
                    },

                    label = {
                        Text(
                            "Username"
                        )
                    },

                    singleLine = true,

                    modifier =
                        Modifier.fillMaxWidth()
                )


                Spacer(
                    modifier =
                        Modifier.height(12.dp)
                )


                // -------------------------------------------------
                // PASSWORD
                // -------------------------------------------------

                OutlinedTextField(
                    value =
                        password,

                    onValueChange = {
                        password = it
                        loginError = ""
                    },

                    label = {
                        Text(
                            "Password"
                        )
                    },

                    singleLine = true,

                    visualTransformation =
                        PasswordVisualTransformation(),

                    keyboardOptions =
                        KeyboardOptions(
                            keyboardType =
                                KeyboardType.Password
                        ),

                    modifier =
                        Modifier.fillMaxWidth()
                )


                Spacer(
                    modifier =
                        Modifier.height(20.dp)
                )


                // -------------------------------------------------
                // LOGIN BUTTON
                // -------------------------------------------------

                Button(
                    onClick = {

                        if (
                            username == "admin" &&
                            password == "1234"
                        ) {

                            loginError = ""

                            logEvent(
                                context,
                                "LOGIN_SUCCESS | user=$username"
                            )

                            showLoginScreen = false

                            loginSuccessful = true

                        } else {

                            loginError =
                                "Invalid username or password"

                            logEvent(
                                context,
                                "LOGIN_FAILED | user=$username"
                            )
                        }
                    },

                    modifier =
                        Modifier.fillMaxWidth()
                ) {

                    Text(
                        text = "LOGIN"
                    )
                }


                // -------------------------------------------------
                // LOGIN ERROR
                // -------------------------------------------------

                if (
                    loginError.isNotEmpty()
                ) {

                    Spacer(
                        modifier =
                            Modifier.height(12.dp)
                    )

                    Text(
                        text =
                            loginError,
                        color =
                            Color.Red,
                        fontSize =
                            14.sp
                    )
                }
            }
        }


        // =========================================================
        // LOGIN SUCCESS SCREEN
        // =========================================================

    } else if (loginSuccessful) {

        Box(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(
                        Color(0xFF1B5E20)
                    ),
            contentAlignment =
                Alignment.Center
        ) {

            Column(
                horizontalAlignment =
                    Alignment.CenterHorizontally
            ) {

                Icon(
                    imageVector =
                        Icons.Filled.CheckCircle,

                    contentDescription =
                        "Login Success",

                    tint =
                        Color.White,

                    modifier =
                        Modifier.padding(
                            bottom = 16.dp
                        )
                )

                Text(
                    text =
                        "Login Successful",

                    color =
                        Color.White,

                    fontSize =
                        26.sp
                )

                Spacer(
                    modifier =
                        Modifier.height(10.dp)
                )

                Text(
                    text =
                        "Welcome $username",

                    color =
                        Color.White,

                    fontSize =
                        18.sp
                )

                Spacer(
                    modifier =
                        Modifier.height(8.dp)
                )

                Text(
                    text =
                        successDetails,

                    color =
                        Color.White,

                    fontSize =
                        14.sp
                )
            }
        }


        // =========================================================
        // OLD SUCCESS SCREEN
        // =========================================================

    } else if (showSuccessScreen) {

        Box(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(
                        Color(0xFF1B5E20)
                    ),
            contentAlignment =
                Alignment.Center
        ) {

            Column(
                horizontalAlignment =
                    Alignment.CenterHorizontally
            ) {

                Icon(
                    imageVector =
                        Icons.Filled.CheckCircle,

                    contentDescription =
                        "Success",

                    tint =
                        Color.White,

                    modifier =
                        Modifier.padding(
                            bottom = 16.dp
                        )
                )

                Text(
                    text =
                        "Authentication Successful",

                    color =
                        Color.White,

                    fontSize =
                        24.sp
                )

                Text(
                    text =
                        successDetails,

                    color =
                        Color.White,

                    fontSize =
                        14.sp,

                    modifier =
                        Modifier.padding(
                            top = 8.dp
                        )
                )
            }
        }


        // =========================================================
        // CAMERA SCREEN
        // =========================================================

    } else {

        Box(
            modifier =
                Modifier.fillMaxSize()
        ) {

            AndroidView(
                modifier =
                    Modifier.fillMaxSize(),

                factory = { ctx ->

                    val previewView =
                        PreviewView(ctx)

                    val cameraProviderFuture =
                        ProcessCameraProvider.getInstance(
                            ctx
                        )


                    cameraProviderFuture.addListener({

                        val cameraProvider =
                            cameraProviderFuture.get()


                        // -------------------------------------------------
                        // CAMERA PREVIEW
                        // -------------------------------------------------

                        val preview =
                            Preview.Builder()
                                .build()
                                .also {

                                    it.setSurfaceProvider(
                                        previewView.surfaceProvider
                                    )
                                }


                        // -------------------------------------------------
                        // FACE DETECTOR
                        // -------------------------------------------------

                        val faceDetectorOptions =
                            FaceDetectorOptions.Builder()
                                .setPerformanceMode(
                                    FaceDetectorOptions
                                        .PERFORMANCE_MODE_FAST
                                )
                                .build()


                        val faceDetector =
                            FaceDetection.getClient(
                                faceDetectorOptions
                            )


                        // -------------------------------------------------
                        // ANALYSIS EXECUTOR
                        // -------------------------------------------------

                        val analysisExecutor =
                            Executors
                                .newSingleThreadExecutor()


                        // -------------------------------------------------
                        // IMAGE ANALYSIS
                        // -------------------------------------------------

                        val imageAnalysis =
                            ImageAnalysis.Builder()
                                .setBackpressureStrategy(
                                    ImageAnalysis
                                        .STRATEGY_KEEP_ONLY_LATEST
                                )
                                .build()


                        imageAnalysis.setAnalyzer(
                            analysisExecutor
                        ) { imageProxy: ImageProxy ->

                            val mediaImage =
                                imageProxy.image


                            if (mediaImage != null) {

                                val rotation =
                                    imageProxy
                                        .imageInfo
                                        .rotationDegrees


                                // -------------------------------------------------
                                // IMAGE DIMENSIONS
                                // -------------------------------------------------

                                val imgWidth: Int
                                val imgHeight: Int


                                if (
                                    rotation == 90 ||
                                    rotation == 270
                                ) {

                                    imgWidth =
                                        imageProxy.height

                                    imgHeight =
                                        imageProxy.width

                                } else {

                                    imgWidth =
                                        imageProxy.width

                                    imgHeight =
                                        imageProxy.height
                                }


                                val inputImage =
                                    InputImage.fromMediaImage(
                                        mediaImage,
                                        rotation
                                    )


                                faceDetector
                                    .process(inputImage)

                                    .addOnSuccessListener { faces ->

                                        // -------------------------------------------------
                                        // FACE FOUND
                                        // -------------------------------------------------

                                        if (faces.isNotEmpty()) {

                                            try {

                                                val face =
                                                    faces[0]

                                                val box =
                                                    face.boundingBox


                                                // -------------------------------------------------
                                                // FACE BOX
                                                // -------------------------------------------------

                                                faceBox =
                                                    FaceBoxFraction(

                                                        left =
                                                            box.left
                                                                .toFloat()
                                                                .coerceIn(
                                                                    0f,
                                                                    imgWidth.toFloat()
                                                                ) /
                                                                    imgWidth,

                                                        top =
                                                            box.top
                                                                .toFloat()
                                                                .coerceIn(
                                                                    0f,
                                                                    imgHeight.toFloat()
                                                                ) /
                                                                    imgHeight,

                                                        right =
                                                            box.right
                                                                .toFloat()
                                                                .coerceIn(
                                                                    0f,
                                                                    imgWidth.toFloat()
                                                                ) /
                                                                    imgWidth,

                                                        bottom =
                                                            box.bottom
                                                                .toFloat()
                                                                .coerceIn(
                                                                    0f,
                                                                    imgHeight.toFloat()
                                                                ) /
                                                                    imgHeight
                                                    )


                                                // -------------------------------------------------
                                                // FACE CENTER
                                                // -------------------------------------------------

                                                val faceCenterX =
                                                    (
                                                            box.left +
                                                                    box.right
                                                            ) / 2f /
                                                            imgWidth


                                                val faceCenterY =
                                                    (
                                                            box.top +
                                                                    box.bottom
                                                            ) / 2f /
                                                            imgHeight


                                                // -------------------------------------------------
                                                // CENTER CHECK
                                                // -------------------------------------------------

                                                val isFaceCentered =
                                                    faceCenterX in
                                                            centerMinX..centerMaxX &&
                                                            faceCenterY in
                                                            centerMinY..centerMaxY


                                                // -------------------------------------------------
                                                // CREATE BITMAP
                                                // -------------------------------------------------

                                                val fullBitmap =
                                                    imageProxy.toBitmap()


                                                val croppedFace =
                                                    faceEmbedder.cropFace(
                                                        fullBitmap,
                                                        box
                                                    )


                                                val liveEmbedding =
                                                    faceEmbedder.getEmbedding(
                                                        croppedFace
                                                    )


                                                // -------------------------------------------------
                                                // SIMILARITY
                                                // -------------------------------------------------

                                                val simA =
                                                    faceEmbedder.cosineSimilarity(
                                                        liveEmbedding,
                                                        classAEmbedding
                                                    )


                                                val simB =
                                                    faceEmbedder.cosineSimilarity(
                                                        liveEmbedding,
                                                        classBEmbedding
                                                    )


                                                val timestamp =
                                                    SimpleDateFormat(
                                                        "yyyy-MM-dd HH:mm:ss",
                                                        Locale.getDefault()
                                                    ).format(
                                                        Date()
                                                    )


                                                // -------------------------------------------------
                                                // AUTHENTICATION DECISION
                                                // -------------------------------------------------

                                                val currentResult =
                                                    when {

                                                        !isFaceCentered ->
                                                            "NOT_CENTERED"

                                                        simA >= threshold ->
                                                            "A"

                                                        simB >= threshold ->
                                                            "B"

                                                        else ->
                                                            "NONE"
                                                    }


                                                // -------------------------------------------------
                                                // STABILIZATION
                                                // -------------------------------------------------

                                                if (
                                                    currentResult ==
                                                    pendingResult
                                                ) {

                                                    pendingCount++

                                                } else {

                                                    pendingResult =
                                                        currentResult

                                                    pendingCount =
                                                        1
                                                }


                                                // -------------------------------------------------
                                                // STATUS
                                                // -------------------------------------------------

                                                statusText =
                                                    when {

                                                        !isFaceCentered ->
                                                            "Please move your face to the center"

                                                        else ->
                                                            "Scanning... " +
                                                                    "simA=${"%.2f".format(simA)} " +
                                                                    "simB=${"%.2f".format(simB)}"
                                                    }


                                                // -------------------------------------------------
                                                // AFTER 5 STABLE FRAMES
                                                // -------------------------------------------------

                                                if (
                                                    pendingCount >=
                                                    requiredStableFrames
                                                ) {

                                                    when (
                                                        currentResult
                                                    ) {

                                                        // -----------------------------------------
                                                        // NOT CENTERED
                                                        // -----------------------------------------

                                                        "NOT_CENTERED" -> {

                                                            statusText =
                                                                "Please move your face to the center"
                                                        }


                                                        // -----------------------------------------
                                                        // CLASS A
                                                        // -----------------------------------------

                                                        "A" -> {

                                                            val details =
                                                                "$timestamp | conf=${"%.2f".format(simA)}"


                                                            successDetails =
                                                                details


                                                            logEvent(
                                                                context,
                                                                "AUTHENTICATION_SUCCESS | $details"
                                                            )


                                                            // IMPORTANT:
                                                            // Go to LOGIN screen
                                                            showLoginScreen =
                                                                true
                                                        }


                                                        // -----------------------------------------
                                                        // CLASS B
                                                        // -----------------------------------------

                                                        "B" -> {

                                                            val details =
                                                                "$timestamp | conf=${"%.2f".format(simB)}"


                                                            statusText =
                                                                "Class B detected\n$details"


                                                            logEvent(
                                                                context,
                                                                "CLASS_B_DETECTED | $details"
                                                            )


                                                            showRejectedScreen =
                                                                true
                                                        }


                                                        // -----------------------------------------
                                                        // UNKNOWN FACE
                                                        // -----------------------------------------

                                                        else -> {

                                                            statusText =
                                                                "Face not recognized\n" +
                                                                        "simA=${"%.2f".format(simA)} " +
                                                                        "simB=${"%.2f".format(simB)}"


                                                            showRejectedScreen =
                                                                true
                                                        }
                                                    }
                                                }


                                            } catch (
                                                e: Exception
                                            ) {

                                                statusText =
                                                    "Processing..."
                                            }


                                        } else {

                                            // -------------------------------------------------
                                            // NO FACE
                                            // -------------------------------------------------

                                            faceBox =
                                                null

                                            pendingResult =
                                                null

                                            pendingCount =
                                                0

                                            statusText =
                                                "No face detected"
                                        }
                                    }

                                    .addOnCompleteListener {

                                        imageProxy.close()
                                    }


                            } else {

                                imageProxy.close()
                            }
                        }


                        // -------------------------------------------------
                        // CAMERA SELECTOR
                        // -------------------------------------------------

                        val cameraSelector =
                            CameraSelector.DEFAULT_BACK_CAMERA


                        // -------------------------------------------------
                        // START CAMERA
                        // -------------------------------------------------

                        cameraProvider.unbindAll()

                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            cameraSelector,
                            preview,
                            imageAnalysis
                        )

                    }, ContextCompat.getMainExecutor(ctx))


                    previewView
                }
            )


            // ---------------------------------------------------------
            // GREEN FACE BOX
            // ---------------------------------------------------------

            Canvas(
                modifier =
                    Modifier.fillMaxSize()
            ) {

                faceBox?.let { fb ->

                    val left =
                        fb.left * size.width

                    val top =
                        fb.top * size.height

                    val right =
                        fb.right * size.width

                    val bottom =
                        fb.bottom * size.height


                    drawRect(

                        color =
                            Color.Green,

                        topLeft =
                            Offset(
                                left,
                                top
                            ),

                        size =
                            Size(
                                right - left,
                                bottom - top
                            ),

                        style =
                            Stroke(
                                width = 6f
                            )
                    )
                }
            }


            // ---------------------------------------------------------
            // STATUS TEXT
            // ---------------------------------------------------------

            Text(

                text =
                    statusText,

                modifier =
                    Modifier
                        .align(
                            Alignment.TopCenter
                        )
                        .padding(
                            top = 40.dp
                        )
            )
        }
    }
}


// -------------------------------------------------------------
// LOAD IMAGE FROM ASSETS
// -------------------------------------------------------------

fun loadBitmapFromAssets(
    context: Context,
    path: String
): Bitmap {

    val inputStream =
        context.assets.open(path)

    return BitmapFactory
        .decodeStream(inputStream)
        ?: throw IllegalStateException(
            "Could not load image: $path"
        )
}