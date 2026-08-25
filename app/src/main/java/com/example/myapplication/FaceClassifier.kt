package com.example.myapplication

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

data class ClassificationResult(
    val classIndex: Int,          // 0 = Class A, 1 = Class B, -1 = Not Recognized
    val className: String,        // "Class A", "Class B", "Not Recognized"
    val confidence: Float,
    val probabilities: FloatArray, // [P(ClassA), P(ClassB), P(Unknown)]
    val similarityA: Float,
    val similarityB: Float,
    val isRecognized: Boolean,
    val inferenceTimeMs: Long
)

class FaceClassifier(context: Context) {

    private val classifierInterpreter: Interpreter
    private val inputShape: IntArray
    private val probOutputIndex: Int
    private val embOutputIndex: Int

    // 128-dimensional normalized reference templates
    private val templateA = floatArrayOf(
        -0.055678f, -0.032714f, -0.003054f, -0.046038f, -0.003499f, -0.023042f, 0.191303f, 0.161097f, -0.047798f, 0.014832f, 0.002828f, 0.114006f, 0.154627f, -0.012053f, 0.200928f, -0.011193f, 0.020411f, -0.005102f, 0.020499f, 0.091610f, 0.159844f, -0.030029f, 0.028451f, 0.017547f, 0.000670f, -0.025210f, 0.188148f, 0.029488f, -0.020661f, -0.005110f, -0.035982f, 0.025661f, -0.047160f, -0.018438f, -0.010411f, -0.000613f, 0.146742f, -0.041117f, -0.006607f, 0.045697f, -0.005944f, -0.029665f, -0.052356f, -0.032013f, -0.069702f, 0.108142f, -0.005444f, 0.012147f, -0.000081f, 0.116013f, 0.180224f, 0.161125f, -0.005984f, 0.160373f, 0.104425f, -0.014861f, -0.066838f, -0.013618f, 0.067757f, 0.126086f, -0.026155f, 0.103009f, 0.238514f, 0.026649f, 0.036210f, -0.002748f, -0.017931f, -0.043740f, 0.227577f, -0.046984f, 0.000423f, -0.025684f, -0.013200f, -0.046741f, -0.043573f, -0.003675f, -0.026304f, 0.122320f, -0.014503f, -0.047933f, -0.070374f, 0.165905f, 0.087857f, 0.135734f, 0.219438f, -0.002468f, -0.077714f, 0.184311f, 0.055713f, -0.002982f, 0.050347f, -0.053043f, 0.171037f, 0.064276f, 0.133836f, 0.036001f, 0.265768f, 0.010028f, 0.138240f, -0.014660f, -0.038021f, -0.015000f, 0.000072f, 0.043244f, -0.025580f, -0.043379f, -0.030440f, 0.129167f, 0.107199f, 0.000506f, 0.045787f, -0.003836f, 0.063683f, 0.167262f, -0.064984f, -0.050630f, 0.127105f, -0.043817f, 0.129770f, -0.044612f, -0.058365f, 0.092256f, 0.026396f, -0.062536f, -0.000259f, -0.029062f, 0.082957f, 0.079626f
    )

    private val templateB = floatArrayOf(
        0.121595f, -0.035410f, -0.002695f, -0.040750f, 0.071293f, 0.025078f, -0.033773f, 0.079835f, -0.041657f, -0.028279f, -0.041809f, 0.189784f, -0.004747f, 0.183215f, 0.029929f, -0.032119f, -0.049542f, 0.035386f, 0.153154f, -0.032123f, 0.007826f, 0.051802f, -0.028956f, -0.046039f, 0.000591f, -0.021204f, 0.121776f, -0.038525f, 0.073176f, -0.074564f, -0.035333f, 0.195778f, 0.014841f, -0.017512f, -0.009187f, -0.000541f, -0.064746f, 0.166455f, 0.044596f, 0.197121f, 0.090194f, 0.182908f, -0.050312f, 0.002549f, 0.008863f, -0.006369f, -0.004804f, 0.098833f, -0.000072f, -0.033868f, -0.021064f, -0.042702f, 0.245899f, 0.044813f, 0.020149f, 0.152646f, 0.024865f, 0.060761f, -0.017545f, 0.117231f, -0.023081f, 0.063744f, 0.001644f, -0.007097f, 0.006127f, -0.002425f, 0.002081f, 0.132166f, -0.002549f, -0.041460f, 0.000373f, -0.019589f, 0.201113f, 0.109888f, -0.037747f, -0.003243f, -0.023212f, -0.046467f, -0.041861f, 0.161467f, 0.126462f, 0.124187f, -0.049874f, -0.042182f, 0.023543f, -0.002178f, 0.109774f, -0.045702f, 0.250341f, -0.002632f, 0.182232f, 0.080745f, -0.004401f, -0.058956f, -0.042581f, 0.183434f, 0.050153f, 0.093602f, 0.175896f, -0.012937f, -0.028822f, -0.013237f, 0.000063f, -0.040424f, -0.042815f, -0.039846f, -0.041950f, -0.047056f, -0.041431f, 0.000447f, -0.053654f, -0.003385f, 0.217902f, -0.022839f, 0.187120f, 0.100952f, -0.048335f, 0.089255f, 0.047827f, -0.037569f, 0.067047f, -0.068553f, 0.178060f, 0.120552f, -0.000228f, -0.048660f, -0.035317f, 0.181565f
    )

    init {
        val modelFile = try {
            FileUtil.loadMappedFile(context, "face_classifier.tflite")
        } catch (e: Exception) {
            FileUtil.loadMappedFile(context, "face_classifier_v1.tflite")
        }
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        classifierInterpreter = Interpreter(modelFile, options)

        inputShape = classifierInterpreter.getInputTensor(0).shape()
        val numOutputs = classifierInterpreter.outputTensorCount
        var pIdx = 0
        var eIdx = 1
        for (i in 0 until numOutputs) {
            val shape = classifierInterpreter.getOutputTensor(i).shape()
            if (shape.lastOrNull() == 3) {
                pIdx = i
            } else if (shape.lastOrNull() == 128) {
                eIdx = i
            }
        }
        probOutputIndex = pIdx
        embOutputIndex = eIdx
        Log.i("FaceClassifier", "Loaded Dual-Output model with input shape: ${inputShape.contentToString()}, probOutputIdx=$probOutputIndex, embOutputIdx=$embOutputIndex")
    }

    /**
     * Classifies the face bitmap using dual verification (3-class softmax + 128-d deep template cosine similarity).
     */
    fun classifyWithStats(faceBitmap: Bitmap): ClassificationResult {
        val startTime = System.currentTimeMillis()

        val inputHeight = inputShape.getOrElse(1) { 224 }
        val inputWidth = inputShape.getOrElse(2) { 224 }

        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(inputHeight, inputWidth, ResizeOp.ResizeMethod.BILINEAR))
            .build()

        var tensorImage = TensorImage(classifierInterpreter.getInputTensor(0).dataType())
        tensorImage.load(faceBitmap)
        tensorImage = imageProcessor.process(tensorImage)

        val probBuffer = ByteBuffer.allocateDirect(3 * 4).apply { order(ByteOrder.nativeOrder()) }
        val embBuffer = ByteBuffer.allocateDirect(128 * 4).apply { order(ByteOrder.nativeOrder()) }

        val outputsMap = mutableMapOf<Int, Any>(
            probOutputIndex to probBuffer,
            embOutputIndex to embBuffer
        )

        classifierInterpreter.runForMultipleInputsOutputs(arrayOf(tensorImage.buffer), outputsMap)

        probBuffer.rewind()
        val rawProbs = FloatArray(3)
        probBuffer.asFloatBuffer().get(rawProbs)
        val probabilities = applySoftmax(rawProbs)

        val probA = probabilities.getOrElse(0) { 0f }
        val probB = probabilities.getOrElse(1) { 0f }
        val probUnknown = probabilities.getOrElse(2) { 0f }

        embBuffer.rewind()
        val rawEmb = FloatArray(128)
        embBuffer.asFloatBuffer().get(rawEmb)

        // L2 Normalize Embedding
        var sumSq = 0f
        for (v in rawEmb) {
            sumSq += v * v
        }
        val norm = sqrt(sumSq.toDouble()).toFloat().coerceAtLeast(1e-6f)
        val normEmb = FloatArray(128) { i -> rawEmb[i] / norm }

        // Compute Cosine Similarity with Template A and Template B
        var simA = 0f
        var simB = 0f
        for (i in 0 until 128) {
            simA += normEmb[i] * templateA[i]
            simB += normEmb[i] * templateB[i]
        }

        // Dual-Verification Decision Logic:
        // Requires BOTH probability >= 0.70 AND deep template cosine similarity >= 0.70
        val SIM_THRESHOLD = 0.70f
        val CONF_THRESHOLD = 0.70f

        val isRecognized: Boolean
        val classIndex: Int
        val className: String
        val confidence: Float

        if (probA >= CONF_THRESHOLD && simA >= SIM_THRESHOLD && simA > simB + 0.10f) {
            isRecognized = true
            classIndex = 0
            className = "Class A"
            confidence = probA
        } else if (probB >= CONF_THRESHOLD && simB >= SIM_THRESHOLD && simB > simA + 0.10f) {
            isRecognized = true
            classIndex = 1
            className = "Class B"
            confidence = probB
        } else {
            isRecognized = false
            classIndex = -1
            className = "Not Recognized"
            confidence = maxOf(probUnknown, maxOf(probA, probB))
        }

        val inferenceTimeMs = System.currentTimeMillis() - startTime

        Log.d("FaceClassifier", "Prediction: $className | P(A)=%.3f, P(B)=%.3f, P(U)=%.3f | simA=%.3f, simB=%.3f | recognized=$isRecognized".format(probA, probB, probUnknown, simA, simB))

        return ClassificationResult(
            classIndex = classIndex,
            className = className,
            confidence = confidence,
            probabilities = probabilities,
            similarityA = simA,
            similarityB = simB,
            isRecognized = isRecognized,
            inferenceTimeMs = inferenceTimeMs
        )
    }

    private fun applySoftmax(logits: FloatArray): FloatArray {
        val sum = logits.sum()
        val allPositive = logits.all { it >= 0f }
        if (allPositive && sum in 0.98f..1.02f) {
            return logits
        }

        val max = logits.maxOrNull() ?: 0f
        val exps = logits.map { exp((it - max).toDouble()).toFloat() }
        val expSum = exps.sum().coerceAtLeast(1e-7f)
        return exps.map { it / expSum }.toFloatArray()
    }

    fun classify(faceBitmap: Bitmap): Pair<Int, Float> {
        val result = classifyWithStats(faceBitmap)
        return Pair(result.classIndex, result.confidence)
    }

    fun close() {
        classifierInterpreter.close()
    }

    /**
     * Crops face with 15% margin padding to preserve head and forehead context.
     */
    fun cropFace(fullBitmap: Bitmap, boundingBox: android.graphics.Rect): Bitmap {
        val padX = (boundingBox.width() * 0.15f).toInt()
        val padY = (boundingBox.height() * 0.15f).toInt()
        val left = (boundingBox.left - padX).coerceIn(0, fullBitmap.width - 1)
        val top = (boundingBox.top - padY).coerceIn(0, fullBitmap.height - 1)
        val right = (boundingBox.right + padX).coerceIn(left + 1, fullBitmap.width)
        val bottom = (boundingBox.bottom + padY).coerceIn(top + 1, fullBitmap.height)
        val width = (right - left).coerceAtLeast(1)
        val height = (bottom - top).coerceAtLeast(1)
        return Bitmap.createBitmap(fullBitmap, left, top, width, height)
    }
}