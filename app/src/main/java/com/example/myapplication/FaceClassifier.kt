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

data class ClassificationResult(
    val classIndex: Int,          // 0 = Class A, 1 = Class B, -1 = Not Recognized
    val className: String,        // "Class A", "Class B", "Not Recognized"
    val confidence: Float,
    val probabilities: FloatArray, // [P(ClassA), P(ClassB), P(Unknown)]
    val isRecognized: Boolean,
    val inferenceTimeMs: Long
)

class FaceClassifier(context: Context) {

    private val classifierInterpreter: Interpreter
    private val inputShape: IntArray
    private val outputSize: Int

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
        outputSize = classifierInterpreter.getOutputTensor(0).shape().lastOrNull() ?: 3
        Log.i("FaceClassifier", "Loaded 3-class Open-Set model with input shape: ${inputShape.contentToString()}, output size: $outputSize")
    }

    /**
     * Classifies the face bitmap and returns detailed stats (timing, 3-class probabilities).
     */
    fun classifyWithStats(faceBitmap: Bitmap): ClassificationResult {
        val startTime = System.currentTimeMillis()

        val outputBuffer = ByteBuffer.allocateDirect(outputSize * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        val inputHeight = inputShape.getOrElse(1) { 224 }
        val inputWidth = inputShape.getOrElse(2) { 224 }

        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(inputHeight, inputWidth, ResizeOp.ResizeMethod.BILINEAR))
            .build()

        var tensorImage = TensorImage(classifierInterpreter.getInputTensor(0).dataType())
        tensorImage.load(faceBitmap)
        tensorImage = imageProcessor.process(tensorImage)

        classifierInterpreter.run(tensorImage.buffer, outputBuffer)

        outputBuffer.rewind()
        val rawOutputs = FloatArray(outputSize)
        outputBuffer.asFloatBuffer().get(rawOutputs)

        val probabilities = applySoftmax(rawOutputs)
        val probA = probabilities.getOrElse(0) { 0f }
        val probB = probabilities.getOrElse(1) { 0f }
        val probUnknown = probabilities.getOrElse(2) { 0f }

        // 3-Class Open-Set Decision Logic:
        // Index 0: Class A (Authorized)
        // Index 1: Class B (Target)
        // Index 2: Unknown Person / Not Recognized
        val CONFIDENCE_THRESHOLD = 0.70f

        val isRecognized: Boolean
        val classIndex: Int
        val className: String
        val confidence: Float

        if (probA >= CONFIDENCE_THRESHOLD && probA > probB && probA > probUnknown) {
            isRecognized = true
            classIndex = 0
            className = "Class A"
            confidence = probA
        } else if (probB >= CONFIDENCE_THRESHOLD && probB > probA && probB > probUnknown) {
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

        Log.d("FaceClassifier", "Prediction: $className | P(A)=%.3f, P(B)=%.3f, P(Unknown)=%.3f | recognized=$isRecognized".format(probA, probB, probUnknown))

        return ClassificationResult(
            classIndex = classIndex,
            className = className,
            confidence = confidence,
            probabilities = probabilities,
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