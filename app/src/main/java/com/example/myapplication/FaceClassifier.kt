package com.example.myapplication

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

data class ClassificationResult(
    val classIndex: Int,
    val className: String,
    val confidence: Float,
    val probabilities: FloatArray,
    val inferenceTimeMs: Long
)

class FaceClassifier(context: Context) {

    private val interpreter: Interpreter
    private val inputShape: IntArray
    private val outputSize: Int

    init {
        val modelFile = try {
            FileUtil.loadMappedFile(context, "face_classifier_v1.tflite")
        } catch (e: Exception) {
            FileUtil.loadMappedFile(context, "face_classifier.tflite")
        }
        val options = Interpreter.Options()
        interpreter = Interpreter(modelFile, options)

        inputShape = interpreter.getInputTensor(0).shape()
        outputSize = interpreter.getOutputTensor(0).shape().lastOrNull() ?: 2
        Log.i("FaceClassifier", "Loaded face_classifier_v1 with input shape: ${inputShape.contentToString()}, output size: $outputSize")
    }

    /**
     * Classifies the face bitmap and returns detailed stats (timing, probabilities, class).
     */
    fun classifyWithStats(faceBitmap: Bitmap): ClassificationResult {
        val startTime = System.currentTimeMillis()

        val outputBuffer = ByteBuffer.allocateDirect(outputSize * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        // Check if model expects 4D image input [1, H, W, C] or 2D embedding input [1, D]
        if (inputShape.size == 4) {
            val inputHeight = inputShape[1]
            val inputWidth = inputShape[2]

            val imageProcessor = ImageProcessor.Builder()
                .add(ResizeOp(inputHeight, inputWidth, ResizeOp.ResizeMethod.BILINEAR))
                .add(NormalizeOp(0f, 255f)) // Normalize to [0, 1]
                .build()

            var tensorImage = TensorImage(interpreter.getInputTensor(0).dataType())
            tensorImage.load(faceBitmap)
            tensorImage = imageProcessor.process(tensorImage)

            interpreter.run(tensorImage.buffer, outputBuffer)
        } else {
            // Model expects feature vector (e.g. 512-dim embedding)
            val embeddingDim = inputShape.lastOrNull() ?: 512
            val inputBuffer = ByteBuffer.allocateDirect(embeddingDim * 4).apply {
                order(ByteOrder.nativeOrder())
            }

            val resized = Bitmap.createScaledBitmap(faceBitmap, 16, 32, true) // 16x32 = 512
            val pixels = IntArray(16 * 32)
            resized.getPixels(pixels, 0, 16, 0, 0, 16, 32)

            var normSum = 0f
            val rawVals = FloatArray(embeddingDim)
            for (i in 0 until embeddingDim) {
                val p = pixels.getOrElse(i) { 0 }
                val r = (p shr 16 and 0xFF) / 255.0f
                val g = (p shr 8 and 0xFF) / 255.0f
                val b = (p and 0xFF) / 255.0f
                val gray = 0.299f * r + 0.587f * g + 0.114f * b
                rawVals[i] = gray - 0.5f
                normSum += rawVals[i] * rawVals[i]
            }
            val l2Norm = sqrt(normSum.toDouble()).toFloat().coerceAtLeast(1e-6f)
            for (i in 0 until embeddingDim) {
                inputBuffer.putFloat(rawVals[i] / l2Norm)
            }
            inputBuffer.rewind()

            interpreter.run(inputBuffer, outputBuffer)
        }

        outputBuffer.rewind()
        val rawOutputs = FloatArray(outputSize)
        outputBuffer.asFloatBuffer().get(rawOutputs)

        // Apply softmax if raw logits are returned
        val probabilities = applySoftmax(rawOutputs)

        var maxIdx = 0
        var maxVal = probabilities[0]
        for (i in 1 until outputSize) {
            if (probabilities[i] > maxVal) {
                maxVal = probabilities[i]
                maxIdx = i
            }
        }

        val inferenceTimeMs = System.currentTimeMillis() - startTime
        val className = if (maxIdx == 0) "Class A" else "Class B"

        return ClassificationResult(
            classIndex = maxIdx,
            className = className,
            confidence = maxVal,
            probabilities = probabilities,
            inferenceTimeMs = inferenceTimeMs
        )
    }

    private fun applySoftmax(logits: FloatArray): FloatArray {
        // If already normalized probabilities, return as is
        val sum = logits.sum()
        val allPositive = logits.all { it >= 0f }
        if (allPositive && sum in 0.98f..1.02f) {
            return logits
        }

        // Apply numerically stable softmax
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
        interpreter.close()
    }

    fun cropFace(fullBitmap: Bitmap, boundingBox: android.graphics.Rect): Bitmap {
        val left = boundingBox.left.coerceIn(0, fullBitmap.width)
        val top = boundingBox.top.coerceIn(0, fullBitmap.height)
        val right = boundingBox.right.coerceIn(0, fullBitmap.width)
        val bottom = boundingBox.bottom.coerceIn(0, fullBitmap.height)
        val width = (right - left).coerceAtLeast(1)
        val height = (bottom - top).coerceAtLeast(1)
        return Bitmap.createBitmap(fullBitmap, left, top, width, height)
    }
}