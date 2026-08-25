package com.example.myapplication

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.nio.ByteBuffer

class FaceClassifier(context: Context) {

    private val interpreter: Interpreter
    private val inputSize = 224 // Assuming 224x224 for a standard Keras model
    private val outputSize = 2  // Class A and Class B

    init {
        val model = FileUtil.loadMappedFile(context, "face_classifier.tflite")
        val options = Interpreter.Options()
        interpreter = Interpreter(model, options)
    }

    /**
     * Classifies the face bitmap.
     * Returns a pair of (ClassIndex, Confidence)
     * Class 0: Class A
     * Class 1: Class B
     */
    fun classify(faceBitmap: Bitmap): Pair<Int, Float> {
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(inputSize, inputSize, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f)) // Normalize to [0, 1]
            .build()

        var tensorImage = TensorImage(interpreter.getInputTensor(0).dataType())
        tensorImage.load(faceBitmap)
        tensorImage = imageProcessor.process(tensorImage)

        val outputBuffer = ByteBuffer.allocateDirect(outputSize * 4)
        outputBuffer.order(java.nio.ByteOrder.nativeOrder())

        interpreter.run(tensorImage.buffer, outputBuffer)

        outputBuffer.rewind()
        val probabilities = FloatArray(outputSize)
        outputBuffer.asFloatBuffer().get(probabilities)

        var maxIdx = 0
        var maxVal = probabilities[0]
        for (i in 1 until outputSize) {
            if (probabilities[i] > maxVal) {
                maxVal = probabilities[i]
                maxIdx = i
            }
        }

        return Pair(maxIdx, maxVal)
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