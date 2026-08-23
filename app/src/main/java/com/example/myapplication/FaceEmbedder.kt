package com.example.myapplication

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.sqrt

class FaceEmbedder {

    private val gridSize = 8 // 8x8 grid = 64 regions

    fun getEmbedding(faceBitmap: Bitmap): FloatArray {
        val size = 64
        val resized = Bitmap.createScaledBitmap(faceBitmap, size, size, true)
        val blockSize = size / gridSize

        val values = FloatArray(gridSize * gridSize)
        var index = 0

        for (gy in 0 until gridSize) {
            for (gx in 0 until gridSize) {
                var sum = 0f
                var count = 0
                for (y in gy * blockSize until (gy + 1) * blockSize) {
                    for (x in gx * blockSize until (gx + 1) * blockSize) {
                        val pixel = resized.getPixel(x, y)
                        val r = (pixel shr 16) and 0xFF
                        val g = (pixel shr 8) and 0xFF
                        val b = pixel and 0xFF
                        sum += (r + g + b) / 3f
                        count++
                    }
                }
                values[index++] = sum / count
            }
        }
        return normalize(values)
    }

    private fun normalize(vector: FloatArray): FloatArray {
        val mean = vector.average().toFloat()
        val centered = FloatArray(vector.size) { i -> vector[i] - mean }
        var sum = 0f
        for (v in centered) sum += v * v
        val norm = sqrt(sum)
        if (norm == 0f) return centered
        return FloatArray(centered.size) { i -> centered[i] / norm }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot
    }

    fun cropFace(fullBitmap: Bitmap, boundingBox: Rect): Bitmap {
        val left = boundingBox.left.coerceIn(0, fullBitmap.width)
        val top = boundingBox.top.coerceIn(0, fullBitmap.height)
        val right = boundingBox.right.coerceIn(0, fullBitmap.width)
        val bottom = boundingBox.bottom.coerceIn(0, fullBitmap.height)
        val width = (right - left).coerceAtLeast(1)
        val height = (bottom - top).coerceAtLeast(1)
        return Bitmap.createBitmap(fullBitmap, left, top, width, height)
    }
}