package com.boxdim.ai

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.max

/**
 * Interactive native OpenGL ES 2.0 3D renderer displaying the ACTUAL reconstructed
 * 8-vertex, 6-face, 12-edge cuboid from Session 6 Spatial DSNT + Phase 1 Geometry.
 * Supports touch rotation, pinch-to-zoom, view reset, and Solid / Wireframe modes.
 */
class CuboidGLSurfaceView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    private val renderer = CuboidRenderer()
    private var prevX = 0f
    private var prevY = 0f
    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            renderer.zoom = (renderer.zoom / detector.scaleFactor).coerceIn(0.8f, 5.0f)
            requestRender()
            return true
        }
    })

    init {
        setEGLContextClientVersion(2)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun setReconstructedVertices(vertices3dMeters: Array<FloatArray>) {
        queueEvent {
            renderer.updateVertices(vertices3dMeters)
            requestRender()
        }
        requestRender()
    }

    fun setWireframeOnly(wireframeOnly: Boolean) {
        renderer.wireframeOnly = wireframeOnly
        requestRender()
    }

    fun setLightTheme(lightTheme: Boolean) {
        renderer.lightTheme = lightTheme
        requestRender()
    }

    fun resetCamera() {
        renderer.rotX = 22f
        renderer.rotY = -34f
        renderer.zoom = 2.2f
        requestRender()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        parent?.requestDisallowInterceptTouchEvent(true)
        scaleDetector.onTouchEvent(event)
        if (!scaleDetector.isInProgress) {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    prevX = event.x
                    prevY = event.y
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.x - prevX
                    val dy = event.y - prevY
                    renderer.rotY += dx * 0.45f
                    renderer.rotX = (renderer.rotX + dy * 0.45f).coerceIn(-85f, 85f)
                    prevX = event.x
                    prevY = event.y
                    requestRender()
                }
            }
        }
        return true
    }

    private class CuboidRenderer : Renderer {
        @Volatile var rotX = 22f
        @Volatile var rotY = -34f
        @Volatile var zoom = 2.2f
        @Volatile var wireframeOnly = false
        @Volatile var lightTheme = false

        private var program = 0
        private var posHandle = 0
        private var mvpHandle = 0
        private var colorHandle = 0

        private var vertexBuf: FloatBuffer? = null
        private var faceIdxBuf: ShortBuffer
        private var edgeIdxBuf: ShortBuffer

        private val projMat = FloatArray(16)
        private val viewMat = FloatArray(16)
        private val modelMat = FloatArray(16)
        private val mvpMat = FloatArray(16)
        private val tmpMat = FloatArray(16)

        // 6 faces (12 triangles) preserving Objectron corner topology 0..7
        private val faceIndices = shortArrayOf(
            0, 1, 3, 0, 3, 2, // face A
            4, 6, 7, 4, 7, 5, // face B
            0, 4, 5, 0, 5, 1, // face C
            2, 3, 7, 2, 7, 6, // face D
            0, 2, 6, 0, 6, 4, // face E
            1, 5, 7, 1, 7, 3  // face F
        )
        // 12 cuboid edges
        private val edgeIndices = shortArrayOf(
            0, 1, 1, 3, 3, 2, 2, 0,
            4, 5, 5, 7, 7, 6, 6, 4,
            0, 4, 1, 5, 2, 6, 3, 7
        )

        init {
            faceIdxBuf = ByteBuffer.allocateDirect(faceIndices.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer().apply {
                put(faceIndices); position(0)
            }
            edgeIdxBuf = ByteBuffer.allocateDirect(edgeIndices.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer().apply {
                put(edgeIndices); position(0)
            }
        }

        fun updateVertices(verts: Array<FloatArray>) {
            if (verts.size != 8) return
            // Normalize centered vertices to fit unit viewport sphere while keeping EXACT reconstructed aspect ratio
            var cx = 0f; var cy = 0f; var cz = 0f
            for (v in verts) { cx += v[0]; cy += v[1]; cz += v[2] }
            cx /= 8f; cy /= 8f; cz /= 8f

            var maxSpan = 1e-4f
            for (v in verts) {
                maxSpan = max(maxSpan, max(abs(v[0] - cx), max(abs(v[1] - cy), abs(v[2] - cz))))
            }
            val scale = 0.65f / maxSpan
            val arr = FloatArray(24)
            for (i in 0 until 8) {
                arr[i * 3 + 0] = (verts[i][0] - cx) * scale
                arr[i * 3 + 1] = -(verts[i][1] - cy) * scale // flip camera-down Y to GL-up Y
                arr[i * 3 + 2] = -(verts[i][2] - cz) * scale
            }
            vertexBuf = ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(arr); position(0)
            }
        }

        override fun onSurfaceCreated(unused: GL10?, config: EGLConfig?) {
            GLES20.glClearColor(0.055f, 0.071f, 0.102f, 1.0f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            GLES20.glEnable(GLES20.GL_BLEND)
            GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

            val vsCode = """
                uniform mat4 uMVPMatrix;
                attribute vec3 vPosition;
                void main() {
                    gl_Position = uMVPMatrix * vec4(vPosition, 1.0);
                    gl_PointSize = 14.0;
                }
            """.trimIndent()
            val fsCode = """
                precision mediump float;
                uniform vec4 uColor;
                void main() {
                    gl_FragColor = uColor;
                }
            """.trimIndent()

            val vs = loadShader(GLES20.GL_VERTEX_SHADER, vsCode)
            val fs = loadShader(GLES20.GL_FRAGMENT_SHADER, fsCode)
            program = GLES20.glCreateProgram().also {
                GLES20.glAttachShader(it, vs)
                GLES20.glAttachShader(it, fs)
                GLES20.glLinkProgram(it)
            }
            posHandle = GLES20.glGetAttribLocation(program, "vPosition")
            mvpHandle = GLES20.glGetUniformLocation(program, "uMVPMatrix")
            colorHandle = GLES20.glGetUniformLocation(program, "uColor")
        }

        override fun onSurfaceChanged(unused: GL10?, width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
            val ratio = width.toFloat() / max(1, height).toFloat()
            Matrix.perspectiveM(projMat, 0, 42f, ratio, 0.1f, 20f)
        }

        override fun onDrawFrame(unused: GL10?) {
            if (lightTheme) {
                GLES20.glClearColor(0.945f, 0.937f, 0.918f, 1.0f)
            } else {
                GLES20.glClearColor(0.055f, 0.071f, 0.102f, 1.0f)
            }
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            val vb = vertexBuf ?: return

            Matrix.setLookAtM(viewMat, 0, 0f, 0f, zoom, 0f, 0f, 0f, 0f, 1f, 0f)
            Matrix.setIdentityM(modelMat, 0)
            Matrix.rotateM(modelMat, 0, rotX, 1f, 0f, 0f)
            Matrix.rotateM(modelMat, 0, rotY, 0f, 1f, 0f)
            Matrix.multiplyMM(tmpMat, 0, viewMat, 0, modelMat, 0)
            Matrix.multiplyMM(mvpMat, 0, projMat, 0, tmpMat, 0)

            GLES20.glUseProgram(program)
            GLES20.glEnableVertexAttribArray(posHandle)
            GLES20.glVertexAttribPointer(posHandle, 3, GLES20.GL_FLOAT, false, 12, vb)
            GLES20.glUniformMatrix4fv(mvpHandle, 1, false, mvpMat, 0)

            // 1. Solid translucent faces (unless wireframe-only)
            if (!wireframeOnly) {
                GLES20.glDepthMask(false)
                if (lightTheme) {
                    GLES20.glUniform4f(colorHandle, 0.145f, 0.388f, 0.922f, 0.18f)
                } else {
                    GLES20.glUniform4f(colorHandle, 0.133f, 0.827f, 0.933f, 0.24f)
                }
                GLES20.glDrawElements(GLES20.GL_TRIANGLES, faceIndices.size, GLES20.GL_UNSIGNED_SHORT, faceIdxBuf)
                GLES20.glDepthMask(true)
            }

            // 2. 12 crisp cuboid edges
            GLES20.glLineWidth(5.0f)
            if (lightTheme) {
                GLES20.glUniform4f(colorHandle, 0.145f, 0.388f, 0.922f, 1.0f)
            } else {
                GLES20.glUniform4f(colorHandle, 0.204f, 0.827f, 0.600f, 1.0f)
            }
            GLES20.glDrawElements(GLES20.GL_LINES, edgeIndices.size, GLES20.GL_UNSIGNED_SHORT, edgeIdxBuf)

            // 3. 8 bright reconstructed corner vertices
            if (lightTheme) {
                GLES20.glUniform4f(colorHandle, 0.118f, 0.141f, 0.169f, 1.0f)
            } else {
                GLES20.glUniform4f(colorHandle, 1.0f, 1.0f, 1.0f, 1.0f)
            }
            GLES20.glDrawArrays(GLES20.GL_POINTS, 0, 8)

            GLES20.glDisableVertexAttribArray(posHandle)
        }

        private fun loadShader(type: Int, code: String): Int {
            return GLES20.glCreateShader(type).also { shader ->
                GLES20.glShaderSource(shader, code)
                GLES20.glCompileShader(shader)
            }
        }
    }
}
