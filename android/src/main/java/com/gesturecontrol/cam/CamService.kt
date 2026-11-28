package com.gesturecontrol.cam

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.net.LocalServerSocket
import android.net.LocalSocket
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.SystemClock
import android.util.Range
import android.view.OrientationEventListener
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.IOException
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * Streams the camera as JPEG frames over an abstract local socket. Only `adb forward
 * tcp:N localabstract:gesturecontrol_cam` (the USB cable) reaches it: the app has no
 * INTERNET permission, opens no network port, and refuses local clients other than adb.
 *
 * Laptop -> phone: one JSON line per command. The first is the config
 *   {"w":1280,"h":720,"fps":30,"facing":"front","q":70,"enc":"auto","lock":true}
 * then {"ping":<laptop ns>} or {"lock":bool}.
 * Phone -> laptop: 'G','C', type, u32 length, payload.
 *   type 'J': JSON (hello, pong, stat, error)
 *   type 'F': i64 capture ns, i64 send ns (same clock), u16 rotation (clockwise degrees
 *             that make the image upright), u8 front-camera flag, then the JPEG bytes.
 * Only the newest frame is kept: a slow reader drops old frames instead of queueing them.
 */
class CamService : Service() {
    companion object {
        const val SOCKET = "gesturecontrol_cam"
        @Volatile var status = "Waiting for the computer to connect…"
    }

    private class Frame(val capNs: Long, val rot: Int, val jpeg: ByteArray)

    @Volatile private var running = true
    @Volatile private var deviceDeg = 0
    private var server: LocalServerSocket? = null
    private lateinit var orientation: OrientationEventListener
    private val camThread = HandlerThread("cam").apply { start() }
    private val encThread = HandlerThread("enc").apply { start() }
    private val camHandler = Handler(camThread.looper)
    private val encHandler = Handler(encThread.looper)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("cam", "GestureCam", NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, "cam")
            .setContentTitle("GestureCam")
            .setContentText("Streaming video to the computer")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentIntent(open)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= 29) startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        else startForeground(1, n)
        // physical rotation, so the laptop can turn the picture upright however the phone stands
        orientation = object : OrientationEventListener(this) {
            override fun onOrientationChanged(o: Int) {
                if (o != ORIENTATION_UNKNOWN) deviceDeg = (o + 45) / 90 * 90 % 360
            }
        }
        if (orientation.canDetectOrientation()) orientation.enable()
        Thread(::acceptLoop, "accept").start()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int) = START_NOT_STICKY

    override fun onDestroy() {
        running = false
        try { server?.close() } catch (_: IOException) {}
        orientation.disable()
        camThread.quitSafely()
        encThread.quitSafely()
        status = "Stopped"
        super.onDestroy()
    }

    private fun acceptLoop() {
        try {
            server = LocalServerSocket(SOCKET)
            while (running) {
                status = "Waiting for the computer to connect…"
                val s = server!!.accept()
                // only `adb forward` (the shell user) may watch the camera, not other apps on the phone
                val uid = try { s.peerCredentials.uid } catch (_: IOException) { -1 }
                if (uid != 2000 && uid != 0) {
                    try { s.close() } catch (_: IOException) {}
                    continue
                }
                try { Session(s).run() } catch (e: Exception) { status = "Disconnected: ${e.message}" }
                try { s.close() } catch (_: IOException) {}
            }
        } catch (e: IOException) {
            if (running) status = "Error: ${e.message}"
        }
    }

    /** One laptop connection: open the camera with its config, stream until it goes away. */
    private inner class Session(private val sock: LocalSocket) {
        private val out = DataOutputStream(BufferedOutputStream(sock.outputStream, 1 shl 16))
        private val slot = ArrayBlockingQueue<Frame>(1)
        @Volatile private var alive = true
        private var device: CameraDevice? = null
        private var session: CameraCaptureSession? = null
        private var reader: ImageReader? = null
        private var builder: CaptureRequest.Builder? = null
        private var front = false
        private var sensorDeg = 0
        private var realtime = true
        private var quality = 70
        private var encMs = 0.0
        private var camFrames = 0
        private var dropped = 0

        private fun now() = if (realtime) SystemClock.elapsedRealtimeNanos() else System.nanoTime()

        fun send(type: Char, payload: ByteArray, head: ((DataOutputStream) -> Unit)? = null, headLen: Int = 0) {
            synchronized(out) {
                out.writeByte('G'.code); out.writeByte('C'.code); out.writeByte(type.code)
                out.writeInt(headLen + payload.size)
                head?.invoke(out)
                out.write(payload)
                out.flush()
            }
        }

        fun json(o: JSONObject) = send('J', o.toString().toByteArray())

        fun run() {
            val input = sock.inputStream.bufferedReader()
            val cfg = JSONObject(input.readLine() ?: return)
            openCamera(cfg)
            Thread({
                try {
                    while (alive) {
                        val line = input.readLine() ?: break
                        val c = JSONObject(line)
                        if (c.has("ping")) json(JSONObject().put("pong", c.getLong("ping"))
                            .put("rt", SystemClock.elapsedRealtimeNanos()).put("mono", System.nanoTime()))
                        if (c.has("lock")) camHandler.post { lock(c.getBoolean("lock")) }
                    }
                } catch (_: Exception) {}
                alive = false
            }, "commands").start()
            var lastStat = SystemClock.elapsedRealtime()
            try {
                while (alive) {
                    val f = slot.poll(500, TimeUnit.MILLISECONDS)
                    if (f != null) {
                        val sendNs = now()
                        send('F', f.jpeg, { o ->
                            o.writeLong(f.capNs); o.writeLong(sendNs); o.writeShort(f.rot)
                            o.writeByte(if (front) 1 else 0)
                        }, 19)
                    }
                    val t = SystemClock.elapsedRealtime()
                    if (t - lastStat >= 2000) {
                        json(JSONObject().put("stat", JSONObject().put("enc_ms", encMs)
                            .put("cam_fps", camFrames * 1000.0 / (t - lastStat)).put("dropped", dropped)))
                        camFrames = 0; dropped = 0; lastStat = t
                    }
                }
            } finally {
                alive = false
                closeCamera()
            }
        }

        private fun openCamera(cfg: JSONObject) {
            val mgr = getSystemService(CameraManager::class.java)
            val wantFront = cfg.optString("facing", "front") == "front"
            val id = mgr.cameraIdList.firstOrNull {
                val f = mgr.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING)
                (f == CameraMetadata.LENS_FACING_FRONT) == wantFront
            } ?: mgr.cameraIdList.first()
            val ch = mgr.getCameraCharacteristics(id)
            front = ch.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
            sensorDeg = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
            realtime = ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
            quality = cfg.optInt("q", 70)
            val fps = cfg.optInt("fps", 30)
            val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            val w = cfg.optInt("w", 1280)
            val h = cfg.optInt("h", 720)
            // sensors are landscape: pick the closest landscape size, same aspect first
            val size = map.getOutputSizes(ImageFormat.YUV_420_888).minByOrNull {
                abs(it.width.toFloat() / it.height - w.toFloat() / h) * 10000 + abs(it.width - w) + abs(it.height - h)
            }!!
            // YUV + libjpeg-turbo (SIMD, ~10 ms) by default: on the S23 Ultra the ISP's JPEG stream
            // added ~16 ms of latency (123 vs 107 ms) and once killed the camera (error 4) with
            // TEMPLATE_RECORD. "hw" stays available for devices where it is the faster path.
            val hw = cfg.optString("enc", "auto") == "hw"
            val fmt = if (hw) ImageFormat.JPEG else ImageFormat.YUV_420_888
            val ranges = ch.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: arrayOf()
            val range = ranges.filter { it.upper == fps }.maxByOrNull { it.lower } ?: ranges.maxByOrNull { it.upper }
            val r = ImageReader.newInstance(size.width, size.height, fmt, 3)
            reader = r
            r.setOnImageAvailableListener({ rd ->
                val img = rd.acquireLatestImage() ?: return@setOnImageAvailableListener
                camFrames++
                try {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val jpeg = if (hw) bytes(img) else yuvJpeg(img)
                    encMs = encMs * 0.9 + (SystemClock.elapsedRealtimeNanos() - t0) / 1e6 * 0.1
                    val dev = deviceDeg
                    val rot = if (front) (sensorDeg - dev + 360) % 360 else (sensorDeg + dev) % 360
                    if (slot.poll() != null) dropped++
                    slot.offer(Frame(img.timestamp, rot, jpeg))
                } finally {
                    img.close()
                }
            }, encHandler)
            json(JSONObject().put("hello", 1).put("model", Build.MODEL).put("maker", Build.MANUFACTURER)
                .put("sdk", Build.VERSION.SDK_INT).put("front", front).put("sensor", sensorDeg)
                .put("w", size.width).put("h", size.height).put("enc", if (hw) "hw" else "yuv")
                .put("fps_range", JSONArray().put(range?.lower ?: 0).put(range?.upper ?: 0))
                .put("ts", if (realtime) "realtime" else "mono"))
            status = "Streaming video to the computer\n${size.width}×${size.height}  ${range?.upper ?: fps}fps  " +
                (if (front) "Front camera" else "Back camera")
            try {
                mgr.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(d: CameraDevice) {
                        device = d
                        startSession(d, r, range, hw, cfg.optBoolean("lock", true))
                    }
                    override fun onDisconnected(d: CameraDevice) { fail("Another app took the camera"); d.close() }
                    override fun onError(d: CameraDevice, e: Int) { fail("Camera error $e"); d.close() }
                }, camHandler)
            } catch (e: SecurityException) {
                fail("Camera permission not granted")
            }
        }

        @Suppress("DEPRECATION")      // the list-of-surfaces overload is the one that exists on API 26
        private fun startSession(d: CameraDevice, r: ImageReader, range: Range<Int>?, hw: Boolean, lockAll: Boolean) {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {   // lowest-latency ISP path
                addTarget(r.surface)
                range?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                // steady geometry for hand tracking: no electronic stabilization warping the frame
                set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_FAST)
                set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_FAST)
                if (hw) {
                    set(CaptureRequest.JPEG_QUALITY, quality.toByte())
                    set(CaptureRequest.JPEG_ORIENTATION, 0)
                }
            }
            builder = b
            d.createCaptureSession(listOf(r.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    session = s
                    try {
                        s.setRepeatingRequest(b.build(), null, camHandler)
                    } catch (e: Exception) { fail("Camera error: ${e.message}"); return }
                    // let exposure / white balance / focus settle, then hold them still
                    if (lockAll) camHandler.postDelayed({ lock(true) }, 1500)
                }
                override fun onConfigureFailed(s: CameraCaptureSession) = fail("Camera configuration failed")
            }, camHandler)
        }

        fun lock(on: Boolean) {
            val s = session ?: return
            val b = builder ?: return
            try {
                b.set(CaptureRequest.CONTROL_AE_LOCK, on)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, on)
                // in continuous AF a trigger START locks focus where it is; CANCEL resumes
                b.set(CaptureRequest.CONTROL_AF_TRIGGER,
                    if (on) CameraMetadata.CONTROL_AF_TRIGGER_START else CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)
                s.capture(b.build(), null, camHandler)
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
                s.setRepeatingRequest(b.build(), null, camHandler)
            } catch (_: Exception) {}
        }

        private fun fail(msg: String) {
            status = msg
            try { json(JSONObject().put("error", msg)) } catch (_: Exception) {}
            alive = false
        }

        private fun closeCamera() {
            val done = Object()
            camHandler.post {
                try { session?.close() } catch (_: Exception) {}
                try { device?.close() } catch (_: Exception) {}
                try { reader?.close() } catch (_: Exception) {}
                synchronized(done) { done.notifyAll() }
            }
            synchronized(done) { done.wait(2000) }
        }

        private fun bytes(img: Image): ByteArray {
            val buf = img.planes[0].buffer
            return ByteArray(buf.remaining()).also { buf.get(it) }
        }

        private var nv21 = ByteArray(0)
        private val jpegOut = ByteArrayOutputStream(1 shl 17)

        private fun yuvJpeg(img: Image): ByteArray {
            val w = img.width
            val h = img.height
            if (nv21.size != w * h * 3 / 2) nv21 = ByteArray(w * h * 3 / 2)
            val (yP, uP, vP) = img.planes
            val y = yP.buffer
            if (yP.rowStride == w) y.get(nv21, 0, w * h)
            else for (row in 0 until h) { y.position(row * yP.rowStride); y.get(nv21, row * w, w) }
            val u = uP.buffer
            val v = vP.buffer
            var o = w * h
            if (vP.pixelStride == 2 && uP.pixelStride == 2 && vP.rowStride == w) {
                // already interleaved V,U (NV21 in memory): copy V's view, then the last U byte
                val n = minOf(v.remaining(), w * h / 2 - 1)
                v.get(nv21, o, n)
                nv21[w * h * 3 / 2 - 1] = u.get(u.limit() - 1)
            } else {
                for (row in 0 until h / 2) for (col in 0 until w / 2) {
                    nv21[o++] = v.get(row * vP.rowStride + col * vP.pixelStride)
                    nv21[o++] = u.get(row * uP.rowStride + col * uP.pixelStride)
                }
            }
            jpegOut.reset()
            YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), quality, jpegOut)
            return jpegOut.toByteArray()
        }
    }
}
