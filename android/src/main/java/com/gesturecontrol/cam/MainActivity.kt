package com.gesturecontrol.cam

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

/** One screen: connection status and a stop button. The laptop starts it with `am start`. */
class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= 27) {      // the laptop may launch us on a locked phone
            setShowWhenLocked(true)
            setTurnScreenOn(true)
        }
        status = TextView(this).apply {
            textSize = 20f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
        }
        val stop = Button(this).apply {
            text = "Stop"
            textSize = 18f
            setOnClickListener {
                stopService(Intent(this@MainActivity, CamService::class.java))
                finishAndRemoveTask()
            }
        }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.rgb(20, 22, 28))
            setPadding(48, 48, 48, 48)
            addView(status)
            addView(stop, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = 64; gravity = Gravity.CENTER })
        })
        val want = mutableListOf<String>()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
            want += Manifest.permission.CAMERA
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
            want += Manifest.permission.POST_NOTIFICATIONS
        if (want.isEmpty()) startCam() else requestPermissions(want.toTypedArray(), 1)
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, res: IntArray) {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCam()
        else CamService.status = "Camera permission was not granted"
    }

    private fun startCam() {
        // a camera foreground service may only start while we are in front (Android 14)
        startForegroundService(Intent(this, CamService::class.java))
    }

    private val poll = object : Runnable {
        override fun run() {
            status.text = CamService.status
            ui.postDelayed(this, 300)
        }
    }

    override fun onResume() {
        super.onResume()
        ui.post(poll)
    }

    override fun onPause() {
        super.onPause()
        ui.removeCallbacks(poll)
    }
}
