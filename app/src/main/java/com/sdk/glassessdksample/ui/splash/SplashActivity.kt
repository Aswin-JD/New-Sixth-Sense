package com.sdk.glassessdksample.ui.splash

import android.annotation.SuppressLint
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.view.animation.AlphaAnimation
import android.view.animation.Animation
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.sdk.glassessdksample.MainActivity
import com.sdk.glassessdksample.R

@SuppressLint("CustomSplashScreen")
class SplashActivity : AppCompatActivity() {

    private val splashDuration = 2500L // 2.5 seconds

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_splash)

        // Make it full screen with dark status bar
        window.decorView.systemUiVisibility = (
            View.SYSTEM_UI_FLAG_LAYOUT_STABLE
            or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
        )

        // Animate the logo
        val logoText = findViewById<TextView>(R.id.tvLogo)
        val taglineText = findViewById<TextView>(R.id.tvTagline)
        
        // Logo fade in
        val fadeIn = AlphaAnimation(0f, 1f).apply {
            duration = 1000
            fillAfter = true
            setAnimationListener(object : Animation.AnimationListener {
                override fun onAnimationStart(animation: Animation?) {}
                override fun onAnimationRepeat(animation: Animation?) {}
                override fun onAnimationEnd(animation: Animation?) {
                    // After logo fades in, show tagline
                    taglineText.visibility = View.VISIBLE
                    val taglineFadeIn = AlphaAnimation(0f, 1f).apply {
                        duration = 500
                        fillAfter = true
                    }
                    taglineText.startAnimation(taglineFadeIn)
                }
            })
        }
        logoText.startAnimation(fadeIn)

        // Navigate to main after delay
        Handler(Looper.getMainLooper()).postDelayed({
            startActivity(Intent(this, MainActivity::class.java))
            finish()
            // Smooth transition
            overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
        }, splashDuration)
    }
}
