package com.sdk.glassessdksample.ui.gallery

import android.os.Bundle
import android.widget.ImageButton
import android.widget.ImageView
import androidx.appcompat.app.AppCompatActivity
import com.bumptech.glide.Glide
import com.sdk.glassessdksample.R
import java.io.File

class FullImageActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_full_image)

        val imagePath = intent.getStringExtra("IMAGE_PATH")
        val closeBtn = findViewById<ImageButton>(R.id.btnClose)
        val imageView = findViewById<ImageView>(R.id.ivFullImage)

        if (imagePath != null) {
            val file = File(imagePath)
            if (file.exists()) {
                Glide.with(this)
                    .load(file)
                    .into(imageView)
            }
        }

        closeBtn.setOnClickListener {
            finish()
        }
    }
}
