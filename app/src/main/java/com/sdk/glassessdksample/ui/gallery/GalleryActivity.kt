package com.sdk.glassessdksample.ui.gallery

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.bumptech.glide.Glide
import com.sdk.glassessdksample.R
import java.io.File

class GalleryActivity : AppCompatActivity() {

    private lateinit var recyclerView: RecyclerView
    private lateinit var emptyView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_gallery)

        val toolbar = findViewById<Toolbar>(R.id.toolbar)
        setSupportActionBar(toolbar)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        toolbar.setNavigationOnClickListener { finish() }

        recyclerView = findViewById(R.id.recyclerView)
        emptyView = findViewById(R.id.tvEmpty)

        recyclerView.layoutManager = GridLayoutManager(this, 3) // 3 columns
        
        loadImages()
    }

    private fun loadImages() {
        // Path: getExternalFilesDir("DCIM")
        val dir = getExternalFilesDir("DCIM")
        val files = dir?.listFiles { file -> 
            val ext = file.extension.lowercase()
            ext == "jpg" || ext == "jpeg" || ext == "png" || 
            ext == "mp4" || ext == "avi" ||
            ext == "mp3" || ext == "wav" || ext == "aac" ||
            ext == "opus"
        }?.sortedByDescending { it.lastModified() } // Newest first

        if (!files.isNullOrEmpty()) {
            recyclerView.visibility = View.VISIBLE
            emptyView.visibility = View.GONE
            recyclerView.adapter = GalleryAdapter(files.toList()) { file ->
                // On Click
                val intent = Intent(this, FullImageActivity::class.java)
                intent.putExtra("IMAGE_PATH", file.absolutePath)
                startActivity(intent)
            }
        } else {
            recyclerView.visibility = View.GONE
            emptyView.visibility = View.VISIBLE
        }
    }

    // Inner Adapter Class
    inner class GalleryAdapter(
        private val images: List<File>,
        private val onClick: (File) -> Unit
    ) : RecyclerView.Adapter<GalleryAdapter.ViewHolder>() {

        inner class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
            val imageView: ImageView = view.findViewById(R.id.ivThumbnail)
            
            init {
                view.setOnClickListener { onClick(images[adapterPosition]) }
            }
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_gallery_image, parent, false)
            return ViewHolder(view)
        }

        override fun onBindViewHolder(holder: ViewHolder, position: Int) {
            val file = images[position]
            val extension = file.extension.lowercase()
            
            if (extension in listOf("mp3", "wav", "aac", "opus")) {
                // Audio file: Show generic music icon/color
                holder.imageView.scaleType = ImageView.ScaleType.CENTER_INSIDE
                holder.imageView.setImageResource(android.R.drawable.ic_media_play)
                holder.imageView.setBackgroundColor(Color.LTGRAY)
            } else {
                // Image/Video: Load thumbnail with Glide
                holder.imageView.scaleType = ImageView.ScaleType.CENTER_CROP
                holder.imageView.setBackgroundColor(Color.TRANSPARENT)
                
                Glide.with(holder.itemView.context)
                    .load(file)
                    .thumbnail(0.1f)
                    .centerCrop()
                    .into(holder.imageView)
            }
            
            // Show video indicator (optional overlay logic could go here)
        }

        override fun getItemCount() = images.size
    }
}
