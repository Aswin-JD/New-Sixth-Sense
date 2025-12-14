package com.sdk.glassessdksample.ui.self

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.bumptech.glide.Glide
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.sdk.glassessdksample.R
import com.sdk.glassessdksample.ui.gallery.FullImageActivity
import com.sdk.glassessdksample.ui.settings.SettingsActivity
import java.io.File

/**
 * Self Tab - Personal gallery view with filters for All, People, Places, Objects
 * Displays downloaded media from the glasses
 */
class SelfFragment : Fragment() {

    private lateinit var chipGroup: ChipGroup
    private lateinit var rvGallery: RecyclerView
    private lateinit var tvEmpty: TextView
    private lateinit var tvMediaCount: TextView
    private var btnSettings: ImageButton? = null
    
    private var allMedia: List<MediaItem> = emptyList()
    private var currentFilter = FilterType.ALL

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        return inflater.inflate(R.layout.fragment_self, container, false)
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        
        chipGroup = view.findViewById(R.id.chipGroupFilter)
        rvGallery = view.findViewById(R.id.rvGallery)
        tvEmpty = view.findViewById(R.id.tvEmpty)
        tvMediaCount = view.findViewById(R.id.tvMediaCount)
        btnSettings = view.findViewById(R.id.btnSettings)
        
        setupFilters()
        setupGallery()
        setupSettings()
        loadMedia()
    }
    
    private fun setupSettings() {
        btnSettings?.setOnClickListener {
            startActivity(Intent(requireContext(), SettingsActivity::class.java))
        }
    }
    
    private fun setupFilters() {
        chipGroup.setOnCheckedStateChangeListener { _, checkedIds ->
            if (checkedIds.isEmpty()) return@setOnCheckedStateChangeListener
            
            currentFilter = when (checkedIds[0]) {
                R.id.chipAll -> FilterType.ALL
                R.id.chipPeople -> FilterType.PEOPLE
                R.id.chipPlaces -> FilterType.PLACES
                R.id.chipObjects -> FilterType.OBJECTS
                else -> FilterType.ALL
            }
            
            applyFilter()
        }
    }
    
    private fun setupGallery() {
        rvGallery.layoutManager = GridLayoutManager(context, 3)
    }
    
    private fun loadMedia() {
        // Load from app's DCIM folder (downloaded from glasses)
        val dcimDir = context?.getExternalFilesDir("DCIM")
        val files = dcimDir?.listFiles { file ->
            val ext = file.extension.lowercase()
            ext in listOf("jpg", "jpeg", "png", "mp4", "avi", "mp3", "wav", "aac", "opus")
        }?.sortedByDescending { it.lastModified() } ?: emptyList()
        
        // Convert to MediaItem with mock metadata
        allMedia = files.mapIndexed { index, file ->
            MediaItem(
                id = "media_$index",
                file = file,
                type = getMediaType(file),
                // Mock: assign random tags for demonstration
                tags = generateMockTags(index)
            )
        }
        
        applyFilter()
    }
    
    private fun getMediaType(file: File): MediaType {
        return when (file.extension.lowercase()) {
            "jpg", "jpeg", "png" -> MediaType.IMAGE
            "mp4", "avi" -> MediaType.VIDEO
            "mp3", "wav", "aac", "opus" -> MediaType.AUDIO
            else -> MediaType.IMAGE
        }
    }
    
    private fun generateMockTags(index: Int): Set<String> {
        // Mock tags for filtering demonstration
        // In production, these would come from AI analysis backend
        val tagSets = listOf(
            setOf("person:Amrish", "place:REC"),
            setOf("place:ITNT"),
            setOf("person:Abiney", "object:laptop"),
            setOf("object:camera", "person:Prajein"),
            setOf("place:REC", "person:Amrish", "person:Abiney")
        )
        return tagSets[index % tagSets.size]
    }
    
    private fun applyFilter() {
        val filtered = when (currentFilter) {
            FilterType.ALL -> allMedia
            FilterType.PEOPLE -> allMedia.filter { item -> 
                item.tags.any { it.startsWith("person:") }
            }
            FilterType.PLACES -> allMedia.filter { item ->
                item.tags.any { it.startsWith("place:") }
            }
            FilterType.OBJECTS -> allMedia.filter { item ->
                item.tags.any { it.startsWith("object:") }
            }
        }
        
        updateUI(filtered)
    }
    
    private fun updateUI(mediaList: List<MediaItem>) {
        if (mediaList.isEmpty()) {
            rvGallery.visibility = View.GONE
            tvEmpty.visibility = View.VISIBLE
            
            // Show appropriate empty message
            tvEmpty.text = when (currentFilter) {
                FilterType.PEOPLE -> "[${getString(R.string.todo_backend_pending)}]\nNo people detected yet"
                FilterType.PLACES -> "[${getString(R.string.todo_backend_pending)}]\nNo places detected yet"
                FilterType.OBJECTS -> "[${getString(R.string.todo_backend_pending)}]\nNo objects detected yet"
                else -> getString(R.string.gallery_empty)
            }
            tvMediaCount.text = "0 items"
        } else {
            rvGallery.visibility = View.VISIBLE
            tvEmpty.visibility = View.GONE
            rvGallery.adapter = GalleryAdapter(mediaList)
            tvMediaCount.text = "${mediaList.size} items"
        }
    }
    
    override fun onResume() {
        super.onResume()
        loadMedia() // Refresh when returning to tab
    }
    
    // Data classes
    enum class FilterType {
        ALL, PEOPLE, PLACES, OBJECTS
    }
    
    enum class MediaType {
        IMAGE, VIDEO, AUDIO
    }
    
    data class MediaItem(
        val id: String,
        val file: File,
        val type: MediaType,
        val tags: Set<String> = emptySet()
    )
    
    // Adapter
    inner class GalleryAdapter(private val items: List<MediaItem>) :
        RecyclerView.Adapter<GalleryAdapter.ViewHolder>() {
        
        inner class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
            val ivThumbnail: ImageView = view.findViewById(R.id.ivThumbnail)
            val ivTypeIndicator: ImageView = view.findViewById(R.id.ivTypeIndicator)
        }
        
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_self_media, parent, false)
            return ViewHolder(view)
        }
        
        override fun onBindViewHolder(holder: ViewHolder, position: Int) {
            val item = items[position]
            
            when (item.type) {
                MediaType.AUDIO -> {
                    holder.ivThumbnail.scaleType = ImageView.ScaleType.CENTER_INSIDE
                    holder.ivThumbnail.setImageResource(android.R.drawable.ic_media_play)
                    holder.ivThumbnail.setBackgroundColor(Color.parseColor("#1A3832"))
                    holder.ivTypeIndicator.visibility = View.GONE
                }
                MediaType.VIDEO -> {
                    holder.ivThumbnail.scaleType = ImageView.ScaleType.CENTER_CROP
                    holder.ivThumbnail.setBackgroundColor(Color.TRANSPARENT)
                    Glide.with(holder.itemView.context)
                        .load(item.file)
                        .thumbnail(0.1f)
                        .centerCrop()
                        .into(holder.ivThumbnail)
                    holder.ivTypeIndicator.visibility = View.VISIBLE
                    holder.ivTypeIndicator.setImageResource(android.R.drawable.ic_media_play)
                }
                else -> {
                    holder.ivThumbnail.scaleType = ImageView.ScaleType.CENTER_CROP
                    holder.ivThumbnail.setBackgroundColor(Color.TRANSPARENT)
                    Glide.with(holder.itemView.context)
                        .load(item.file)
                        .thumbnail(0.1f)
                        .centerCrop()
                        .into(holder.ivThumbnail)
                    holder.ivTypeIndicator.visibility = View.GONE
                }
            }
            
            holder.itemView.setOnClickListener {
                val intent = Intent(context, FullImageActivity::class.java)
                intent.putExtra("IMAGE_PATH", item.file.absolutePath)
                startActivity(intent)
            }
        }
        
        override fun getItemCount() = items.size
    }
}
