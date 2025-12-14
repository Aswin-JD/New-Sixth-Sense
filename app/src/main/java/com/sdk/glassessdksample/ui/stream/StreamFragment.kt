package com.sdk.glassessdksample.ui.stream

import android.os.Build
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.annotation.RequiresApi
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.hjq.permissions.OnPermissionCallback
import com.hjq.permissions.XXPermissions
import com.oudmon.ble.base.bluetooth.BleOperateManager
import com.oudmon.ble.base.bluetooth.DeviceManager
import com.oudmon.ble.base.communication.LargeDataHandler
import com.sdk.glassessdksample.R
import com.sdk.glassessdksample.ui.DeviceBindActivity
import com.sdk.glassessdksample.ui.requestLocationPermission
import com.sdk.glassessdksample.ui.startKtxActivity
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

/**
 * Stream Tab - Main home screen showing device status, search, and memory timeline
 */
class StreamFragment : Fragment() {

    private lateinit var tvGreeting: TextView
    private lateinit var tvDate: TextView
    private lateinit var deviceCard: View
    private lateinit var tvDeviceStatus: TextView
    private lateinit var tvBatteryLevel: TextView
    private lateinit var tvFirmwareVersion: TextView
    private lateinit var ivStatusIndicator: ImageView
    private lateinit var btnConnect: Button
    private lateinit var searchBar: View
    private lateinit var rvMemories: RecyclerView
    private lateinit var tvNoMemories: TextView
    
    // Tool buttons section
    private lateinit var toolsSection: LinearLayout
    
    // Battery callback reference
    private var lastBatteryLevel: Int = -1
    private var isCharging: Boolean = false

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        return inflater.inflate(R.layout.fragment_stream, container, false)
    }

    @RequiresApi(Build.VERSION_CODES.O)
    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        initViews(view)
        setupGreeting()
        setupDeviceCard()
        setupSearchBar()
        setupMemoryTimeline()
        setupToolsSection()
    }

    private fun initViews(view: View) {
        tvGreeting = view.findViewById(R.id.tvGreeting)
        tvDate = view.findViewById(R.id.tvDate)
        deviceCard = view.findViewById(R.id.deviceCard)
        tvDeviceStatus = view.findViewById(R.id.tvDeviceStatus)
        tvBatteryLevel = view.findViewById(R.id.tvBatteryLevel)
        tvFirmwareVersion = view.findViewById(R.id.tvFirmwareVersion)
        ivStatusIndicator = view.findViewById(R.id.ivStatusIndicator)
        btnConnect = view.findViewById(R.id.btnConnect)
        searchBar = view.findViewById(R.id.searchBar)
        rvMemories = view.findViewById(R.id.rvMemories)
        tvNoMemories = view.findViewById(R.id.tvNoMemories)
        toolsSection = view.findViewById(R.id.toolsSection)
    }

    private fun setupGreeting() {
        val calendar = Calendar.getInstance()
        val hour = calendar.get(Calendar.HOUR_OF_DAY)
        
        val greeting = when {
            hour in 5..11 -> getString(R.string.greeting_morning)
            hour in 12..16 -> getString(R.string.greeting_afternoon)
            else -> getString(R.string.greeting_evening)
        }
        
        tvGreeting.text = greeting
        
        // Format date: "Saturday, 14 Dec"
        val dateFormat = SimpleDateFormat("EEEE, d MMM", Locale.getDefault())
        tvDate.text = dateFormat.format(Date())
    }

    @RequiresApi(Build.VERSION_CODES.O)
    private fun setupDeviceCard() {
        updateConnectionState()
        
        btnConnect.setOnClickListener {
            if (BleOperateManager.getInstance().isConnected) {
                // Disconnect
                BleOperateManager.getInstance().unBindDevice()
                Toast.makeText(context, R.string.msg_disconnected, Toast.LENGTH_SHORT).show()
                updateConnectionState()
            } else {
                // Try to reconnect or scan
                val deviceAddress = DeviceManager.getInstance().deviceAddress
                if (deviceAddress.isNullOrEmpty()) {
                    // Need to scan for devices
                    requestLocationPermission(requireActivity(), object : OnPermissionCallback {
                        override fun onGranted(permissions: MutableList<String>, all: Boolean) {
                            if (all) {
                                startKtxActivity<DeviceBindActivity>()
                            }
                        }
                        override fun onDenied(permissions: MutableList<String>, never: Boolean) {
                            if (never) {
                                XXPermissions.startPermissionActivity(requireActivity(), permissions)
                            }
                        }
                    })
                } else {
                    // Reconnect to known device
                    Toast.makeText(context, R.string.msg_connecting, Toast.LENGTH_SHORT).show()
                    BleOperateManager.getInstance().connectDirectly(deviceAddress)
                }
            }
        }
        
        // Request firmware version
        refreshDeviceInfo()
    }
    
    @RequiresApi(Build.VERSION_CODES.O)
    private fun refreshDeviceInfo() {
        if (BleOperateManager.getInstance().isConnected) {
            // Get firmware version
            LargeDataHandler.getInstance().syncDeviceInfo { _, response ->
                activity?.runOnUiThread {
                    if (response != null) {
                        tvFirmwareVersion.text = getString(R.string.firmware_version, response.firmwareVersion ?: "1.0")
                    }
                }
            }
            
            // Request battery sync - will trigger notification listener
            LargeDataHandler.getInstance().syncBattery()
        }
    }
    
    fun updateConnectionState() {
        // Guard against fragment not being attached yet
        if (!isAdded || context == null) return
        
        val isConnected = BleOperateManager.getInstance().isConnected
        
        if (isConnected) {
            tvDeviceStatus.text = getString(R.string.status_connected)
            tvDeviceStatus.setTextColor(resources.getColor(R.color.kenesis_status_connected, null))
            ivStatusIndicator.setImageResource(R.drawable.ic_status_connected)
            btnConnect.text = getString(R.string.btn_disconnect)
        } else {
            tvDeviceStatus.text = getString(R.string.status_disconnected)
            tvDeviceStatus.setTextColor(resources.getColor(R.color.kenesis_status_disconnected, null))
            ivStatusIndicator.setImageResource(R.drawable.ic_status_disconnected)
            btnConnect.text = getString(R.string.btn_connect)
            tvBatteryLevel.text = "--"
            tvFirmwareVersion.text = getString(R.string.firmware_version, "---")
        }
    }
    
    /**
     * Called from MainActivity when battery notification received
     */
    fun updateBatteryLevel(level: Int, charging: Boolean) {
        lastBatteryLevel = level
        isCharging = charging
        
        activity?.runOnUiThread {
            val batteryText = if (charging) {
                "⚡ ${level}%"
            } else {
                "${level}%"
            }
            tvBatteryLevel.text = batteryText
            
            // Color based on level
            val color = when {
                level > 50 -> R.color.kenesis_battery_full
                level > 20 -> R.color.kenesis_battery_medium
                else -> R.color.kenesis_battery_low
            }
            tvBatteryLevel.setTextColor(resources.getColor(color, null))
        }
    }

    private fun setupSearchBar() {
        searchBar.setOnClickListener {
            // TODO: Open Omni Search - Backend pending
            Toast.makeText(context, "[${getString(R.string.todo_backend_pending)}] Opening Omni Search", Toast.LENGTH_SHORT).show()
        }
    }

    private fun setupMemoryTimeline() {
        rvMemories.layoutManager = LinearLayoutManager(context)
        
        // TODO: Load actual memories from backend
        // For now, show empty state or mock data
        val memories = loadMockMemories()
        
        if (memories.isEmpty()) {
            rvMemories.visibility = View.GONE
            tvNoMemories.visibility = View.VISIBLE
        } else {
            rvMemories.visibility = View.VISIBLE
            tvNoMemories.visibility = View.GONE
            rvMemories.adapter = MemoryAdapter(memories)
        }
    }
    
    private fun loadMockMemories(): List<MemoryItem> {
        // Return mock data to demonstrate UI
        // In production, this would come from backend/local database
        return listOf(
            MemoryItem(
                id = "1",
                location = "Rajalakshmi Engineering College",
                timeSpent = "2h 30m",
                timestamp = System.currentTimeMillis() - 3600000,
                photoCount = 5,
                isMocked = true
            ),
            MemoryItem(
                id = "2",
                location = "ITNT Lab",
                timeSpent = "45m",
                timestamp = System.currentTimeMillis() - 7200000,
                photoCount = 3,
                isMocked = true
            )
        )
    }
    
    @RequiresApi(Build.VERSION_CODES.O)
    private fun setupToolsSection() {
        // Show quick action buttons - these connect to existing SDK functions
        
        view?.findViewById<View>(R.id.btnTakePhoto)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x01)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, R.string.msg_photo_taken, Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        view?.findViewById<View>(R.id.btnStartVideo)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x02)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, R.string.msg_video_started, Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        view?.findViewById<View>(R.id.btnStopVideo)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x03)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, R.string.msg_video_stopped, Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        view?.findViewById<View>(R.id.btnMediaCount)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(byteArrayOf(0x02, 0x04)) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 4) {
                        val mediaCount = it.imageCount + it.videoCount + it.recordCount
                        Toast.makeText(
                            context,
                            "Media: $mediaCount (Photos: ${it.imageCount}, Videos: ${it.videoCount}, Audio: ${it.recordCount})",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        }
        
        // Audio controls
        view?.findViewById<View>(R.id.btnStartAudio)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x04)  // Start audio recording
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, "Audio recording started", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        view?.findViewById<View>(R.id.btnStopAudio)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x05)  // Stop audio recording
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, "Audio recording stopped", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        // Import media button
        view?.findViewById<View>(R.id.btnImportMedia)?.setOnClickListener {
            if (!BleOperateManager.getInstance().isConnected) {
                Toast.makeText(context, "Connect to glasses first", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            // Trigger P2P connection for data download (handled by MainActivity)
            (activity as? com.sdk.glassessdksample.MainActivity)?.let { mainActivity ->
                Toast.makeText(context, "Starting media import via Wi-Fi P2P...", Toast.LENGTH_SHORT).show()
                // Request P2P connection - MainActivity handles the download flow
                mainActivity.requestDataDownload()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        updateConnectionState()
    }
    
    // Data classes
    data class MemoryItem(
        val id: String,
        val location: String,
        val timeSpent: String,
        val timestamp: Long,
        val photoCount: Int,
        val photoUrls: List<String> = emptyList(),
        val isMocked: Boolean = false // Mark as mock data
    )
    
    // Adapter class
    inner class MemoryAdapter(private val items: List<MemoryItem>) : 
        RecyclerView.Adapter<MemoryAdapter.ViewHolder>() {
        
        inner class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
            val tvLocation: TextView = view.findViewById(R.id.tvMemoryLocation)
            val tvTimeSpent: TextView = view.findViewById(R.id.tvTimeSpent)
            val tvTime: TextView = view.findViewById(R.id.tvMemoryTime)
            val tvPhotoCount: TextView = view.findViewById(R.id.tvPhotoCount)
            val tvMockBadge: TextView = view.findViewById(R.id.tvMockBadge)
        }
        
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_memory_card, parent, false)
            return ViewHolder(view)
        }
        
        override fun onBindViewHolder(holder: ViewHolder, position: Int) {
            val item = items[position]
            holder.tvLocation.text = item.location
            holder.tvTimeSpent.text = "You spent ${item.timeSpent}"
            
            // Format time
            val timeFormat = SimpleDateFormat("h:mm a", Locale.getDefault())
            holder.tvTime.text = timeFormat.format(Date(item.timestamp))
            
            holder.tvPhotoCount.text = "+${item.photoCount}"
            
            // Show mock badge if data is mocked
            holder.tvMockBadge.visibility = if (item.isMocked) View.VISIBLE else View.GONE
            
            holder.itemView.setOnClickListener {
                Toast.makeText(context, "[${getString(R.string.todo_backend_pending)}] Memory details", Toast.LENGTH_SHORT).show()
            }
        }
        
        override fun getItemCount() = items.size
    }
}
