package com.sdk.glassessdksample

import android.Manifest
import android.app.Activity
import android.bluetooth.BluetoothAdapter
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import android.app.AlertDialog
import android.view.View
import androidx.annotation.RequiresApi
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.fragment.app.Fragment
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.hjq.permissions.OnPermissionCallback
import com.hjq.permissions.XXPermissions
import com.oudmon.ble.base.bluetooth.BleOperateManager
import com.oudmon.ble.base.bluetooth.DeviceManager
import com.oudmon.ble.base.communication.LargeDataHandler
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyListener
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyRsp
import com.sdk.glassessdksample.ui.BluetoothUtils
import com.sdk.glassessdksample.ui.DeviceBindActivity
import com.sdk.glassessdksample.ui.hasBluetooth
import com.sdk.glassessdksample.ui.requestAllPermission
import com.sdk.glassessdksample.ui.requestBluetoothPermission
import com.sdk.glassessdksample.ui.requestLocationPermission
import com.sdk.glassessdksample.ui.requestNearbyWifiDevicesPermission
import com.sdk.glassessdksample.ui.setOnClickListener
import com.sdk.glassessdksample.ui.startKtxActivity
import com.sdk.glassessdksample.ui.P2PController
import com.sdk.glassessdksample.ui.wifi.p2p.WifiP2pManagerSingleton
import com.sdk.glassessdksample.ui.stream.StreamFragment
import com.sdk.glassessdksample.ui.focus.FocusFragment
import com.sdk.glassessdksample.ui.self.SelfFragment
import com.sdk.glassessdksample.ui.drawers.ToolDrawerFragment
import android.net.wifi.p2p.WifiP2pDevice
import android.net.wifi.p2p.WifiP2pInfo
import org.greenrobot.eventbus.EventBus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlinx.coroutines.withContext
import kotlinx.coroutines.delay

/**
 * Main Activity - Hosts the Fragment navigation and manages all SDK operations
 * 
 * Preserves all existing functionality:
 * - Bluetooth connection management
 * - Battery monitoring
 * - WiFi P2P media download
 * - Device notifications
 */
class MainActivity : AppCompatActivity() {
    
    private val deviceNotifyListener by lazy { MyDeviceNotifyListener() }
    
    // Current fragments
    private var streamFragment: StreamFragment? = null
    private var focusFragment: FocusFragment? = null
    private var galleryFragment: SelfFragment? = null
    
    // P2P state
    private var isP2PConnectionPending = false
    private var bleDiscoveredIp: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main_new)
        
        setupNavigation()
        setupToolsFab()
        
        // Register device listener for battery updates
        registerDeviceListener()
    }
    
    private fun setupNavigation() {
        val bottomNav = findViewById<BottomNavigationView>(R.id.bottomNavigation)
        
        // Set default fragment
        if (streamFragment == null) {
            streamFragment = StreamFragment()
            loadFragment(streamFragment!!)
        }
        
        bottomNav.setOnItemSelectedListener { item ->
            val fragment: Fragment = when (item.itemId) {
                R.id.nav_stream -> {
                    if (streamFragment == null) streamFragment = StreamFragment()
                    streamFragment!!
                }
                R.id.nav_focus -> {
                    if (focusFragment == null) focusFragment = FocusFragment()
                    focusFragment!!
                }
                R.id.nav_gallery -> {
                    if (galleryFragment == null) galleryFragment = SelfFragment()
                    galleryFragment!!
                }
                else -> return@setOnItemSelectedListener false
            }
            loadFragment(fragment)
            true
        }
    }
    
    private fun loadFragment(fragment: Fragment) {
        supportFragmentManager.beginTransaction()
            .replace(R.id.fragmentContainer, fragment)
            .commit()
    }
    
    private fun setupToolsFab() {
        // Add FAB for tools drawer if needed
        // For now, tool drawer can be opened from Stream fragment or swipe gesture
    }
    
    fun showToolDrawer() {
        val toolDrawer = ToolDrawerFragment.newInstance()
        toolDrawer.show(supportFragmentManager, ToolDrawerFragment.TAG)
    }
    
    /**
     * Public method for drawer to trigger data download
     */
    fun startDataDownloadFromDrawer() {
        startDataDownload()
    }
    
    /**
     * Register device listener for notifications (battery, etc.)
     */
    fun registerDeviceListener() {
        LargeDataHandler.getInstance().addOutDeviceListener(100, deviceNotifyListener)
        Log.i("MainActivity", "Device listener registered")
    }

    // ==================== Permission Handling ====================
    
    inner class PermissionCallback : OnPermissionCallback {
        override fun onGranted(permissions: MutableList<String>, all: Boolean) {
            if (all) {
                startKtxActivity<DeviceBindActivity>()
            }
        }

        override fun onDenied(permissions: MutableList<String>, never: Boolean) {
            super.onDenied(permissions, never)
            if (never) {
                XXPermissions.startPermissionActivity(this@MainActivity, permissions)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        try {
            if (!BluetoothUtils.isEnabledBluetooth(this)) {
                val intent = Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    if (ActivityCompat.checkSelfPermission(
                            this,
                            Manifest.permission.BLUETOOTH_CONNECT
                        ) != PackageManager.PERMISSION_GRANTED
                    ) {
                        return
                    }
                }
                startActivityForResult(intent, 300)
            }
        } catch (e: Exception) {
            Log.e("MainActivity", "Bluetooth enable error", e)
        }
        
        if (!hasBluetooth(this)) {
            requestBluetoothPermission(this, BluetoothPermissionCallback())
        }

        requestAllPermission(this, OnPermissionCallback { permissions, all -> })
        
        // Update stream fragment connection state
        streamFragment?.updateConnectionState()
    }

    inner class BluetoothPermissionCallback : OnPermissionCallback {
        override fun onGranted(permissions: MutableList<String>, all: Boolean) {}

        override fun onDenied(permissions: MutableList<String>, never: Boolean) {
            super.onDenied(permissions, never)
            if (never) {
                XXPermissions.startPermissionActivity(this@MainActivity, permissions)
            }
        }
    }

    // ==================== WiFi P2P Data Download ====================
    
    /**
     * Public method to request data download from glasses.
     * Called from StreamFragment's Import Media button.
     */
    fun requestDataDownload() {
        startDataDownload()
    }
    
    private fun startDataDownload() {
        isP2PConnectionPending = false

        Log.i("DataDownload", "Starting BLE+WiFi P2P data download...")
        
        if (!BleOperateManager.getInstance().isConnected) {
            Log.e("DataDownload", "Bluetooth not connected")
            showDownloadError("Bluetooth not connected. Please connect to glasses first.")
            return
        }
        
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (!XXPermissions.isGranted(this, "android.permission.NEARBY_WIFI_DEVICES")) {
                Log.e("DataDownload", "NEARBY_WIFI_DEVICES permission not granted")
                return
            }
        }
        
        CoroutineScope(Dispatchers.IO).launch {
            try {
                Log.i("DataDownload", "Attempting to get IP via BLE command '02 01 04'...")
                getIpViaBle { bleIp ->
                    if (bleIp != null) {
                       Log.i("DataDownload", "Got IP from BLE: $bleIp")
                       showPopup("BLE IP Found", "Glass reported IP: $bleIp")
                    } else {
                       Log.w("DataDownload", "Failed to get IP via BLE. Will use P2P Discovery.")
                    }
                }

                Log.i("DataDownload", "Starting P2P discovery...")
                
                val wifiP2pManager = WifiP2pManagerSingleton.getInstance(this@MainActivity)
                val receiver = wifiP2pManager.registerReceiver()
                
                try {
                    wifiP2pManager.addCallback(object : WifiP2pManagerSingleton.WifiP2pCallback {
                        override fun onWifiP2pEnabled() {
                            Log.i("DataDownload", "WiFi P2P enabled. Starting Peer Discovery...")
                            showPopup("P2P Waking Up", "Discovering nearby devices...")
                            
                            wifiP2pManager.discoverPeers { discoverySuccess ->
                                if (discoverySuccess) {
                                    Log.i("DataDownload", "Discovery started")
                                    showPopup("P2P Discovery", "Searching for glasses...")
                                } else {
                                    Log.e("DataDownload", "Discovery failed")
                                    showDownloadError("Failed to start P2P discovery")
                                }
                            }
                        }
                        
                        override fun onWifiP2pDisabled() {
                            Log.e("DataDownload", "WiFi P2P disabled")
                        }
                        
                        override fun onPeersChanged(peers: Collection<WifiP2pDevice>) {
                            Log.i("DataDownload", "Found ${peers.size} P2P devices")
                            if (peers.isNotEmpty()) {
                                val targetDevice = peers.firstOrNull() 
                                if (targetDevice != null) {
                                    if (isP2PConnectionPending) {
                                        Log.d("DataDownload", "Connection already pending")
                                        return
                                    }
                                    
                                    if (targetDevice.status == WifiP2pDevice.CONNECTED) {
                                        Log.i("DataDownload", "Device already connected")
                                        wifiP2pManager.requestConnectionInfo()
                                        return
                                    }
                                    if (targetDevice.status == WifiP2pDevice.INVITED) {
                                        Log.i("DataDownload", "Device invited, waiting...")
                                        return
                                    }

                                    Log.i("DataDownload", "Connecting to: ${targetDevice.deviceName}")
                                    showPopup("P2P Found", "Found ${targetDevice.deviceName}. Connecting...")
                                    
                                    isP2PConnectionPending = true
                                    
                                    wifiP2pManager.connect(targetDevice) { success ->
                                        if (!success) {
                                            showDownloadError("Failed to initiate connection")
                                            isP2PConnectionPending = false
                                        }
                                    }
                                }
                            }
                        }
                        
                        override fun onThisDeviceChanged(device: WifiP2pDevice) {}
                        
                        override fun onConnected(info: WifiP2pInfo) {
                            Log.i("DataDownload", "P2P connected: groupFormed=${info.groupFormed}")
                            
                            if (info.groupFormed) {
                                var targetIp: String? = null
                                if (info.isGroupOwner) {
                                    Log.i("DataDownload", "Device is GO. Finding Client IP...")
                                    showPopup("P2P Role", "Phone is Host. Finding glasses...")
                                    
                                    CoroutineScope(Dispatchers.IO).launch {
                                        var clientIp: String? = null
                                        var retry = 0
                                        while (clientIp == null && retry < 15) {
                                            clientIp = wifiP2pManager.getClientIp()
                                            if (clientIp == null) delay(1000)
                                            retry++
                                        }
                                        
                                        if (clientIp != null) {
                                            Log.i("DataDownload", "Found Client IP: $clientIp")
                                            withContext(Dispatchers.Main) {
                                                processConnection(clientIp)
                                            }
                                        } else {
                                            val scannedIp = com.sdk.glassessdksample.ui.wifi.p2p.NetworkScanner.findGlassesIp()
                                            if (scannedIp != null) {
                                                withContext(Dispatchers.Main) { processConnection(scannedIp) }
                                            } else {
                                                withContext(Dispatchers.Main) { processConnection(null) }
                                            }
                                        }
                                    }
                                    return 
                                } else {
                                     val goAddress = info.groupOwnerAddress?.hostAddress
                                     targetIp = goAddress ?: "192.168.49.1"
                                }

                                if (targetIp != null) {
                                    showPopup("P2P Connected", "IP: $targetIp")
                                    processConnection(targetIp)
                                } else {
                                    processConnection(null)
                                }
                           }
                        }
                        
                        override fun onDisconnected() {
                            Log.i("DataDownload", "P2P disconnected")
                            isP2PConnectionPending = false
                        }
                        
                        override fun onPeerDiscoveryStarted() {}
                        override fun onPeerDiscoveryFailed(reason: Int) {}
                        override fun onConnectRequestSent() {}
                        override fun onConnectRequestFailed(reason: Int) {}
                        override fun connecting() {}
                        override fun cancelConnect() {}
                        override fun cancelConnectFail(reason: Int) {}
                        override fun retryAlsoFailed() {}
                    })
                    
                } finally {
                    // Cleanup if needed
                }
                
            } catch (e: Exception) {
                Log.e("DataDownload", "Error: ${e.message}", e)
            }
        }
    }

    private fun processConnection(ip: String?) {
        if (ip != null) {
            showPopup("P2P Connected", "Target IP: $ip. Starting download...")
            runOnUiThread { downloadMediaList(ip) }
        } else {
            showPopup("Scan Failed", "Could not find glasses IP.")
        }
    }
    
    private fun downloadMediaList(deviceIp: String) {
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val url = "http://$deviceIp/files/media.config"
                Log.i("DataDownload", "Downloading media list from: $url")
                
                val connection = URL(url).openConnection() as HttpURLConnection
                connection.requestMethod = "GET"
                connection.connectTimeout = 10000
                connection.readTimeout = 30000
                
                if (connection.responseCode == HttpURLConnection.HTTP_OK) {
                    val content = connection.inputStream.bufferedReader().use { it.readText() }
                    Log.i("DataDownload", "Media config received")
                    parseMediaList(content, deviceIp)
                    
                    withContext(Dispatchers.Main) {
                        showDownloadSuccess("Media list downloaded")
                    }
                } else {
                    withContext(Dispatchers.Main) {
                        showDownloadError("Failed: ${connection.responseCode}")
                    }
                }
                
                connection.disconnect()
            } catch (e: Exception) {
                Log.e("DataDownload", "Error: ${e.message}", e)
                withContext(Dispatchers.Main) {
                    showDownloadError("Download failed: ${e.message}")
                }
            }
        }
    }
    
    private fun isValidMediaFile(filename: String): Boolean {
        return filename.endsWith(".jpg", ignoreCase = true) || 
               filename.endsWith(".jpeg", ignoreCase = true) ||
               filename.endsWith(".mp4", ignoreCase = true) ||
               filename.endsWith(".avi", ignoreCase = true) ||
               filename.endsWith(".wav", ignoreCase = true) ||
               filename.endsWith(".aac", ignoreCase = true) ||
               filename.endsWith(".mp3", ignoreCase = true) ||
               filename.endsWith(".opus", ignoreCase = true)
    }

    private suspend fun parseMediaList(content: String, deviceIp: String) {
        Log.i("DataDownload", "Parsing media list...")
        
        try {
            val lines = content.trim().split("\n")
            val mediaFiles = mutableListOf<String>()
            
            lines.forEach { line ->
                val trimmedLine = line.trim()
                if (trimmedLine.isNotEmpty() && isValidMediaFile(trimmedLine)) {
                    mediaFiles.add(trimmedLine)
                }
            }
            
            Log.i("DataDownload", "Found ${mediaFiles.size} media files")
            
            if (mediaFiles.isNotEmpty()) {
                downloadAllMediaFiles(mediaFiles, deviceIp)
            } else {
                withContext(Dispatchers.Main) {
                    showDownloadError("No media files found")
                }
            }
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Parse error: ${e.message}", e)
        }
    }
    
    private suspend fun downloadAllMediaFiles(mediaFiles: List<String>, deviceIp: String) {
        withContext(Dispatchers.IO) {
            Log.i("DataDownload", "Downloading ${mediaFiles.size} files...")
            withContext(Dispatchers.Main) {
                showPopup("Downloading", "Found ${mediaFiles.size} files...")
            }
            
            var successCount = 0
            var failCount = 0
            
            for ((index, fileName) in mediaFiles.withIndex()) {
                try {
                    val success = downloadSingleMediaFile(fileName, deviceIp)
                    if (success) successCount++ else failCount++
                    delay(500)
                } catch (e: Exception) {
                    failCount++
                }
            }
            
            withContext(Dispatchers.Main) {
                if (failCount == 0) {
                    showDownloadSuccess("All $successCount files downloaded!")
                    // Refresh gallery
                    galleryFragment?.let { 
                        if (it.isVisible) it.onResume()
                    }
                } else {
                    showDownloadError("$successCount successful, $failCount failed")
                }
            }
        }
    }
    
    private suspend fun downloadSingleMediaFile(fileName: String, deviceIp: String): Boolean {
        return try {
            val url = "http://$deviceIp/files/$fileName"
            val connection = URL(url).openConnection() as HttpURLConnection
            connection.requestMethod = "GET"
            connection.connectTimeout = 10000
            connection.readTimeout = 30000
            
            if (connection.responseCode == HttpURLConnection.HTTP_OK) {
                val inputStream = connection.inputStream
                val file = File(getExternalFilesDir("DCIM"), fileName)
                val outputStream = FileOutputStream(file)
                
                val buffer = ByteArray(8192)
                var bytesRead: Int
                while (inputStream.read(buffer).also { bytesRead = it } != -1) {
                    outputStream.write(buffer, 0, bytesRead)
                }
                
                outputStream.close()
                inputStream.close()
                
                Log.i("DataDownload", "Downloaded: $fileName")
                true
            } else {
                false
            }
        } catch (e: Exception) {
            Log.e("DataDownload", "Error downloading $fileName: ${e.message}")
            false
        }
    }

    // ==================== UI Helpers ====================
    
    private fun showPopup(title: String, message: String) {
        runOnUiThread {
            if (!isFinishing && !isDestroyed) {
                AlertDialog.Builder(this)
                    .setTitle(title)
                    .setMessage(message)
                    .setPositiveButton("OK", null)
                    .show()
            }
        }
    }
    
    private fun showDownloadSuccess(message: String) {
        runOnUiThread {
            Toast.makeText(this, "✅ $message", Toast.LENGTH_LONG).show()
        }
    }
    
    private fun showDownloadError(message: String) {
        runOnUiThread {
            Toast.makeText(this, "❌ $message", Toast.LENGTH_LONG).show()
        }
    }

    // ==================== Device Notifications ====================
    
    inner class MyDeviceNotifyListener : GlassesDeviceNotifyListener() {

        @RequiresApi(Build.VERSION_CODES.O)
        override fun parseData(cmdType: Int, response: GlassesDeviceNotifyRsp) {
            when (response.loadData[6].toInt()) {
                // Battery report
                0x05 -> {
                    val battery = response.loadData[7].toInt()
                    val charging = response.loadData[8].toInt() == 1
                    
                    // Update Stream fragment
                    runOnUiThread {
                        streamFragment?.updateBatteryLevel(battery, charging)
                    }
                    
                    Log.i("Battery", "Level: $battery%, Charging: $charging")
                }
                // Shortcut ID / AI Capture
                0x02 -> {
                    if (response.loadData.size > 9 && response.loadData[9].toInt() == 0x02) {
                        // AI intent detected
                    }
                    LargeDataHandler.getInstance().getPictureThumbnails { cmdType, success, data ->
                        if (success) {
                            runOnUiThread {
                                showPopup("AI Capture", "Image received!")
                            }
                        }
                    }
                }
                // Microphone
                0x03 -> {
                    if (response.loadData[7].toInt() == 1) {
                        Log.i("Glasses", "Microphone started")
                    }
                }
                // OTA progress
                0x04 -> {
                    try {
                        val download = response.loadData[7].toInt()
                        val soc = response.loadData[8].toInt()
                        val nor = response.loadData[9].toInt()
                        Log.i("OTA", "Download: $download, SOC: $soc, NOR: $nor")
                    } catch (e: Exception) {}
                }
                // Volume change
                0x12 -> {
                    Log.i("Volume", "Volume changed")
                }
            }
        }
    }
    
    private fun getIpViaBle(callback: (String?) -> Unit) {
        try {
            bleDiscoveredIp = null
            val cmd = byteArrayOf(0x02, 0x01, 0x04)
            Log.i("DataDownload", "Sending BLE Command: 02 01 04")
            
            LargeDataHandler.getInstance().glassesControl(cmd) { _, it ->
                 if (it.errorCode == 0) {
                     Log.i("DataDownload", "BLE Command sent successfully")
                 }
            }
            
            CoroutineScope(Dispatchers.Main).launch {
                delay(2000)
                callback(bleDiscoveredIp)
            }
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Error sending BLE command", e)
            callback(null)
        }
    }
}