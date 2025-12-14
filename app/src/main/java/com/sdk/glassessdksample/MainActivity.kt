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
import androidx.annotation.RequiresApi
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.hjq.permissions.OnPermissionCallback
import com.hjq.permissions.XXPermissions
import com.oudmon.ble.base.bluetooth.BleOperateManager
import com.oudmon.ble.base.bluetooth.DeviceManager
import com.oudmon.ble.base.communication.LargeDataHandler
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyListener
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyRsp
import com.sdk.glassessdksample.databinding.AcitivytMainBinding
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

class MainActivity : AppCompatActivity() {
    private lateinit var binding: AcitivytMainBinding
    private val deviceNotifyListener by lazy { MyDeviceNotifyListener() }
    
    // Shared variable to store IP found via BLE
    private var bleDiscoveredIp: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = AcitivytMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        initView()
    }
    inner class PermissionCallback : OnPermissionCallback {
        override fun onGranted(permissions: MutableList<String>, all: Boolean) {
            if (!all) {

            }else{
                startKtxActivity<DeviceBindActivity>()
            }
        }

        override fun onDenied(permissions: MutableList<String>, never: Boolean) {
            super.onDenied(permissions, never)
            if(never){
                XXPermissions.startPermissionActivity(this@MainActivity, permissions);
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
        }
        if (!hasBluetooth(this)) {
            requestBluetoothPermission(this, BluetoothPermissionCallback())
        }

        requestAllPermission(this, OnPermissionCallback { permissions, all ->  })
    }

    inner class BluetoothPermissionCallback : OnPermissionCallback {
        override fun onGranted(permissions: MutableList<String>, all: Boolean) {
            if (!all) {

            }
        }

        override fun onDenied(permissions: MutableList<String>, never: Boolean) {
            super.onDenied(permissions, never)
            if (never) {
                XXPermissions.startPermissionActivity(this@MainActivity, permissions)
            }
        }

    }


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

    private fun initView() {
        setOnClickListener(
            binding.btnScan,
            binding.btnConnect,
            binding.btnDisconnect,
            binding.btnAddListener,
            binding.btnSetTime,
            binding.btnVersion,
            binding.btnCamera,
            binding.btnVideo,
            binding.btnRecord,
            binding.btnThumbnail,
            binding.btnBt,
            binding.btnBattery,
            binding.btnVolume,
            binding.btnMediaCount,
            binding.btnDataDownload,
            binding.btnGallery
        ) {
            when (this) {
                binding.btnScan -> {
                    requestLocationPermission(this@MainActivity, PermissionCallback())
                }

                binding.btnConnect -> {
                    BleOperateManager.getInstance()
                        .connectDirectly(DeviceManager.getInstance().deviceAddress)
                }

                binding.btnDisconnect -> {
                    BleOperateManager.getInstance().unBindDevice()
                }

                binding.btnAddListener -> {
                    LargeDataHandler.getInstance().addOutDeviceListener(100, deviceNotifyListener)
                    showPopup("Listener", "Registered device listener. Battery updates enabled.")
                }

                binding.btnSetTime -> {
                    Log.i("setTime", "setTime"+BleOperateManager.getInstance().isConnected)
                    LargeDataHandler.getInstance().syncTime { _, _ -> 
                         showPopup("Set Time", "Time sync command sent")
                    }
                }

                binding.btnVersion -> {
                    LargeDataHandler.getInstance().syncDeviceInfo { _, response ->
                        if (response != null) {
                            val info = "WiFi FW: ${response.wifiFirmwareVersion}\n" +
                                      "WiFi HW: ${response.wifiHardwareVersion}\n" +
                                      "FW Ver: ${response.firmwareVersion}"
                            showPopup("Device Info", info)
                        } else {
                            showPopup("Device Info", "Failed to get device info")
                        }
                    }
                }

                binding.btnCamera -> {
                    LargeDataHandler.getInstance().glassesControl(
                        byteArrayOf(0x02, 0x01, 0x01)
                    ) { _, it ->
                        if (it.dataType == 1 && it.errorCode == 0) {
                            showPopup("Camera", "Photo command executed successfully")
                        } else {
                            showPopup("Camera", "Failed to execute photo command")
                        }
                    }
                }

                binding.btnVideo -> {
                    //videoStart  true start recording   false stop recording
                    val videoStart=true
                    val value = if (videoStart) 0x02 else 0x03
                    LargeDataHandler.getInstance().glassesControl(
                        byteArrayOf(0x02, 0x01, value.toByte())
                    ) { _, it ->
                        if (it.dataType == 1) {
                            if (it.errorCode == 0) {
                                showPopup("Video", "Command executed successfully")
                            } else {
                                showPopup("Video", "Failed to execute video command")
                            }
                        }
                    }
                }

                binding.btnRecord -> {
                    //recordStart  true start recording   false stop recording
                    val recordStart=true
                    val value = if (recordStart) 0x08 else 0x0c
                    LargeDataHandler.getInstance().glassesControl(
                        byteArrayOf(0x02, 0x01, value.toByte())
                    ) { _, it ->
                        if (it.dataType == 1) {
                            if (it.errorCode == 0) {
                                showPopup("Audio", "Command executed successfully")
                            } else {
                                showPopup("Audio", "Failed to execute audio command")
                            }
                        }
                    }
                }

                binding.btnThumbnail -> {
                    //thumbnailSize  0..6
                    val thumbnailSize=0x02
                    LargeDataHandler.getInstance().glassesControl(
                        byteArrayOf(
                            0x02,
                            0x01,
                            0x06,
                            thumbnailSize.toByte(),
                            thumbnailSize.toByte(),
                            0x02
                        )
                    ) { _, it ->
                        if (it.dataType == 1) {
                            if (it.errorCode == 0) {
                                when (it.workTypeIng) {
                                    2 -> {
                                        //Glasses are recording video
                                    }
                                    4 -> {
                                        //Glasses are in transfer mode
                                    }
                                    5 -> {
                                        //Glasses are in OTA mode
                                    }
                                    1, 6 ->{
                                        //Glasses are in photo mode
                                    }
                                    7 -> {
                                        //Glasses are in AI dialogue
                                    }
                                    8 ->{
                                        //Glasses are in recording audio mode
                                    }
                                }
                            } else {
                                //Trigger AI photo, reporting thumbnail will receive reporting command
                            }
                        }
                    }
                }

                binding.btnBt -> {
                    //BT scan
                    BleOperateManager.getInstance().classicBluetoothStartScan()
                    showPopup("Bluetooth", "Started Bluetooth Scan")

                }
                binding.btnBattery -> {
                    //Add battery listener
                    // LargeDataHandler.getInstance().addBatteryCallBack("init") { _, response -> }
                    //Battery
                    LargeDataHandler.getInstance().syncBattery()
                    showPopup("Battery", "Requested Battery Sync")
                }
                binding.btnVolume ->{
                    //Read volume control
                    LargeDataHandler.getInstance().getVolumeControl { _, response ->
                        if (response != null) {
                            val volInfo = "Music: ${response.currVolumeMusic}/${response.maxVolumeMusic}\n" +
                                         "Call: ${response.currVolumeCall}/${response.maxVolumeCall}\n" +
                                         "System: ${response.currVolumeSystem}/${response.maxVolumeSystem}"
                            showPopup("Volume", volInfo)
                        }
                    }
                }
                binding.btnMediaCount ->{
                    LargeDataHandler.getInstance().glassesControl(byteArrayOf(0x02, 0x04)) { _, it ->
                        if (it.dataType == 4) {
                            val mediaCount = it.imageCount + it.videoCount + it.recordCount
                            showPopup("Media Count", "Total Media: $mediaCount\n(Images: ${it.imageCount}, Videos: ${it.videoCount}, Audio: ${it.recordCount})")
                        }
                    }
                }
                binding.btnDataDownload -> {
                    // 检查并请求必要的权限
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        // Android 13+ requires NEARBY_WIFI_DEVICES permission
                        requestNearbyWifiDevicesPermission(this@MainActivity, object : OnPermissionCallback {
                            override fun onGranted(permissions: MutableList<String>, all: Boolean) {
                                if (all) {
                                    // Start BLE+WiFi P2P data download
                                    startDataDownload()
                                }
                            }

                            override fun onDenied(permissions: MutableList<String>, never: Boolean) {
                                super.onDenied(permissions, never)
                                if (never) {
                                    XXPermissions.startPermissionActivity(this@MainActivity, permissions)
                                }
                            }
                        })
                    } else {
                        // Android 12 and below start download directly
                        startDataDownload()
                    }
                }
                binding.btnGallery -> {
                    val intent = Intent(this@MainActivity, com.sdk.glassessdksample.ui.gallery.GalleryActivity::class.java)
                    startActivity(intent)
                }
            }
        }
    }

    private var isP2PConnectionPending = false

    private fun startDataDownload() {
        // Reset state
        isP2PConnectionPending = false

        Log.i("DataDownload", "Starting BLE+WiFi P2P data download...")
        
        // Check Bluetooth connection status
        if (!BleOperateManager.getInstance().isConnected) {
            Log.e("DataDownload", "Bluetooth not connected. Please connect to glasses first.")
            showDownloadError("Bluetooth not connected")
            return
        }
        
        // Check necessary permissions
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (!XXPermissions.isGranted(this, "android.permission.NEARBY_WIFI_DEVICES")) {
                Log.e("DataDownload", "NEARBY_WIFI_DEVICES permission not granted")
                return
            }
        }
        
        // Start P2P connection and data download
        CoroutineScope(Dispatchers.IO).launch {
            try {
                // 1. Get glasses IP address via BLE (User provided command: 02 01 04)
                Log.i("DataDownload", "Attempting to get IP via BLE command '02 01 04'...")
                getIpViaBle { bleIp ->
                    if (bleIp != null) {
                       Log.i("DataDownload", "Got IP from BLE: $bleIp. Saving for connection...")
                       showPopup("BLE IP Found", "Glass reported IP: $bleIp")
                    } else {
                       Log.w("DataDownload", "Failed to get IP via BLE. Will use P2P Discovery.")
                    }
                }

                Log.i("DataDownload", "Starting P2P discovery/group creation...")
                
                // 2. Establish WiFi P2P connection - Use new WifiP2pManagerSingleton
                val wifiP2pManager = WifiP2pManagerSingleton.getInstance(this@MainActivity)
                val receiver = wifiP2pManager.registerReceiver()
                
                try {
                    // Add callback listener
                    wifiP2pManager.addCallback(object : WifiP2pManagerSingleton.WifiP2pCallback {
                        override fun onWifiP2pEnabled() {
                            Log.i("DataDownload", "WiFi P2P enabled. Starting Peer Discovery...")
                            showPopup("P2P Waking Up", "Discovering nearby devices...")
                            
                            // Discover Peers
                            wifiP2pManager.discoverPeers { discoverySuccess ->
                                if (discoverySuccess) {
                                    Log.i("DataDownload", "Discovery started. Waiting for peers...")
                                    showPopup("P2P Discovery", "Searching for glasses...")
                                } else {
                                    Log.e("DataDownload", "Discovery failed to start")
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
                                    // Check if we are already dealing with a connection
                                    if (isP2PConnectionPending) {
                                        Log.d("DataDownload", "Connection already pending, skipping new request.")
                                        return
                                    }
                                    
                                    // Check if already connected or invited
                                    if (targetDevice.status == WifiP2pDevice.CONNECTED) {
                                        Log.i("DataDownload", "Device already connected. Requesting connection info...")
                                        showPopup("P2P Status", "Already connected. Optimizing...")
                                        // Request connection info immediately since we are already connected
                                        wifiP2pManager.requestConnectionInfo()
                                        return
                                    }
                                    if (targetDevice.status == WifiP2pDevice.INVITED) {
                                        Log.i("DataDownload", "Device invited, waiting for acceptance...")
                                        return
                                    }

                                    Log.i("DataDownload", "Attempting connection to: ${targetDevice.deviceName}")
                                    showPopup("P2P Found", "Found ${targetDevice.deviceName}. Connecting...")
                                    
                                    // Mark as pending
                                    isP2PConnectionPending = true
                                    
                                    wifiP2pManager.connect(targetDevice) { success ->
                                        if (success) {
                                            Log.i("DataDownload", "Connection init success")
                                            // Keep pending true, wait for onConnected or onDisconnected
                                        } else {
                                            Log.e("DataDownload", "Connection init failed")
                                            showDownloadError("Failed to initiate connection")
                                            isP2PConnectionPending = false
                                        }
                                    }
                                }
                            }
                        }
                        
                        override fun onThisDeviceChanged(device: WifiP2pDevice) {
                            Log.i("DataDownload", "This device changed: ${device.deviceName} - ${device.status}")
                        }
                        
                        override fun onConnected(info: WifiP2pInfo) {
                            Log.i("DataDownload", "P2P connected: groupFormed=${info.groupFormed}, isGroupOwner=${info.isGroupOwner}")
                            
                            if (info.groupFormed) {
                                var targetIp: String? = null
                                if (info.isGroupOwner) {
                                    // I am GO. Need to find the Client (Glasses) IP.
                                    Log.i("DataDownload", "Device is GO. Attempting to find Client IP via ARP...")
                                    showPopup("P2P Role", "Phone is Host. Finding glasses...")
                                    
                                    // Use ARP Table lookup (retry loop)
                                    CoroutineScope(Dispatchers.IO).launch {
                                        var clientIp: String? = null
                                        var retry = 0
                                        while (clientIp == null && retry < 15) {
                                            clientIp = wifiP2pManager.getClientIp()
                                            if (clientIp == null) delay(1000)
                                            retry++
                                        }
                                        
                                        if (clientIp != null) {
                                            Log.i("DataDownload", "Found Client IP via ARP: $clientIp")
                                            targetIp = clientIp
                                            withContext(Dispatchers.Main) {
                                                processConnection(targetIp)
                                            }
                                        } else {
                                            Log.w("DataDownload", "Failed to find Client IP via ARP.")
                                             // Explicitly trigger Deep Scan
                                             val scannedIp = com.sdk.glassessdksample.ui.wifi.p2p.NetworkScanner.findGlassesIp()
                                             if (scannedIp != null) {
                                                 Log.i("DataDownload", "Found Client IP via Deep Scan: $scannedIp")
                                                 withContext(Dispatchers.Main) { processConnection(scannedIp) }
                                             } else {
                                                 Log.e("DataDownload", "Deep Scan also failed.")
                                                 withContext(Dispatchers.Main) { processConnection(null) }
                                             }
                                        }
                                    }
                                    // Return here, as we are waiting for async ARP lookup
                                    return 
                                } else {
                                    // I am Client! The Group Owner is the Glasses.
                                    // Use standard Gateway IP
                                     val goAddress = info.groupOwnerAddress?.hostAddress
                                     Log.i("DataDownload", "Device is Client. GO Address: $goAddress")
                                     
                                     if (goAddress != null) {
                                         targetIp = goAddress
                                     } else {
                                         Log.w("DataDownload", "Client mode but GO Address is null. Defaulting to 192.168.49.1")
                                         targetIp = "192.168.49.1"
                                     }
                                }

                                if (targetIp != null) {
                                    Log.i("DataDownload", "Target IP confirmed: $targetIp")
                                    showPopup("P2P Connected", "Connected! IP: $targetIp")
                                    processConnection(targetIp)
                                } else {
                                    Log.w("DataDownload", "IP not found immediately...")
                                    // If we are client but IP is null (rare), try scanner
                                    processConnection(null)
                                }
                           }
                        }
                        
                        override fun onDisconnected() {
                            Log.i("DataDownload", "P2P disconnected")
                            isP2PConnectionPending = false
                        }
                        
                        override fun onPeerDiscoveryStarted() {
                            Log.i("DataDownload", "Peer discovery started")
                        }
                        
                        override fun onPeerDiscoveryFailed(reason: Int) {
                            Log.e("DataDownload", "Peer discovery failed: $reason")
                        }
                        
                        override fun onConnectRequestSent() {
                            Log.i("DataDownload", "Connect request sent")
                        }
                        
                        override fun onConnectRequestFailed(reason: Int) {
                            Log.e("DataDownload", "Connect request failed: $reason")
                        }
                        
                        override fun connecting() {
                            Log.i("DataDownload", "Connecting to P2P device...")
                        }
                        
                        override fun cancelConnect() {
                            Log.i("DataDownload", "P2P connection cancelled")
                        }
                        
                        override fun cancelConnectFail(reason: Int) {
                            Log.e("DataDownload", "Cancel connect failed: $reason")
                        }
                        
                        override fun retryAlsoFailed() {
                            Log.e("DataDownload", "P2P connection retry failed")
                        }
                    }) // End callback
                    
                } finally {
                    // Cleanup if needed
                }
                
            } catch (e: Exception) {
                Log.e("DataDownload", "Error during data download: ${e.message}", e)
            }
        }
    }

    private fun processConnection(ip: String?) {
        if (ip != null) {
            showPopup("P2P Connected", "Target IP: $ip. Starting download...")
            runOnUiThread { downloadMediaList(ip) }
        } else {
            Log.w("DataDownload", "IP Invalid")
            showPopup("Scan Failed", "Could not find glasses IP.")
        }
    }
    
    // private fun getDeviceIpFromBLE(): String? { ... } // Removed hardcoded IP logic
    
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
                    val inputStream = connection.inputStream
                    val content = inputStream.bufferedReader().use { it.readText() }
                    
                    // Show downloaded content
                    Log.i("DataDownload", "=== MEDIA CONFIG CONTENT ===")
                    Log.i("DataDownload", content)
                    Log.i("DataDownload", "=== END MEDIA CONFIG ===")
                    
                    // Parse media file list
                    parseMediaList(content, deviceIp)
                    
                    withContext(Dispatchers.Main) {
                        showDownloadSuccess("Media list downloaded successfully")
                    }
                } else {
                    Log.e("DataDownload", "Failed to download media list. Response code: ${connection.responseCode}")
                    withContext(Dispatchers.Main) {
                        showDownloadError("Failed to download media list. Response code: ${connection.responseCode}")
                    }
                }
                
                connection.disconnect()
            } catch (e: Exception) {
                Log.e("DataDownload", "Error downloading media list: ${e.message}", e)
                withContext(Dispatchers.Main) {
                    when (e) {
                        is java.io.IOException -> {
                            if (e.message?.contains("Cleartext HTTP traffic") == true) {
                                showDownloadError("Network security blocked HTTP connection. Please check app settings.")
                            } else if (e.message?.contains("Failed to connect") == true) {
                                showDownloadError("Cannot connect to glasses device. Please ensure P2P connection is established.")
                            } else {
                                showDownloadError("Network error: ${e.message}")
                            }
                        }
                        else -> showDownloadError("Download failed: ${e.message}")
                    }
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
               filename.endsWith(".avi", ignoreCase = true) ||
               filename.endsWith(".wav", ignoreCase = true) ||
               filename.endsWith(".aac", ignoreCase = true) ||
               filename.endsWith(".mp3", ignoreCase = true) ||
               filename.endsWith(".opus", ignoreCase = true)
    }

    private suspend fun parseMediaList(content: String, deviceIp: String) {
        // Parse media config content - this is a text file containing file list
        Log.i("DataDownload", "Parsing media list content...")
        
        // DEBUG: Show media config content to user
        withContext(Dispatchers.Main) {
            AlertDialog.Builder(this@MainActivity)
                .setTitle("Debug: Media Config")
                .setMessage("Content:\n$content")
                .setPositiveButton("OK", null)
                .show()
        }
        
        try {
            // Split by line, each line should be a filename
            val lines = content.trim().split("\n")
            val jpgFiles = mutableListOf<String>()
            
            lines.forEach { line ->
                val trimmedLine = line.trim()
                if (trimmedLine.isNotEmpty()) {
                    // Check if it's a media file (JPG, MP4, WAV)
                    if (isValidMediaFile(trimmedLine)) {
                        jpgFiles.add(trimmedLine)
                        Log.i("DataDownload", "Found Media file: $trimmedLine")
                    } else {
                        Log.i("DataDownload", "Found non-JPG file: $trimmedLine")
                    }
                }
            }
            
            Log.i("DataDownload", "Total JPG files found: ${jpgFiles.size}")
            
            if (jpgFiles.isNotEmpty()) {
                // Start downloading all media files
                downloadAllMediaFiles(jpgFiles, deviceIp)
            } else {
                Log.w("DataDownload", "No media files found in media.config")
                withContext(Dispatchers.Main) {
                    showDownloadError("No media files found in media.config")
                }
            }
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Error parsing media list: ${e.message}", e)
            withContext(Dispatchers.Main) {
                showDownloadError("Failed to parse media list: ${e.message}")
            }
        }
    }
    
    private suspend fun downloadAllMediaFiles(mediaFiles: List<String>, deviceIp: String) {
        withContext(Dispatchers.IO) {
            Log.i("DataDownload", "Starting download of ${mediaFiles.size} files...")
            withContext(Dispatchers.Main) {
                showPopup("Downloading", "Found ${mediaFiles.size} files. Downloading...")
            }
            
            var successCount = 0
            var failCount = 0
            
            for ((index, fileName) in mediaFiles.withIndex()) {
                try {
                    Log.i("DataDownload", "Downloading file ${index + 1}/${mediaFiles.size}: $fileName")
                    
                    val success = downloadSingleMediaFile(fileName, deviceIp)
                    if (success) {
                        successCount++
                        Log.i("DataDownload", "✓ Successfully downloaded: $fileName")
                    } else {
                        failCount++
                        Log.e("DataDownload", "✗ Failed to download: $fileName")
                    }
                    
                    // Add small delay to avoid too fast requests
                    delay(500)
                    
                } catch (e: Exception) {
                    failCount++
                    Log.e("DataDownload", "Error downloading $fileName: ${e.message}", e)
                }
            }
            
            // Show final result
            val message = "Download completed: $successCount successful, $failCount failed"
            Log.i("DataDownload", message)
            
            withContext(Dispatchers.Main) {
                if (failCount == 0) {
                    showDownloadSuccess("All $successCount files downloaded successfully!")
                } else {
                    showDownloadError("Download completed with errors: $successCount successful, $failCount failed")
                }
            }
        }
    }
    
    private suspend fun downloadSingleMediaFile(fileName: String, deviceIp: String): Boolean {
        return try {
            // val deviceIp = getDeviceIpFromBLE() ?: return false
            val url = "http://$deviceIp/files/$fileName"
            Log.i("DataDownload", "Downloading: $url")
            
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
                var totalBytes = 0L
                
                while (inputStream.read(buffer).also { bytesRead = it } != -1) {
                    outputStream.write(buffer, 0, bytesRead)
                    totalBytes += bytesRead
                }
                
                outputStream.close()
                inputStream.close()
                
                Log.i("DataDownload", "File downloaded: $fileName (${totalBytes} bytes)")
                
                
                // Save to album
                saveToAlbum(file, fileName)
                
                // Add a small delay to ensure file handle is released on server
                delay(500)
                
                // Try to delete file from device after successful download
                try {
                    deleteFileFromDevice(fileName, deviceIp)
                } catch (e: Exception) {
                    Log.w("DataDownload", "Failed to delete $fileName from device: ${e.message}")
                }
                
                true
            } else {
                Log.e("DataDownload", "Failed to download $fileName. Response code: ${connection.responseCode}")
                false
            }
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Error downloading $fileName: ${e.message}", e)
            false
        }
    }

    private suspend fun deleteFileFromDevice(fileName: String, deviceIp: String) {
        // Attempt HTTP DELETE
        try {
            val url = "http://$deviceIp/files/$fileName"
            val connection = URL(url).openConnection() as HttpURLConnection
            connection.requestMethod = "DELETE"
            connection.connectTimeout = 10000 // Increased timeout
            connection.readTimeout = 10000 
            connection.connect()
            
            val responseCode = connection.responseCode
            Log.i("DataDownload", "Delete request for $fileName: $responseCode")
            
            if (responseCode != 200 && responseCode != 204) {
                 withContext(Dispatchers.Main) {
                     Toast.makeText(this@MainActivity, "Delete failed: $responseCode", Toast.LENGTH_SHORT).show()
                 }
            } else {
                 withContext(Dispatchers.Main) {
                     Toast.makeText(this@MainActivity, "Deleted: $fileName", Toast.LENGTH_SHORT).show()
                 }
            }
            connection.disconnect()
        } catch (e: Exception) {
            Log.w("DataDownload", "Error sending DELETE request: ${e.message}")
            withContext(Dispatchers.Main) {
                 Toast.makeText(this@MainActivity, "Delete error: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun saveToAlbum(file: File, fileName: String) {
        try {
            // Save file info to album database
            val albumInfo = mapOf(
                "fileName" to fileName,
                "filePath" to file.absolutePath,
                "fileDate" to "2025-08-18",
                "fileType" to 1,
                "timestamp" to System.currentTimeMillis(),
                "mac" to "71:33:1D:2C:CF:A0"
            )
            
            Log.i("DataDownload", "Album info: $albumInfo")
            // TODO: Implement logic to save to album database
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Error saving to album: ${e.message}", e)
        }
    }
    
    private fun showDownloadSuccess(message: String) {
        // Show success message to user
        Log.i("DataDownload", "SUCCESS: $message")
        runOnUiThread {
            AlertDialog.Builder(this)
                .setTitle("Success")
                .setMessage(message)
                .setPositiveButton("OK", null)
                .show()
        }
    }
    
    private fun showDownloadError(message: String) {
        // Show error message to user
        Log.e("DataDownload", "ERROR: $message")
        runOnUiThread {
            AlertDialog.Builder(this)
                .setTitle("Error")
                .setMessage(message)
                .setPositiveButton("OK", null)
                .show()
        }
    }

    private fun testConnection(deviceIp: String): Boolean {
        Log.i("DataDownload", "Testing connection to $deviceIp...")
        try {
            // Try connecting to actual media config file
            val url = URL("http://$deviceIp/files/media.config")
            val connection = url.openConnection() as HttpURLConnection
            connection.requestMethod = "GET"
            connection.connectTimeout = 5000 // Connect timeout
            connection.readTimeout = 5000 // Read timeout
            
            val responseCode = connection.responseCode
            Log.i("DataDownload", "Connection test response code: $responseCode")
            
            if (responseCode == HttpURLConnection.HTTP_OK) {
                // Try reading a small part to confirm connection available
                val inputStream = connection.inputStream
                val buffer = ByteArray(1024)
                val bytesRead = inputStream.read(buffer)
                inputStream.close()
                
                Log.i("DataDownload", "Connection test successful - read $bytesRead bytes")
                return true
            }
            
            return false
        } catch (e: Exception) {
            Log.e("DataDownload", "Connection test failed: ${e.message}", e)
            return false
        }
    }

    inner class MyDeviceNotifyListener : GlassesDeviceNotifyListener() {

        @RequiresApi(Build.VERSION_CODES.O)
        override fun parseData(cmdType: Int, response: GlassesDeviceNotifyRsp) {
            when (response.loadData[6].toInt()) {
                //Glasses battery report
                0x05 -> {
                    //Current battery
                    val battery = response.loadData[7].toInt()
                    //Is charging
                    val charging = response.loadData[8].toInt()
                    showPopup("Battery Event", "Battery: $battery%\nCharging: ${if (charging == 1) "Yes" else "No"}")
                }
                //Glasses shortcut ID
                0x02 -> {
                    if (response.loadData.size > 9 && response.loadData[9].toInt() == 0x02) {
                        //Intent to set: eg "What is in front of me", content in picture
                    }
                    //Get picture thumbnail
                    LargeDataHandler.getInstance().getPictureThumbnails { cmdType, success, data ->
                        //Please save data to path, jpg image
                        if (success) {
                            runOnUiThread {
                                AlertDialog.Builder(this@MainActivity)
                                    .setTitle("AI Capture")
                                    .setMessage("Image received successfully!")
                                    .setPositiveButton("OK", null)
                                    .show()
                            }
                        }
                    }
                }

                0x03 -> {
                    if (response.loadData[7].toInt() == 1) {
                        //Glasses start microphone to speak
                    }
                }
                //ota upgrade
                0x04 -> {
                    try {
                        val download = response.loadData[7].toInt()
                        val soc = response.loadData[8].toInt()
                        val nor = response.loadData[9].toInt()
                        //download: firmware download progress, soc: download progress, nor: upgrade progress
                    } catch (e: Exception) {
                        e.printStackTrace()
                    }
                }

                0x0c -> {
                    //Glasses trigger pause event, voice broadcast
                    if (response.loadData[7].toInt() == 1) {
                        //to do
                    }
                }

                0x0d -> {
                    //Unbind APP event
                    if (response.loadData[7].toInt() == 1) {
                        //to do
                    }
                }
                //Glasses insufficient memory event
                0x0e -> {

                }
                //Translation pause event
                0x10 -> {

                }
                //Glasses volume change event
                0x12 -> {
                    //Music volume
                    //Min volume
                    response.loadData[8].toInt()
                    //Max volume
                    response.loadData[9].toInt()
                    //Current volume
                    response.loadData[10].toInt()

                    //Call volume
                    //Min volume
                    response.loadData[12].toInt()
                    //Max volume
                    response.loadData[13].toInt()
                    //Current volume
                    response.loadData[14].toInt()

                    //Glasses system volume
                    //Min volume
                    response.loadData[16].toInt()
                    //Max volume
                    response.loadData[17].toInt()
                    //Current volume
                    response.loadData[18].toInt()

                    //Current volume mode
                    response.loadData[19].toInt()

                }
            }
        }
    }
    
    private fun getIpViaBle(callback: (String?) -> Unit) {
        try {
            // Reset previous capture
            bleDiscoveredIp = null
            
            // Command: 02 01 04
            val cmd = byteArrayOf(0x02, 0x01, 0x04)
            Log.i("DataDownload", "Sending BLE Command: 02 01 04")
            
            LargeDataHandler.getInstance().glassesControl(cmd) { _, it ->
                 // This callback just confirms command sent/status. Data comes to Listener.
                 if (it.errorCode == 0) {
                     Log.i("DataDownload", "BLE Command 02 01 04 sent successfully.")
                 } else {
                     Log.e("DataDownload", "BLE Command failed with error: ${it.errorCode}")
                 }
            }
            
            // Wait for NotifyListener to catch the response (2 seconds)
            CoroutineScope(Dispatchers.Main).launch {
                delay(2000)
                if (bleDiscoveredIp != null) {
                    callback(bleDiscoveredIp)
                } else {
                    Log.w("DataDownload", "No IP received after waiting 2s.")
                    callback(null)
                }
            }
            
        } catch (e: Exception) {
            Log.e("DataDownload", "Error sending BLE command", e)
            callback(null)
        }
    }
}