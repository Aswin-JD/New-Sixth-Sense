package com.sdk.glassessdksample.ui.drawers

import android.os.Build
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.Toast
import androidx.annotation.RequiresApi
import com.google.android.material.bottomsheet.BottomSheetDialogFragment
import com.hjq.permissions.OnPermissionCallback
import com.hjq.permissions.XXPermissions
import com.oudmon.ble.base.bluetooth.BleOperateManager
import com.oudmon.ble.base.communication.LargeDataHandler
import com.sdk.glassessdksample.MainActivity
import com.sdk.glassessdksample.R
import com.sdk.glassessdksample.ui.requestNearbyWifiDevicesPermission

/**
 * Tool Drawer - Bottom sheet with quick actions for glasses control
 * All existing SDK functions are accessible here
 */
class ToolDrawerFragment : BottomSheetDialogFragment() {

    companion object {
        const val TAG = "ToolDrawerFragment"
        
        fun newInstance(): ToolDrawerFragment {
            return ToolDrawerFragment()
        }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        return inflater.inflate(R.layout.fragment_tool_drawer, container, false)
    }

    @RequiresApi(Build.VERSION_CODES.TIRAMISU)
    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setupButtons(view)
    }

    @RequiresApi(Build.VERSION_CODES.TIRAMISU)
    private fun setupButtons(view: View) {
        val isConnected = BleOperateManager.getInstance().isConnected
        
        // Take Photo
        view.findViewById<Button>(R.id.btnToolPhoto)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x01)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, R.string.msg_photo_taken, Toast.LENGTH_SHORT).show()
                    } else {
                        Toast.makeText(context, "Photo command failed", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        // Start Video
        view.findViewById<Button>(R.id.btnToolVideoStart)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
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
        
        // Stop Video
        view.findViewById<Button>(R.id.btnToolVideoStop)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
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
        
        // Start Audio Recording
        view.findViewById<Button>(R.id.btnToolAudioStart)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x08)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, "Audio recording started", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        // Stop Audio Recording
        view.findViewById<Button>(R.id.btnToolAudioStop)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x0c)
            ) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 1 && it.errorCode == 0) {
                        Toast.makeText(context, "Audio recording stopped", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        
        // AI Capture
        view.findViewById<Button>(R.id.btnToolAiCapture)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().glassesControl(
                byteArrayOf(0x02, 0x01, 0x06, 0x02, 0x02, 0x02)
            ) { _, it ->
                activity?.runOnUiThread {
                    Toast.makeText(context, "AI Capture triggered", Toast.LENGTH_SHORT).show()
                }
            }
        }
        
        // Sync Time
        view.findViewById<Button>(R.id.btnToolSyncTime)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().syncTime { _, _ ->
                activity?.runOnUiThread {
                    Toast.makeText(context, "Time synced", Toast.LENGTH_SHORT).show()
                }
            }
        }
        
        // Get Version
        view.findViewById<Button>(R.id.btnToolVersion)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().syncDeviceInfo { _, response ->
                activity?.runOnUiThread {
                    if (response != null) {
                        val info = "WiFi FW: ${response.wifiFirmwareVersion}\n" +
                                  "WiFi HW: ${response.wifiHardwareVersion}\n" +
                                  "FW Ver: ${response.firmwareVersion}"
                        Toast.makeText(context, info, Toast.LENGTH_LONG).show()
                    }
                }
            }
        }
        
        // Get Volume
        view.findViewById<Button>(R.id.btnToolVolume)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().getVolumeControl { _, response ->
                activity?.runOnUiThread {
                    if (response != null) {
                        val volInfo = "Music: ${response.currVolumeMusic}/${response.maxVolumeMusic}\n" +
                                     "Call: ${response.currVolumeCall}/${response.maxVolumeCall}\n" +
                                     "System: ${response.currVolumeSystem}/${response.maxVolumeSystem}"
                        Toast.makeText(context, volInfo, Toast.LENGTH_LONG).show()
                    }
                }
            }
        }
        
        // Media Count
        view.findViewById<Button>(R.id.btnToolMediaCount)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            LargeDataHandler.getInstance().glassesControl(byteArrayOf(0x02, 0x04)) { _, it ->
                activity?.runOnUiThread {
                    if (it.dataType == 4) {
                        val mediaCount = it.imageCount + it.videoCount + it.recordCount
                        Toast.makeText(
                            context,
                            "Total: $mediaCount (Photos: ${it.imageCount}, Videos: ${it.videoCount}, Audio: ${it.recordCount})",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        }
        
        // Download Media (WiFi P2P)
        view.findViewById<Button>(R.id.btnToolDownload)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                requestNearbyWifiDevicesPermission(requireActivity(), object : OnPermissionCallback {
                    override fun onGranted(permissions: MutableList<String>, all: Boolean) {
                        if (all) {
                            (activity as? MainActivity)?.startDataDownloadFromDrawer()
                            dismiss()
                        }
                    }
                    override fun onDenied(permissions: MutableList<String>, never: Boolean) {
                        if (never) {
                            XXPermissions.startPermissionActivity(requireActivity(), permissions)
                        }
                    }
                })
            } else {
                (activity as? MainActivity)?.startDataDownloadFromDrawer()
                dismiss()
            }
        }
        
        // BT Pairing
        view.findViewById<Button>(R.id.btnToolBtPair)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            BleOperateManager.getInstance().classicBluetoothStartScan()
            Toast.makeText(context, "Bluetooth scan started", Toast.LENGTH_SHORT).show()
        }
        
        // Register Listener
        view.findViewById<Button>(R.id.btnToolRegisterListener)?.setOnClickListener {
            if (!checkConnection()) return@setOnClickListener
            (activity as? MainActivity)?.registerDeviceListener()
            Toast.makeText(context, "Device listener registered", Toast.LENGTH_SHORT).show()
        }
    }
    
    private fun checkConnection(): Boolean {
        if (!BleOperateManager.getInstance().isConnected) {
            Toast.makeText(context, "Please connect to glasses first", Toast.LENGTH_SHORT).show()
            return false
        }
        return true
    }
}
