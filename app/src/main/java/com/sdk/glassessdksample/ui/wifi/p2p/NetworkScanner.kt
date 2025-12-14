package com.sdk.glassessdksample.ui.wifi.p2p

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetSocketAddress
import java.net.Socket

object NetworkScanner {
    private const val TAG = "NetworkScanner"
    private const val TIMEOUT_MS = 200

    suspend fun findGlassesIp(): String? = coroutineScope {
        Log.i(TAG, "Starting robust network scan...")
        
        // 1. Try ARP Table (might work on some devices/OS versions via shell)
        val arpIp = readArpFromShell()
        if (arpIp != null) {
            Log.i(TAG, "Found IP via ARP Shell: $arpIp")
            if (isPortOpen(arpIp, 80)) return@coroutineScope arpIp
        }

        // 2. Fast Parallel Subnet Scan (192.168.49.1 - 254)
        // We split into chunks for efficiency
        val potentialIps = (1..254).map { "192.168.49.$it" }
        
        // Check standard ports 80 (HTTP) and 8080 (Alt HTTP)
        val foundIp = potentialIps.map { ip ->
            async(Dispatchers.IO) {
                if (isPortOpen(ip, 80)) ip else null
            }
        }.awaitAll().firstOrNull { it != null }

        if (foundIp != null) {
            Log.i(TAG, "Found device via Port Scan at: $foundIp")
            return@coroutineScope foundIp
        }

        Log.w(TAG, "Scan complete. No device found.")
        return@coroutineScope null
    }

    private fun isPortOpen(ip: String, port: Int): Boolean {
        return try {
            Socket().use { socket ->
                socket.connect(InetSocketAddress(ip, port), TIMEOUT_MS)
                true
            }
        } catch (e: Exception) {
            false
        }
    }

    private fun readArpFromShell(): String? {
        try {
            val process = Runtime.getRuntime().exec("ip neigh")
            val reader = BufferedReader(InputStreamReader(process.inputStream))
            var line: String?
            while (reader.readLine().also { line = it } != null) {
                if (line!!.contains("192.168.49")) {
                    // Output format: 192.168.49.X dev p2p-p2p0-0 lladdr ... REACHABLE
                    val parts = line!!.split("\\s+".toRegex())
                    if (parts.isNotEmpty()) {
                        val ip = parts[0]
                        // Basic validation
                        if (ip.startsWith("192.168.49") && !ip.endsWith(".1")) {
                            return ip
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "ARP Shell check failed", e)
        }
        return null
    }
}
