package com.sdk.glassessdksample.ui.settings

import android.os.Bundle
import android.view.MenuItem
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import com.google.android.material.switchmaterial.SwitchMaterial
import com.sdk.glassessdksample.R

/**
 * Settings Activity - App configuration and preferences
 */
class SettingsActivity : AppCompatActivity() {

    // Privacy settings
    private var privacyModeEnabled = false
    
    // Connection settings  
    private var autoConnectEnabled = true
    
    // Download settings
    private var autoDownloadEnabled = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_settings)
        
        setupToolbar()
        setupPrivacySettings()
        setupConnectionSettings()
        setupDownloadSettings()
        setupAboutSection()
    }
    
    private fun setupToolbar() {
        val toolbar = findViewById<Toolbar>(R.id.toolbar)
        setSupportActionBar(toolbar)
        supportActionBar?.apply {
            setDisplayHomeAsUpEnabled(true)
            setDisplayShowHomeEnabled(true)
            title = getString(R.string.settings_title)
        }
    }
    
    private fun setupPrivacySettings() {
        val switchPrivacyMode = findViewById<SwitchMaterial>(R.id.switchPrivacyMode)
        
        switchPrivacyMode?.apply {
            isChecked = privacyModeEnabled
            setOnCheckedChangeListener { _, isChecked ->
                privacyModeEnabled = isChecked
                val msg = if (isChecked) "Privacy Mode enabled - no data will be recorded" 
                          else "Privacy Mode disabled"
                Toast.makeText(this@SettingsActivity, msg, Toast.LENGTH_SHORT).show()
                // TODO: Save preference and notify glasses
            }
        }
    }
    
    private fun setupConnectionSettings() {
        val switchAutoConnect = findViewById<SwitchMaterial>(R.id.switchAutoConnect)
        
        switchAutoConnect?.apply {
            isChecked = autoConnectEnabled
            setOnCheckedChangeListener { _, isChecked ->
                autoConnectEnabled = isChecked
                // TODO: Save preference
            }
        }
    }
    
    private fun setupDownloadSettings() {
        val switchAutoDownload = findViewById<SwitchMaterial>(R.id.switchAutoDownload)
        
        switchAutoDownload?.apply {
            isChecked = autoDownloadEnabled
            setOnCheckedChangeListener { _, isChecked ->
                autoDownloadEnabled = isChecked
                // TODO: Save preference
            }
        }
    }
    
    private fun setupAboutSection() {
        val versionCard = findViewById<android.view.View>(R.id.cardAbout)
        
        versionCard?.setOnClickListener {
            Toast.makeText(this, "Kenesis Vision v1.0.0\nBuilt with HeyCyan SDK", Toast.LENGTH_LONG).show()
        }
    }
    
    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        return when (item.itemId) {
            android.R.id.home -> {
                onBackPressedDispatcher.onBackPressed()
                true
            }
            else -> super.onOptionsItemSelected(item)
        }
    }
}
