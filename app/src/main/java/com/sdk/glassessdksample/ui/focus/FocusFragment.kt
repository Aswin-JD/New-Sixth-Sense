package com.sdk.glassessdksample.ui.focus

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import android.widget.Toast
import androidx.fragment.app.Fragment
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.sdk.glassessdksample.R

/**
 * Focus Tab - Neural Map visualization for exploring relationships
 * Shows connections between people, places, and objects in memories
 */
class FocusFragment : Fragment() {

    private var neuralMapView: NeuralMapView? = null
    private var chipGroup: ChipGroup? = null
    private var tvMockBadge: TextView? = null

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        return inflater.inflate(R.layout.fragment_focus, container, false)
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        
        neuralMapView = view.findViewById(R.id.neuralMapView)
        chipGroup = view.findViewById(R.id.chipGroupTimeFilter)
        tvMockBadge = view.findViewById(R.id.tvMockDataBadge)
        
        setupTimeFilters()
        setupInfoPanel(view)
        
        // Show mock data badge
        tvMockBadge?.visibility = View.VISIBLE
    }
    
    private fun setupTimeFilters() {
        chipGroup?.setOnCheckedStateChangeListener { group, checkedIds ->
            if (checkedIds.isEmpty()) return@setOnCheckedStateChangeListener
            
            val selectedChip = view?.findViewById<Chip>(checkedIds[0])
            val filterText = selectedChip?.text?.toString() ?: return@setOnCheckedStateChangeListener
            
            // TODO: Backend - Filter neural map by time period
            context?.let { ctx ->
                Toast.makeText(
                    ctx,
                    "[${getString(R.string.todo_backend_pending)}] Filtering by: $filterText",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
    }
    
    private fun setupInfoPanel(view: View) {
        val infoPanel = view.findViewById<View>(R.id.infoPanel)
        
        infoPanel?.setOnClickListener {
            context?.let { ctx ->
                Toast.makeText(
                    ctx,
                    "${getString(R.string.neural_map_hint)}\n\nDouble-tap to reset view",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        neuralMapView?.startSimulation()
    }

    override fun onPause() {
        super.onPause()
        neuralMapView?.stopSimulation()
    }
    
    override fun onDestroyView() {
        super.onDestroyView()
        // Clean up references
        neuralMapView = null
        chipGroup = null
        tvMockBadge = null
    }
}
