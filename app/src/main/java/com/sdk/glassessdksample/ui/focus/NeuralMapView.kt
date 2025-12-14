package com.sdk.glassessdksample.ui.focus

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.animation.DecelerateInterpolator
import com.sdk.glassessdksample.R
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Custom view for rendering the Neural Map - a force-directed graph visualization
 * Shows relationships between people, places, and objects in memories
 */
class NeuralMapView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    // Data
    private val nodes = mutableListOf<GraphNode>()
    private val edges = mutableListOf<GraphEdge>()
    
    // Drawing
    private var scaleFactor = 1f
    private var translateX = 0f
    private var translateY = 0f
    
    // Paints
    private val nodePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    
    // Colors by node type
    private val colorPerson: Int
    private val colorPlace: Int
    private val colorObject: Int
    private val colorMemory: Int
    private val colorEdge: Int
    private val colorText: Int
    
    // Physics
    private var isSimulating = false
    private var simulationAnimator: ValueAnimator? = null
    private val repulsionForce = 5000f
    private val attractionForce = 0.01f
    private val dampening = 0.9f
    
    // Touch handling
    private var draggedNode: GraphNode? = null
    private val scaleDetector: ScaleGestureDetector
    private val gestureDetector: GestureDetector
    
    // Node sizes
    private val nodeRadiusBase = 40f
    private val nodeRadiusSmall = 30f

    init {
        // Initialize colors from resources
        colorPerson = context.getColor(R.color.kenesis_accent_teal)
        colorPlace = context.getColor(R.color.kenesis_accent_yellow)
        colorObject = context.getColor(R.color.kenesis_accent_orange)
        colorMemory = context.getColor(R.color.kenesis_accent_coral)
        colorEdge = context.getColor(R.color.kenesis_card_border)
        colorText = context.getColor(R.color.kenesis_text_primary)
        
        // Setup paints
        nodePaint.style = Paint.Style.FILL
        
        edgePaint.style = Paint.Style.STROKE
        edgePaint.strokeWidth = 2f
        edgePaint.color = colorEdge
        
        textPaint.color = colorText
        textPaint.textSize = 28f
        textPaint.textAlign = Paint.Align.CENTER
        
        glowPaint.style = Paint.Style.FILL
        glowPaint.alpha = 50
        
        // Initialize gesture detectors
        scaleDetector = ScaleGestureDetector(context, ScaleListener())
        gestureDetector = GestureDetector(context, GestureListener())
        
        // Note: loadMockData is called from onSizeChanged when dimensions are valid
    }
    
    private fun loadMockData() {
        // Create mock nodes to demonstrate UI
        // In production, this would come from the backend
        
        nodes.clear()
        edges.clear()
        
        // People
        nodes.add(GraphNode.createPerson("p1", "Amrish").also { it.isMocked })
        nodes.add(GraphNode.createPerson("p2", "Abiney").also { it.isMocked })
        nodes.add(GraphNode.createPerson("p3", "Prajein").also { it.isMocked })
        
        // Places
        nodes.add(GraphNode.createPlace("loc1", "REC"))
        nodes.add(GraphNode.createPlace("loc2", "ITNT Lab"))
        
        // Objects
        nodes.add(GraphNode.createObject("obj1", "Laptop"))
        nodes.add(GraphNode.createObject("obj2", "Camera"))
        
        // Create connections (relationships)
        edges.add(GraphEdge("p1", "loc1", 0.8f)) // Amrish at REC
        edges.add(GraphEdge("p2", "loc1", 0.9f)) // Abiney at REC
        edges.add(GraphEdge("p3", "loc2", 0.7f)) // Prajein at ITNT
        edges.add(GraphEdge("p1", "p2", 0.6f))   // Amrish knows Abiney
        edges.add(GraphEdge("p2", "p3", 0.5f))   // Abiney knows Prajein
        edges.add(GraphEdge("obj1", "loc2", 0.4f)) // Laptop at ITNT
        edges.add(GraphEdge("obj2", "p3", 0.3f)) // Camera with Prajein
        
        // Initialize random positions
        initializePositions()
    }
    
    private fun initializePositions() {
        // Guard against 0 dimensions
        if (width <= 0 || height <= 0) return
        if (nodes.isEmpty()) return
        
        val centerX = width / 2f
        val centerY = height / 2f
        val radius = (minOf(width, height) / 3f).coerceAtLeast(100f)
        
        nodes.forEachIndexed { index, node ->
            val angle = (2 * Math.PI * index / nodes.size).toFloat()
            node.x = centerX + radius * kotlin.math.cos(angle)
            node.y = centerY + radius * kotlin.math.sin(angle)
            
            // Add some randomness
            node.x += Random.nextFloat() * 100 - 50
            node.y += Random.nextFloat() * 100 - 50
        }
    }
    
    fun setData(nodes: List<GraphNode>, edges: List<GraphEdge>) {
        this.nodes.clear()
        this.nodes.addAll(nodes)
        this.edges.clear()
        this.edges.addAll(edges)
        initializePositions()
        invalidate()
    }
    
    fun startSimulation() {
        if (isSimulating) return
        isSimulating = true
        
        simulationAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = Long.MAX_VALUE
            repeatCount = ValueAnimator.INFINITE
            addUpdateListener {
                simulateForces()
                invalidate()
            }
            start()
        }
    }
    
    fun stopSimulation() {
        isSimulating = false
        simulationAnimator?.cancel()
    }
    
    private fun simulateForces() {
        try {
            // Guard against empty state
            if (nodes.isEmpty() || width <= 0 || height <= 0) return
            
            // Apply repulsion between all node pairs
            for (i in nodes.indices) {
                for (j in i + 1 until nodes.size) {
                    val nodeA = nodes[i]
                    val nodeB = nodes[j]
                    
                    val dx = nodeB.x - nodeA.x
                    val dy = nodeB.y - nodeA.y
                    val distance = sqrt(dx * dx + dy * dy).coerceAtLeast(1f)
                    
                    val force = repulsionForce / (distance * distance)
                    val fx = (dx / distance) * force
                    val fy = (dy / distance) * force
                    
                    nodeA.vx -= fx
                    nodeA.vy -= fy
                    nodeB.vx += fx
                    nodeB.vy += fy
                }
            }
            
            // Apply attraction for connected nodes
            for (edge in edges) {
                val nodeA = nodes.find { it.id == edge.from } ?: continue
                val nodeB = nodes.find { it.id == edge.to } ?: continue
                
                val dx = nodeB.x - nodeA.x
                val dy = nodeB.y - nodeA.y
                val distance = sqrt(dx * dx + dy * dy).coerceAtLeast(1f)
                
                val force = distance * attractionForce * edge.strength
                val fx = (dx / distance) * force
                val fy = (dy / distance) * force
                
                nodeA.vx += fx
                nodeA.vy += fy
                nodeB.vx -= fx
                nodeB.vy -= fy
            }
            
            // Apply velocities and dampening
            val maxX = (width - nodeRadiusBase).coerceAtLeast(nodeRadiusBase)
            val maxY = (height - nodeRadiusBase).coerceAtLeast(nodeRadiusBase)
            
            for (node in nodes) {
                if (node == draggedNode) continue
                
                node.vx *= dampening
                node.vy *= dampening
                
                node.x += node.vx
                node.y += node.vy
                
                // Keep nodes in bounds  
                node.x = node.x.coerceIn(nodeRadiusBase, maxX)
                node.y = node.y.coerceIn(nodeRadiusBase, maxY)
            }
        } catch (e: Exception) {
            // Prevent crash from physics simulation errors
            android.util.Log.e("NeuralMapView", "Physics error: ${e.message}")
        }
    }
    
    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        // Load mock data and initialize positions when we first get valid dimensions
        if (w > 0 && h > 0 && nodes.isEmpty()) {
            loadMockData()
        }
        if (nodes.isNotEmpty() && (oldw == 0 || oldh == 0)) {
            initializePositions()
        }
    }
    
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        
        canvas.save()
        canvas.translate(translateX, translateY)
        canvas.scale(scaleFactor, scaleFactor, width / 2f, height / 2f)
        
        // Draw edges first
        drawEdges(canvas)
        
        // Draw nodes on top
        drawNodes(canvas)
        
        canvas.restore()
        
        // Draw hint overlay if empty
        if (nodes.isEmpty()) {
            drawEmptyState(canvas)
        }
    }
    
    private fun drawEdges(canvas: Canvas) {
        for (edge in edges) {
            val nodeA = nodes.find { it.id == edge.from } ?: continue
            val nodeB = nodes.find { it.id == edge.to } ?: continue
            
            edgePaint.alpha = (edge.strength * 255).toInt().coerceIn(50, 200)
            edgePaint.strokeWidth = 1f + edge.strength * 2f
            
            canvas.drawLine(nodeA.x, nodeA.y, nodeB.x, nodeB.y, edgePaint)
        }
    }
    
    private fun drawNodes(canvas: Canvas) {
        for (node in nodes) {
            val radius = when (node.type) {
                GraphNode.NodeType.PERSON -> nodeRadiusBase
                GraphNode.NodeType.PLACE -> nodeRadiusBase * 0.9f
                else -> nodeRadiusSmall
            }
            
            val color = when (node.type) {
                GraphNode.NodeType.PERSON -> colorPerson
                GraphNode.NodeType.PLACE -> colorPlace
                GraphNode.NodeType.OBJECT -> colorObject
                GraphNode.NodeType.MEMORY -> colorMemory
                else -> colorEdge
            }
            
            // Draw glow
            glowPaint.color = color
            glowPaint.alpha = 30
            canvas.drawCircle(node.x, node.y, radius * 1.5f, glowPaint)
            
            // Draw node
            nodePaint.color = color
            canvas.drawCircle(node.x, node.y, radius, nodePaint)
            
            // Draw label
            val labelY = node.y + radius + 30f
            canvas.drawText(node.label, node.x, labelY, textPaint)
        }
    }
    
    private fun drawEmptyState(canvas: Canvas) {
        val message = context.getString(R.string.neural_map_empty)
        textPaint.textSize = 36f
        textPaint.color = context.getColor(R.color.kenesis_text_secondary)
        canvas.drawText(message, width / 2f, height / 2f, textPaint)
    }
    
    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        gestureDetector.onTouchEvent(event)
        
        when (event.action) {
            MotionEvent.ACTION_DOWN -> {
                draggedNode = findNodeAt(event.x, event.y)
            }
            MotionEvent.ACTION_MOVE -> {
                draggedNode?.let { node ->
                    val x = (event.x - translateX) / scaleFactor
                    val y = (event.y - translateY) / scaleFactor
                    node.x = x
                    node.y = y
                    node.vx = 0f
                    node.vy = 0f
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                draggedNode = null
            }
        }
        
        return true
    }
    
    private fun findNodeAt(x: Float, y: Float): GraphNode? {
        val transformedX = (x - translateX) / scaleFactor
        val transformedY = (y - translateY) / scaleFactor
        
        return nodes.find { node ->
            val radius = nodeRadiusBase * 1.5f // Touch target larger than visual
            val dx = transformedX - node.x
            val dy = transformedY - node.y
            sqrt(dx * dx + dy * dy) <= radius
        }
    }
    
    private inner class ScaleListener : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            scaleFactor *= detector.scaleFactor
            scaleFactor = scaleFactor.coerceIn(0.3f, 3f)
            invalidate()
            return true
        }
    }
    
    private inner class GestureListener : GestureDetector.SimpleOnGestureListener() {
        override fun onScroll(
            e1: MotionEvent?,
            e2: MotionEvent,
            distanceX: Float,
            distanceY: Float
        ): Boolean {
            if (draggedNode == null) {
                translateX -= distanceX
                translateY -= distanceY
                invalidate()
            }
            return true
        }
        
        override fun onDoubleTap(e: MotionEvent): Boolean {
            // Reset view
            scaleFactor = 1f
            translateX = 0f
            translateY = 0f
            invalidate()
            return true
        }
    }
    
    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        startSimulation()
    }
    
    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        stopSimulation()
    }
}
