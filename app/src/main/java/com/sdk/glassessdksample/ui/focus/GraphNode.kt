package com.sdk.glassessdksample.ui.focus

/**
 * Represents a node in the Neural Map graph
 */
data class GraphNode(
    val id: String,
    val label: String,
    val type: NodeType,
    var x: Float = 0f,
    var y: Float = 0f,
    var vx: Float = 0f, // velocity x
    var vy: Float = 0f, // velocity y
    val connections: MutableList<String> = mutableListOf(),
    val imageUrl: String? = null,
    val isMocked: Boolean = true // Mark as mock data
) {
    enum class NodeType {
        PERSON,
        PLACE,
        OBJECT,
        MEMORY,
        TIME
    }
    
    companion object {
        fun createPerson(id: String, name: String): GraphNode {
            return GraphNode(id, name, NodeType.PERSON)
        }
        
        fun createPlace(id: String, name: String): GraphNode {
            return GraphNode(id, name, NodeType.PLACE)
        }
        
        fun createObject(id: String, name: String): GraphNode {
            return GraphNode(id, name, NodeType.OBJECT)
        }
    }
}

/**
 * Represents an edge/connection between nodes
 */
data class GraphEdge(
    val from: String,
    val to: String,
    val strength: Float = 1f // Connection strength (0-1)
)
