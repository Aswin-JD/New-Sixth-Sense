# Image to 3D Feature Plan

## Goal
Add a "Beta" feature to the `index.html` UI that allows users to upload a 2D image (.jpg, .png) and converts it instantly into a 3D model (specifically, a Lithophane/Heightmap) that is then visualized on the configurator canvas.

## Approach
Because free, instant, local AI generation of full 360° 3D meshes from a single image in a web browser is not feasible without a heavy external API (like Meshy or Fal.ai), the standard and highly requested 3D printing approach is to create a **Lithophane**. 
- A lithophane takes the brightness of an image's pixels and maps it to the thickness of a 3D mesh.
- Darker pixels = thicker plastic (blocks light). Lighter pixels = thinner plastic (lets light through). 
- This can be done purely in the browser using HTML5 Canvas and `three.js`.

## Implementation Steps

### 1. UI Updates (`index.html`)
- Add a new "Convert Image to 3D (Beta)" button near the "Upload Custom Model" button in the configurator sidebar.
- Add a hidden `<input type="file" accept="image/*">`.

### 2. Image Processing (JavaScript)
- When an image is uploaded, read it via `FileReader` and draw it to a hidden, resized off-screen 2D `<canvas>` (e.g., max 400x400 pixels to prevent lagging).
- Extract the `ImageData` (pixel RGBA values) from the canvas.

### 3. Mesh Generation (Three.js)
- Create a `THREE.PlaneGeometry` with the same number of segments as the canvas resolution (e.g., 400x400 segments).
- Iterate through the geometry's vertices.
- For each vertex (x, y), look up the corresponding pixel brightness in the `ImageData`.
- Modify the vertex's `z` (height) property based on the brightness.
- Compute vertex normals for lighting (`geometry.computeVertexNormals()`).

### 4. Integration with Configurator
- Replace the current `customMesh` on the scene with the new Lithophane mesh.
- Center and scale it using the existing logic so it fits perfectly on the build plate.
- Update the UI titles (e.g., `cfgTitle.textContent` = "Lithophane: [filename]").

## Why this approach over AI?
- **Zero latency:** Happens instantly in the browser.
- **Zero cost:** No API keys or server-side processing required.
- **Highly printable:** Lithophanes are one of the most popular 3D printing use cases for 2D images.
