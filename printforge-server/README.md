# VOXELIT — Local Setup

## Requirements
- Node.js 14+ (zero npm dependencies)

## Run
```bash
node server.js
```

Then open: **http://localhost:3000**

That's it. The server:
- Serves `index.html` at `/`
- Proxies all Thingiverse API calls through `/api/*` (fixes CORS)
- Caches responses for 5 minutes to avoid rate limits

## Optional: custom port
```bash
PORT=8080 node server.js
```
