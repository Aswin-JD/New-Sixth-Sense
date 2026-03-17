---
description: How to run PrintForge and the Bambu A1 print pipeline end-to-end
---

# PrintForge — System Overview & Run Guide

## How It Works

```
Customer (anywhere in the world)
        ↓  places order on the website
server.js  (runs on your Mac, port 3000)
        ↓  saves order to orders.json
print-agent.js  (also runs on your Mac)
        ↓  polls for pending orders every 30s
        ↓  slices STL → .3mf using Bambu Studio CLI
        ↓  uploads .3mf via FTP to printer on your home WiFi
Bambu Lab A1  →  print starts 🖨️
```

---

## One-Time Setup (Do This First)

### 1. Connect printer to same WiFi as your Mac
On the printer touchscreen:
> **Settings → Network → WiFi** → select your home network

### 2. Get printer credentials (3 values needed)
Still on the printer screen:

| Value | Where to find it |
|---|---|
| **IP Address** | Settings → Network → IP Address |
| **Serial Number** | Settings → Device → Serial Number |
| **LAN Access Code** | Settings → Network → LAN Mode → Access Code |

### 3. Fill in `bambu.config.json`
Open `/Users/aswinjd/VSCode/printforge-server/bambu.config.json` and replace the placeholders:
```json
"ip": "192.168.1.XX",
"serial": "01P00A...",
"accessCode": "XXXXXXXX"
```

---

## Running the System (Day-to-Day)

You always need **two terminal windows** open on your Mac.

### Terminal 1 — Web Server
```bash
cd /Users/aswinjd/VSCode/printforge-server
node server.js
```
- Serves the customer storefront at **http://localhost:3000**
- Serves the admin panel at **http://localhost:3000/admin**
- Receives and saves customer orders

### Terminal 2 — Print Agent
```bash
cd /Users/aswinjd/VSCode/printforge-server
node print-agent.js
```
- Checks for new orders every 30 seconds
- Slices the STL and sends to printer automatically
- Shows live status: `Downloading → Slicing → Uploading → Printing`

> **Keep both terminals open** while you're accepting orders.  
> The print agent can be stopped and restarted any time — pending orders are saved in `orders.json` and will be picked up on next run.

---

## Customer Flow

1. Customer opens `http://your-server/` (or your public URL when deployed)
2. Browses models, configures material/color/quality
3. Adds to cart, clicks **"Proceed to Checkout →"**
4. Sees a confirmation overlay with their **Order ID**
5. Order is now `pending` in `orders.json`

## Your Flow (As the Owner)

1. Open **http://localhost:3000/admin** — see all incoming orders
2. The print agent picks them up automatically (if running)
3. Watch the status badge change: `Pending → Slicing → Uploading → Printing → Done`
4. Mark orders **Done** manually in the admin panel once the print is collected

---

## Order Status Progression

```
pending  →  processing  →  slicing  →  uploading  →  printing  →  done
                                                               ↘  failed  (retryable)
```

If an order fails, click **"▶ Print"** in the admin panel to retry it.

---

## File Reference

| File | What it does |
|---|---|
| `server.js` | Web server + order API |
| `print-agent.js` | Printer polling agent (run separately) |
| `bambu.js` | Bambu A1 MQTT + FTP + slicing module |
| `bambu.config.json` | **Printer credentials — edit this** |
| `orders.json` | Persistent order queue (auto-managed) |
| `index.html` | Customer storefront |
| `admin.html` | Owner admin dashboard |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Printer IP not configured` | Fill in `bambu.config.json` |
| `MQTT connection timeout` | Mac and printer not on same WiFi |
| `Slicing failed` | Verify Bambu Studio is installed at `/Applications/BambuStudio.app` |
| `FTP timeout` | Printer may be sleeping — wake it and retry |
| Order stuck on `pending` | Make sure `node print-agent.js` is running |
