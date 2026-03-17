/**
 * VOXELIT — Node.js server
 * Serves HTML, proxies Thingiverse API, and manages the print order queue.
 * Run: node server.js
 */

'use strict';

const http   = require('http');
const https  = require('https');
const path   = require('path');
const fs     = require('fs');
const url    = require('url');
const crypto = require('crypto');

const PORT        = 3000;
const TV_TOKEN    = '20a6b1de56298e525d7ca0faefde2080';
const TV_BASE     = 'api.thingiverse.com';
const HTML_FILE   = path.join(__dirname, 'index.html');
const ADMIN_FILE  = path.join(__dirname, 'admin.html');
const ORDERS_FILE = path.join(__dirname, 'orders.json');

// ── Orders helpers ─────────────────────────────────────────────────
function readOrders() {
  try { return JSON.parse(fs.readFileSync(ORDERS_FILE, 'utf8')); }
  catch (_) { return []; }
}
function writeOrders(orders) {
  fs.writeFileSync(ORDERS_FILE, JSON.stringify(orders, null, 2));
}

// ── Body parsing helper ────────────────────────────────────────────
function readBody(req) {
  return new Promise((resolve, reject) => {
    let raw = '';
    req.on('data', chunk => raw += chunk);
    req.on('end', () => {
      try { resolve(JSON.parse(raw || '{}')); }
      catch (e) { reject(new Error('Invalid JSON body')); }
    });
    req.on('error', reject);
  });
}

// ── Tiny in-memory cache (5 min TTL) ──────────────────────────────
const cache     = new Map();
const CACHE_TTL = 5 * 60 * 1000;
function getCached(key) {
  const entry = cache.get(key);
  if (!entry) return null;
  if (Date.now() - entry.ts > CACHE_TTL) { cache.delete(key); return null; }
  return entry.data;
}
function setCache(key, data) { cache.set(key, { data, ts: Date.now() }); }

// ── HTTPS fetch helper ─────────────────────────────────────────────
function tvFetch(tvPath, isDownload) {
  return new Promise((resolve, reject) => {
    const sep  = tvPath.includes('?') ? '&' : '?';
    const full = `//${TV_BASE}/${tvPath}${sep}access_token=${TV_TOKEN}`;
    const opts = { hostname: TV_BASE, path: full.replace(`//${TV_BASE}`, ''), headers: { 'User-Agent': 'VOXELIT/1.0' } };

    const req = https.get(opts, (res) => {
      if (res.statusCode > 300 && res.statusCode < 400 && res.headers.location) {
        https.get(res.headers.location, (r) => {
          if (isDownload) { resolve({ status: r.statusCode, headers: r.headers, stream: r }); }
          else {
            let raw = ''; r.setEncoding('utf8');
            r.on('data', c => raw += c);
            r.on('end', () => resolve({ status: r.statusCode, body: JSON.parse(raw) }));
          }
        }).on('error', reject);
        return;
      }
      if (isDownload) { resolve({ status: res.statusCode, headers: res.headers, stream: res }); return; }
      let raw = ''; res.setEncoding('utf8');
      res.on('data', c => raw += c);
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body: JSON.parse(raw) }); }
        catch (e) { reject(new Error(`JSON parse error: ${e.message}\nRaw: ${raw.slice(0, 200)}`)); }
      });
    });
    req.on('error', reject);
    req.setTimeout(15000, () => { req.destroy(); reject(new Error('Request timeout')); });
  });
}

// ── JSON response helper ───────────────────────────────────────────
function sendJSON(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(data));
}

// ── Route handler ──────────────────────────────────────────────────
const server = http.createServer(async (req, res) => {
  const parsed   = url.parse(req.url, true);
  const pathname = parsed.pathname;
  const method   = req.method;

  // CORS
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PATCH, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (method === 'OPTIONS') { res.writeHead(204); res.end(); return; }

  // ── Static: index.html ────────────────────────────────────────
  if (pathname === '/' || pathname === '/index.html') {
    fs.readFile(HTML_FILE, 'utf8', (err, data) => {
      if (err) { res.writeHead(500); res.end('index.html not found'); return; }
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(data);
    });
    return;
  }

  // ── Static: admin.html ────────────────────────────────────────
  if (pathname === '/admin' || pathname === '/admin.html') {
    fs.readFile(ADMIN_FILE, 'utf8', (err, data) => {
      if (err) { res.writeHead(500); res.end('admin.html not found'); return; }
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(data);
    });
    return;
  }

  // ── POST /api/orders — new order ──────────────────────────────
  if (pathname === '/api/orders' && method === 'POST') {
    try {
      const body   = await readBody(req);
      const orders = readOrders();
      const order  = {
        id:           crypto.randomUUID(),
        createdAt:    new Date().toISOString(),
        updatedAt:    new Date().toISOString(),
        status:       'pending',
        modelName:    body.modelName    || 'Unknown Model',
        modelId:      body.modelId      || null,
        stlUrl:       body.stlUrl       || null,
        stlLocalPath: body.stlLocalPath || null,
        material:     body.material     || 'PLA',
        quality:      body.quality      || 'Standard',
        color:        body.color        || '#ffffff',
        quantity:     body.quantity     || 1,
        price:        body.price        || 0,
        customer: {
          name:  body.customer?.name  || 'Anonymous',
          email: body.customer?.email || '',
          note:  body.customer?.note  || ''
        }
      };
      orders.push(order);
      writeOrders(orders);
      console.log(`[Order] New order ${order.id} — "${order.modelName}"`);
      sendJSON(res, 201, { success: true, orderId: order.id, order });
    } catch (err) {
      sendJSON(res, 400, { error: err.message });
    }
    return;
  }

  // ── GET /api/orders — list all orders ─────────────────────────
  if (pathname === '/api/orders' && method === 'GET') {
    const orders = readOrders();
    const status = parsed.query.status;
    const result = status ? orders.filter(o => o.status === status) : orders;
    sendJSON(res, 200, [...result].reverse());
    return;
  }

  // ── PATCH /api/orders/:id — update order ──────────────────────
  const patchMatch = pathname.match(/^\/api\/orders\/([^/]+)$/);
  if (patchMatch && method === 'PATCH') {
    try {
      const orderId = patchMatch[1];
      const body    = await readBody(req);
      const orders  = readOrders();
      const idx     = orders.findIndex(o => o.id === orderId);
      if (idx === -1) { sendJSON(res, 404, { error: 'Order not found' }); return; }
      orders[idx] = { ...orders[idx], ...body, updatedAt: new Date().toISOString() };
      writeOrders(orders);
      sendJSON(res, 200, orders[idx]);
    } catch (err) {
      sendJSON(res, 400, { error: err.message });
    }
    return;
  }

  // ── GET /api/orders/:id — single order ────────────────────────
  const orderMatch = pathname.match(/^\/api\/orders\/([^/]+)$/);
  if (orderMatch && method === 'GET') {
    const orderId = orderMatch[1];
    const orders  = readOrders();
    const order   = orders.find(o => o.id === orderId);
    if (!order) { sendJSON(res, 404, { error: 'Order not found' }); return; }
    sendJSON(res, 200, order);
    return;
  }

  // ── GET /api/printer-status ────────────────────────────────────
  if (pathname === '/api/printer-status' && method === 'GET') {
    try {
      const bambu  = require('./bambu');
      const status = await bambu.getStatus();
      sendJSON(res, 200, status);
    } catch (err) {
      sendJSON(res, 200, { online: false, reason: err.message });
    }
    return;
  }

  // ── Thingiverse API proxy: /api/* ────────────────────────────
  if (pathname.startsWith('/api/')) {
    const tvPath     = pathname.replace('/api/', '') + req.url.replace(pathname, '');
    const isDownload = tvPath.includes('/download');

    if (!isDownload) {
      const cached = getCached(tvPath);
      if (cached) {
        res.writeHead(200, { 'Content-Type': 'application/json', 'X-Cache': 'HIT' });
        res.end(JSON.stringify(cached)); return;
      }
    }

    try {
      console.log(`[TV] → ${tvPath}`);
      const apiRes = await tvFetch(tvPath, isDownload);
      if (isDownload) {
        res.writeHead(apiRes.status, {
          'Content-Type': apiRes.headers['content-type'] || 'application/octet-stream',
          'Content-Disposition': apiRes.headers['content-disposition'] || ''
        });
        apiRes.stream.pipe(res); return;
      }
      const { status, body } = apiRes;
      if (status !== 200) {
        res.writeHead(status, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: `Thingiverse returned ${status}`, body })); return;
      }
      setCache(tvPath, body);
      res.writeHead(200, { 'Content-Type': 'application/json', 'X-Cache': 'MISS' });
      res.end(JSON.stringify(body));
    } catch (err) {
      console.error('[TV ERROR]', err.message);
      res.writeHead(502, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: err.message }));
    }
    return;
  }

  // ── 404 ──────────────────────────────────────────────────────
  res.writeHead(404); res.end('Not found');
});

server.listen(PORT, () => {
  console.log('\n');
  console.log('  ██████╗ ██████╗ ██╗███╗   ██╗████████╗███████╗ ██████╗ ██████╗  ██████╗ ███████╗');
  console.log('  ██╔══██╗██╔══██╗██║████╗  ██║╚══██╔══╝██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝');
  console.log('  ██████╔╝██████╔╝██║██╔██╗ ██║   ██║   █████╗  ██║   ██║██████╔╝██║  ███╗█████╗  ');
  console.log('  ██╔═══╝ ██╔══██╗██║██║╚██╗██║   ██║   ██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝  ');
  console.log('  ██║     ██║  ██║██║██║ ╚████║   ██║   ██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗');
  console.log('  ╚═╝     ╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝   ╚═╝   ╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝');
  console.log('');
  console.log(`  🔥 Customer App  →  http://localhost:${PORT}`);
  console.log(`  🖨️  Admin Panel   →  http://localhost:${PORT}/admin`);
  console.log(`  🔑 TV Token      →  ${TV_TOKEN.slice(0, 8)}...`);
  console.log(`  📦 Orders DB     →  ${ORDERS_FILE}`);
  console.log('');
  console.log('  Run separately:   node print-agent.js');
  console.log('  Press Ctrl+C to stop server.');
  console.log('');
});

server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`\n  ❌  Port ${PORT} is already in use. Try: PORT=3001 node server.js\n`);
  } else {
    console.error('\n  ❌  Server error:', err.message);
  }
  process.exit(1);
});
