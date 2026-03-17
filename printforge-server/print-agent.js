#!/usr/bin/env node
/**
 * print-agent.js — Voxelit Local Print Agent
 *
 * Runs on the owner's Mac (same network as the Bambu A1 printer).
 * Polls the Voxelit API (Vercel or local) for pending orders and sends
 * them to the printer automatically.
 *
 * Configuration:
 *   Set VOXELIT_API_URL to your Vercel URL, e.g:
 *     VOXELIT_API_URL=https://voxelit.vercel.app node print-agent.js
 *
 *   Or for local dev (server.js running):
 *     node print-agent.js   (defaults to http://localhost:3000)
 *
 * Stop with: Ctrl+C
 */

'use strict';

const fs   = require('fs');
const path = require('path');
const http = require('http');
const https= require('https');
const os   = require('os');

const CONFIG_PATH   = path.join(__dirname, 'bambu.config.json');

// ── API base URL (Vercel in prod, localhost in dev) ──────────────
const API_BASE = (process.env.VOXELIT_API_URL || 'http://localhost:3000').replace(/\/$/, '');
const isSecure = API_BASE.startsWith('https');
const libHttp  = isSecure ? https : http;

// ── Helpers ──────────────────────────────────────────────────────

function log(level, msg, data = '') {
  const time  = new Date().toLocaleTimeString('en-IN', { hour12: false });
  const icons = { INFO: '📋', OK: '✅', WARN: '⚠️ ', ERROR: '❌', PRINT: '🖨️ ' };
  console.log(`  ${icons[level] || '  '} [${time}] ${msg}`, data || '');
}

function getConfig() {
  return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
}

// ── API calls ─────────────────────────────────────────────────────

function apiRequest(method, pathname, body) {
  return new Promise((resolve, reject) => {
    const url  = new URL(API_BASE + pathname);
    const data = body ? JSON.stringify(body) : null;
    const opts = {
      hostname: url.hostname,
      port:     url.port || (isSecure ? 443 : 80),
      path:     url.pathname + url.search,
      method,
      headers:  {
        'Content-Type': 'application/json',
        ...(data ? { 'Content-Length': Buffer.byteLength(data) } : {})
      }
    };
    const req = libHttp.request(opts, (res) => {
      let raw = '';
      res.setEncoding('utf8');
      res.on('data', c => raw += c);
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body: JSON.parse(raw) }); }
        catch (_) { resolve({ status: res.statusCode, body: raw }); }
      });
    });
    req.on('error', reject);
    req.setTimeout(15000, () => { req.destroy(); reject(new Error('API request timeout')); });
    if (data) req.write(data);
    req.end();
  });
}

async function getOrders(status = 'pending') {
  const res = await apiRequest('GET', `/api/orders?status=${status}`);
  return Array.isArray(res.body) ? res.body : [];
}

async function updateOrder(id, updates) {
  await apiRequest('PATCH', `/api/orders/${id}`, updates);
}

async function postPrinterStatus(status) {
  try {
    await apiRequest('POST', '/api/printer-status', status);
  } catch (_) { /* Non-critical */ }
}

// ── Download STL from URL ──────────────────────────────────────────

function downloadFile(urlStr, destPath) {
  return new Promise((resolve, reject) => {
    const { protocol } = new URL(urlStr);
    const lib = protocol === 'https:' ? https : http;
    const file = fs.createWriteStream(destPath);
    lib.get(urlStr, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        file.close();
        fs.unlinkSync(destPath);
        return resolve(downloadFile(res.headers.location, destPath));
      }
      res.pipe(file);
      file.on('finish', () => { file.close(); resolve(destPath); });
    }).on('error', (err) => { fs.unlink(destPath, () => {}); reject(err); });
  });
}

// ── Process a single order ────────────────────────────────────────

async function processOrder(order) {
  const bambu  = require('./bambu');
  const cfg    = getConfig();
  const tmpDir = path.join(__dirname, cfg.agent?.tempDir || 'temp_print_files');
  if (!fs.existsSync(tmpDir)) fs.mkdirSync(tmpDir, { recursive: true });

  log('PRINT', `Processing order ${order.id} — "${order.modelName}"`);

  // 1. Get STL
  let stlPath;
  if (order.stlLocalPath && fs.existsSync(order.stlLocalPath)) {
    stlPath = order.stlLocalPath;
    log('INFO', 'Using local STL file');
  } else if (order.stlUrl) {
    stlPath = path.join(tmpDir, `${order.id}.stl`);
    log('INFO', `Downloading STL from ${order.stlUrl}`);
    await updateOrder(order.id, { status: 'downloading' });
    await downloadFile(order.stlUrl, stlPath);
    log('OK', 'STL downloaded');
  } else {
    throw new Error('No STL file or URL in order');
  }

  // 2. Slice
  log('INFO', 'Slicing STL with Bambu Studio…');
  await updateOrder(order.id, { status: 'slicing' });
  const slicedPath = await bambu.sliceSTL(stlPath, tmpDir);
  log('OK', `Sliced → ${slicedPath}`);

  // 3. Upload via FTP
  log('INFO', 'Uploading .3mf to printer via FTP…');
  await updateOrder(order.id, { status: 'uploading' });
  const remoteFile = await bambu.uploadViaFTP(slicedPath);
  log('OK', `Uploaded: ${remoteFile}`);

  // 4. Send MQTT print command
  log('PRINT', 'Sending print command via MQTT…');
  await updateOrder(order.id, { status: 'starting_print' });
  await bambu.startPrint(remoteFile);

  // Done
  await updateOrder(order.id, { status: 'printing', remoteFile, slicedPath });
  log('OK', `Order ${order.id} is now PRINTING 🎉`);

  // Clean up downloaded STL
  if (order.stlUrl && fs.existsSync(stlPath)) fs.unlinkSync(stlPath);
}

// ── Config validation ─────────────────────────────────────────────

function validateConfig() {
  const cfg = getConfig();
  const p   = cfg.printer;
  const issues = [];
  if (!p.ip || p.ip === 'YOUR_PRINTER_IP_HERE')
    issues.push('printer.ip — not set (Settings → Network → IP Address on printer screen)');
  if (!p.serial || p.serial === 'YOUR_SERIAL_NUMBER_HERE')
    issues.push('printer.serial — not set (Settings → Device → Serial Number)');
  if (!p.accessCode || p.accessCode === 'YOUR_ACCESS_CODE_HERE')
    issues.push('printer.accessCode — not set (Settings → Network → LAN Mode → Access Code)');
  return issues;
}

// ── Main polling loop ─────────────────────────────────────────────

async function poll() {
  let pending;
  try {
    pending = await getOrders('pending');
  } catch (err) {
    log('WARN', `Could not reach API at ${API_BASE}: ${err.message}`);
    return;
  }
  if (!pending.length) return;

  log('INFO', `Found ${pending.length} pending order(s)`);

  for (const order of pending) {
    try {
      await updateOrder(order.id, { status: 'processing' });
      await processOrder(order);
    } catch (err) {
      log('ERROR', `Order ${order.id} failed: ${err.message}`);
      await updateOrder(order.id, { status: 'failed', error: err.message });
    }
  }
}

// ── PRINTER IDENTIFICATION ───────────────────────────────────────
const PRINTER_ID = process.env.VOXELIT_PRINTER_ID || process.argv[2] || 'default';

async function reportPrinterStatus() {
  try {
    const bambu  = require('./bambu');
    const status = await bambu.getStatus();
    await postPrinterStatus({ ...status, printerId: PRINTER_ID });
    if (status.online) log('OK', `[${PRINTER_ID}] Status: ${status.state} (${status.progress}%)`);
    else log('WARN', `[${PRINTER_ID}] Offline: ${status.reason}`);
  } catch (_) {}
}

async function checkPrinterCommands() {
  try {
    const res = await apiRequest('GET', `/api/printer/control?id=${PRINTER_ID}`);
    if (res.body && res.body.command) {
      const cmd = res.body.command;
      log('INFO', `[${PRINTER_ID}] Received command: ${cmd}`);
      
      const bambu = require('./bambu');
      await bambu.controlPrint(cmd);
      
      log('OK', `[${PRINTER_ID}] Executed: ${cmd}`);
      await apiRequest('DELETE', `/api/printer/control?id=${PRINTER_ID}`);
    }
  } catch (err) { }
}

// ── Boot ──────────────────────────────────────────────────────────

async function main() {
  console.log('\n');
  console.log('  🖨️   VOXELIT Print Agent v2');
  console.log('  ─────────────────────────────────────────────');
  console.log(`  Printer ID: ${PRINTER_ID}`);
  console.log(`  API:        ${API_BASE}`);
  console.log(`  Host:       ${os.hostname()}`);
  console.log(`  Config:     ${CONFIG_PATH}`);
  console.log('  ─────────────────────────────────────────────\n');

  const configIssues = validateConfig();
  if (configIssues.length) {
    log('WARN', 'Config incomplete — orders will queue but NOT print until fixed:');
    configIssues.forEach(i => console.log(`     → ${i}`));
    console.log('');
  } else {
    log('OK', `[${PRINTER_ID}] Config complete. Checking status…`);
    await reportPrinterStatus();
    console.log('');
  }

  const cfg        = getConfig();
  const intervalMs = (cfg.agent?.pollIntervalSeconds || 30) * 1000;
  log('INFO', `Polling ${API_BASE}/api/orders every ${cfg.agent?.pollIntervalSeconds || 30}s…\n`);

  await poll();
  setInterval(poll, intervalMs);
  setInterval(checkPrinterCommands, intervalMs / 2); 
  setInterval(reportPrinterStatus, intervalMs * 2);
}

main().catch(err => { log('ERROR', 'Fatal:', err.message); process.exit(1); });
