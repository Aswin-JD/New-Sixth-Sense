/**
 * lib/storage.js — Storage Abstraction Layer
 *
 * In production (Vercel + Upstash Redis): uses @upstash/redis
 * In development (local):                falls back to orders.json file
 *
 * Vercel injects UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN
 * when you connect an Upstash Redis via the Vercel Marketplace.
 */

'use strict';

const path = require('path');
const fs   = require('fs');

const ORDERS_FILE = path.join(__dirname, '..', 'orders.json');
const PRINTER_KEY     = 'voxelit:printer_status';
const PRINTER_CMD_KEY = 'voxelit:printer_cmd';

// ── Detect production Redis ────────────────────────────────────────
const USE_KV = !!(process.env.UPSTASH_REDIS_REST_URL && process.env.UPSTASH_REDIS_REST_TOKEN);

let redis;
const localMem = { status: { online: false }, printerCmd: null };

if (USE_KV) {
  try {
    const { Redis } = require('@upstash/redis');
    redis = Redis.fromEnv();
    console.log('[storage] Upstash Redis connected');
  } catch (err) {
    console.warn('[storage] Redis connection failed:', err.message);
  }
}

// ── Local file helpers ────────────────────────────────────────────
function fileReadOrders() {
  try { return JSON.parse(fs.readFileSync(ORDERS_FILE, 'utf8')); }
  catch (_) { return []; }
}
function fileWriteOrders(orders) {
  fs.writeFileSync(ORDERS_FILE, JSON.stringify(orders, null, 2));
}

// ── Public API ────────────────────────────────────────────────────

async function getOrders() {
  if (redis) {
    const ids = await redis.lrange('voxelit:order_ids', 0, -1);
    if (!ids || !ids.length) return [];
    const orders = await Promise.all(ids.map(id => redis.get(`voxelit:order:${id}`)));
    return orders.filter(Boolean);
  }
  return fileReadOrders();
}

async function getOrder(id) {
  if (redis) return redis.get(`voxelit:order:${id}`);
  return fileReadOrders().find(o => o.id === id) || null;
}

async function addOrder(order) {
  if (redis) {
    await redis.set(`voxelit:order:${order.id}`, JSON.stringify(order));
    await redis.rpush('voxelit:order_ids', order.id);
    return order;
  }
  const orders = fileReadOrders();
  orders.push(order);
  fileWriteOrders(orders);
  return order;
}

async function updateOrder(id, updates) {
  if (redis) {
    const raw = await redis.get(`voxelit:order:${id}`);
    if (!raw) return null;
    const existing = typeof raw === 'string' ? JSON.parse(raw) : raw;
    const updated  = { ...existing, ...updates, updatedAt: new Date().toISOString() };
    await redis.set(`voxelit:order:${id}`, JSON.stringify(updated));
    return updated;
  }
  const orders = fileReadOrders();
  const idx    = orders.findIndex(o => o.id === id);
  if (idx === -1) return null;
  orders[idx]  = { ...orders[idx], ...updates, updatedAt: new Date().toISOString() };
  fileWriteOrders(orders);
  return orders[idx];
}

// ── PRINTER STATUS (FLEET MANAGEMENT) ──────────────────────────
async function getPrinterIDs() {
  if (redis) return await redis.smembers('voxelit:printer_ids');
  return ['default'];
}

async function getPrinterStatus(printerId = 'default') {
  if (redis) {
    const raw = await redis.get(`voxelit:printer:${printerId}:status`);
    return typeof raw === 'string' ? JSON.parse(raw) : raw;
  }
  return localMem.status;
}

async function setPrinterStatus(status, printerId = 'default') {
  if (redis) {
    if (printerId) await redis.sadd('voxelit:printer_ids', printerId);
    await redis.set(`voxelit:printer:${printerId}:status`, JSON.stringify(status));
  } else {
    localMem.status = status;
  }
}

// ── PRINTER COMMANDS (ADMIN CONTROLS) ──────────────────────────
async function getPrinterCommand(printerId = 'default') {
  if (redis) return await redis.get(`voxelit:printer:${printerId}:cmd`);
  return localMem.printerCmd;
}

async function setPrinterCommand(cmd, printerId = 'default') {
  if (redis) {
    await redis.set(`voxelit:printer:${printerId}:cmd`, cmd, { ex: 300 });
  } else {
    localMem.printerCmd = cmd;
  }
}

async function clearPrinterCommand(printerId = 'default') {
  if (redis) {
    await redis.del(`voxelit:printer:${printerId}:cmd`);
  } else {
    localMem.printerCmd = null;
  }
}

// ── Auth & OTPs ───────────────────────────────────────────────────

const localOTPs = new Map();

async function setOTP(email, otp) {
  if (redis) {
    await redis.set(`voxelit:otp:${email}`, otp, { ex: 300 });
    return;
  }
  localOTPs.set(email, otp);
  setTimeout(() => localOTPs.delete(email), 5 * 60 * 1000);
}

async function getOTP(email) {
  if (redis) return redis.get(`voxelit:otp:${email}`);
  return localOTPs.get(email) || null;
}

async function deleteOTP(email) {
  if (redis) { await redis.del(`voxelit:otp:${email}`); return; }
  localOTPs.delete(email);
}

module.exports = {
  getOrders, getOrder, addOrder, updateOrder,
  getPrinterIDs, getPrinterStatus, setPrinterStatus,
  getPrinterCommand, setPrinterCommand, clearPrinterCommand,
  setOTP, getOTP, deleteOTP
};
