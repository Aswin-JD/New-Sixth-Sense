/**
 * api/payments/create-order.js — Initialize a Razorpay order
 */

'use strict';
const Razorpay = require('razorpay');

function readBody(req) {
  return new Promise((resolve) => {
    let raw = '';
    req.on('data', chunk => raw += chunk);
    req.on('end', () => {
      try { resolve(JSON.parse(raw)); }
      catch (_) { resolve({}); }
    });
  });
}

function parseCookies(str) {
  if (!str) return {};
  return Object.fromEntries(
    str.split(';').map(c => {
      const idx = c.indexOf('=');
      if (idx === -1) return [c.trim(), ''];
      return [c.slice(0, idx).trim(), decodeURIComponent(c.slice(idx + 1).trim())];
    })
  );
}

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }
  if (req.method !== 'POST') { res.status(405).json({ error: 'Method not allowed' }); return; }

  // 1. Verify user is authenticated
  const email = parseCookies(req.headers.cookie)['pf_user'];
  if (!email) {
    return res.status(401).json({ error: 'Unauthorized. Please log in first.' });
  }

  // 2. Read request body to get cart total
  const body = await readBody(req);
  let amount = 0;

  // SECURE CALCULATION: Recalculate from items array
  if (body.items && Array.isArray(body.items) && body.items.length > 0) {
    const BASE = 420;
    const INF_MULT = 1.09; // Fixed 65% infill multiplier (0.7 + 65 * 0.006)
    
    body.items.forEach(item => {
      let matMult = 1;
      if (item.material === 'ABS') matMult = 1.2;
      if (item.material === 'PETG') matMult = 1.3;
      if (item.material === 'Resin') matMult = 1.8;
      if (item.material === 'TPU') matMult = 1.5;

      let qualMult = 1; // Standard
      if (item.quality === 'Draft') qualMult = 0.8;
      if (item.quality === 'Ultra') qualMult = 1.4;

      const qty = item.quantity || 1;
      
      const itemPrice = Math.round(BASE * matMult * qualMult * INF_MULT) * qty;
      amount += itemPrice;
    });
  } else {
    // Fallback for older clients (Warning: Not fully secure)
    const amountStr = String(body.amount || '0').replace(/[^0-9.]/g, '');
    amount = parseFloat(amountStr);
  }

  if (!amount || amount <= 0) {
    return res.status(400).json({ error: 'Invalid cart amount' });
  }

  // 3. Initialize Razorpay Client
  const key_id = process.env.RAZORPAY_KEY_ID;
  const key_secret = process.env.RAZORPAY_KEY_SECRET;

  if (!key_id || !key_secret || key_id === 'YOUR_KEY_HERE') {
    // Development mode bypass — return a mock order ID
    console.log(`\n[PAYMENT] Dev Mode: Bypassing Razorpay for amount ₹${amount}\n`);
    return res.status(200).json({
      id: 'order_dev_' + Math.random().toString(36).slice(2, 10),
      currency: 'INR',
      amount: amount * 100, // Razorpay expects paise
      devMode: true
    });
  }

  const razorpay = new Razorpay({ key_id, key_secret });

  // 4. Create Razorpay Order
  try {
    const options = {
      amount: Math.round(amount * 100), // amount in smallest currency unit (paise)
      currency: "INR",
      receipt: "receipt_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6)
    };

    const order = await razorpay.orders.create(options);
    if (!order) {
      return res.status(500).json({ error: 'Razorpay failed to create order' });
    }

    res.status(200).json({
      id: order.id,
      currency: order.currency,
      amount: order.amount,
      key: key_id // Send public key to frontend for the widget
    });
  } catch (err) {
    console.error('[PAYMENT ERROR]', err);
    res.status(500).json({ error: 'Failed to create payment order' });
  }
};
