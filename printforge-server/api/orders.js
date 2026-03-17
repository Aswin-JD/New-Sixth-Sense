/**
 * api/orders.js — Order queue (GET list + POST new)
 * Vercel Serverless Function
 *
 * Storage: Vercel KV (Redis) in production, local orders.json in dev.
 */

const storage = require('../lib/storage');

function readBodyAsString(req) {
  return new Promise((resolve) => {
    let raw = '';
    req.on('data', chunk => raw += chunk);
    req.on('end', () => resolve(raw));
  });
}

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }

  // ── GET /api/orders ────────────────────────────────────────────
  if (req.method === 'GET') {
    let orders = await storage.getOrders();
    const { status } = req.query || {};
    if (status) orders = orders.filter(o => o.status === status);
    res.status(200).json([...orders].reverse());
    return;
  }

  // ── POST /api/orders ───────────────────────────────────────────
  if (req.method === 'POST') {
    const bodyStr = await readBodyAsString(req);
    let body = {};
    try { body = JSON.parse(bodyStr); } catch (_) {}

    const secret = process.env.RAZORPAY_KEY_SECRET;

    // Verify Signature if not in dev mode
    if (secret && secret !== 'YOUR_KEY_HERE' && body.razorpay_signature) {
      const crypto = require('crypto');
      const expectedSignature = crypto.createHmac('sha256', secret)
        .update(body.razorpay_order_id + "|" + body.razorpay_payment_id)
        .digest('hex');
      
      if (expectedSignature !== body.razorpay_signature) {
        return res.status(400).json({ error: 'Invalid payment signature' });
      }
    }

    const orderId = 'ORD-' + Math.random().toString(36).slice(2, 10).toUpperCase();

    const order = {
      id:           orderId,
      createdAt:    new Date().toISOString(),
      updatedAt:    new Date().toISOString(),
      status:       'pending',
      paymentId:    body.razorpay_payment_id || 'dev_payment',
      modelName:    body.modelName    || 'Unknown Model',
      modelId:      body.modelId      || null,
      stlUrl:       body.stlUrl       || null,
      stlLocalPath: body.stlLocalPath || null,
      material:     body.material     || 'PLA',
      quality:      body.quality      || 'Standard',
      color:        body.color        || '#ffffff',
      quantity:     body.quantity     || 1,
      price:        body.price        || 0,
      thumb:        body.thumb        || null,
      customer:     {
        name:  body.customer?.name  || 'Customer',
        email: body.customer?.email || '',
        note:  body.customer?.note  || ''
      }
    };

    await storage.addOrder(order);
    console.log('[Order] New order secured:', order.id, order.modelName);

    // Send Confirmation Email
    const resendKey = process.env.RESEND_API_KEY;
    const email = order.customer.email;
    if (resendKey && resendKey !== 'YOUR_RESEND_KEY_HERE' && email) {
      const { Resend } = require('resend');
      const resend = new Resend(resendKey);
      const fromEmail = process.env.RESEND_FROM_EMAIL || 'onboarding@resend.dev';
      try {
        await resend.emails.send({
          from: `Voxelit <${fromEmail}>`,
          to: [email],
          subject: `Voxelit Order Confirmed #${order.id}`,
          html: `<div style="font-family:sans-serif;color:#080808;">
            <h1>Thanks for your order!</h1>
            <p>We've received your order for <strong>${order.modelName}</strong>.</p>
            <p>Amount paid: ₹${order.price.toFixed(2)}</p>
            <p>Your order ID is: <strong>${order.id}</strong></p>
            <p>Track your order status at: <a href="https://voxelit.vercel.app/track.html?id=${order.id}">Track Order</a></p>
          </div>`
        });
      } catch (err) {
        console.error('[Email Error]', err);
      }
    }

    res.status(201).json({ success: true, orderId: order.id, order });
    return;
  }

  res.status(405).json({ error: 'Method not allowed' });
};
