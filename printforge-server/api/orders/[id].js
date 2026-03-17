/**
 * api/orders/[id].js — Single order GET + PATCH
 * Vercel Serverless Function (dynamic route)
 */

const storage = require('../../lib/storage');

function readBodyAsString(req) {
  return new Promise((resolve) => {
    let raw = '';
    req.on('data', chunk => raw += chunk);
    req.on('end', () => resolve(raw));
  });
}

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }

  const { id } = req.query;

  // ── GET /api/orders/:id ───────────────────────────────────────
  if (req.method === 'GET') {
    const order = await storage.getOrder(id);
    if (!order) { res.status(404).json({ error: 'Order not found' }); return; }
    res.status(200).json(order);
    return;
  }

  // ── PATCH /api/orders/:id ─────────────────────────────────────
  if (req.method === 'PATCH') {
    const bodyStr = await readBodyAsString(req);
    let updates = {};
    try { updates = JSON.parse(bodyStr); } catch (_) {}

    const oldOrder = await storage.getOrder(id);
    if (!oldOrder) { res.status(404).json({ error: 'Order not found' }); return; }

    const newOrder = await storage.updateOrder(id, updates);

    // If status changed, send an email
    if (updates.status && updates.status !== oldOrder.status) {
      const email = newOrder.customer?.email;
      const resendKey = process.env.RESEND_API_KEY;
      
      if (email && resendKey && resendKey !== 'YOUR_RESEND_KEY_HERE') {
        const { Resend } = require('resend');
        const resend = new Resend(resendKey);
        const fromEmail = process.env.RESEND_FROM_EMAIL || 'onboarding@resend.dev';

        let subject = '';
        let html = '';

        if (updates.status === 'printing') {
          subject = `Voxelit Update: Printing Started 🖨️ (#${newOrder.id})`;
          html = `<div style="font-family:sans-serif;color:#111;">
            <h2>Printing Started!</h2>
            <p>Your 3D model is now on the Bambu Lab A1 printer.</p>
            <p>Model: <strong>${newOrder.modelName}</strong></p>
            <br><a href="https://voxelit.vercel.app/track.html?id=${newOrder.id}" style="padding:10px 16px;background:#e8a020;color:#000;text-decoration:none;font-weight:bold;border-radius:4px;">Track Live Status</a>
          </div>`;
        } else if (updates.status === 'done') {
          subject = `Voxelit Update: Print Complete 🎉 (#${newOrder.id})`;
          html = `<div style="font-family:sans-serif;color:#111;">
            <h2>Print Complete!</h2>
            <p>Your model has finished printing successfully. We are preparing it for shipment.</p>
            <p>Model: <strong>${newOrder.modelName}</strong></p>
          </div>`;
        } else if (updates.status === 'shipped') {
          const carrier = updates.shippingCarrier || 'Standard Courier';
          const tracking = updates.trackingId || 'N/A';
          subject = `Voxelit Update: Shipped 🚚 (#${newOrder.id})`;
          html = `<div style="font-family:sans-serif;color:#111;">
            <h2>Your Order is on the way!</h2>
            <p>We've handed over your print to our shipping partner.</p>
            <p><strong>Carrier:</strong> ${carrier}</p>
            <p><strong>Tracking ID:</strong> <code>${tracking}</code></p>
            <p>Model: <strong>${newOrder.modelName}</strong></p>
            <br><p>Expect delivery within 3-5 business days.</p>
          </div>`;
        }

        if (subject && html) {
          try {
            await resend.emails.send({
              from: `Voxelit <${fromEmail}>`,
              to: [email],
              subject,
              html
            });
          } catch (err) {
            console.error('[Email Error PATCH]', err);
          }
        }
      }
    }

    res.status(200).json(newOrder);
    return;
  }

  res.status(405).json({ error: 'Method not allowed' });
};
