/**
 * api/user/orders.js — Fetch order history for the logged-in user
 */

'use strict';
const storage = require('../../lib/storage');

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
  if (req.method !== 'GET') { res.status(405).json({ error: 'Method not allowed' }); return; }

  const email = parseCookies(req.headers.cookie)['pf_user'];
  
  if (!email) {
    return res.status(401).json({ error: 'Unauthorized' });
  }

  try {
    const allOrders = await storage.getOrders();
    // Filter orders by the customer's secure email cookie
    const userOrders = allOrders.filter(o => o.customer && o.customer.email === email);
    
    // Return latest first
    res.status(200).json(userOrders.reverse());
  } catch (err) {
    console.error('[USER ORDERS ERROR]', err);
    res.status(500).json({ error: 'Failed to fetch orders' });
  }
};
