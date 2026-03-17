/**
 * api/admin-login.js — Admin login token setter
 * Sets the pf_admin_token cookie after verifying the submitted password.
 */

'use strict';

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

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }
  if (req.method !== 'POST') { res.status(405).json({ error: 'Method not allowed' }); return; }

  // Manually parse body — Vercel doesn't auto-parse in plain Node.js functions
  const body     = await readBody(req);
  const secret   = (process.env.ADMIN_SECRET || 'changeme').trim();
  const password = (body.password || '').trim();

  console.log('[AdminLogin] Password attempt received (length:', password.length, ')');

  if (!password || password !== secret) {
    res.status(401).json({ error: 'Invalid password' });
    return;
  }

  const maxAge = 60 * 60 * 24 * 30; // 30 days
  res.setHeader('Set-Cookie',
    `pf_admin_token=${secret}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAge}; Secure`
  );
  res.status(200).json({ ok: true });
};
