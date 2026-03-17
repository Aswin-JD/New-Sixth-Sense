/**
 * api/user/me.js — Check active session
 * Returns the logged-in user's email based on the pf_user HttpOnly cookie
 */

'use strict';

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

module.exports = function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }
  if (req.method !== 'GET') { res.status(405).json({ error: 'Method not allowed' }); return; }

  const cookies = parseCookies(req.headers.cookie);
  const email   = cookies['pf_user'];

  if (email && /^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
    res.status(200).json({ loggedIn: true, email });
  } else {
    res.status(200).json({ loggedIn: false });
  }
};
