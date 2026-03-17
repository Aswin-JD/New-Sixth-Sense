/**
 * api/printer/control.js — Relay Pause/Stop commands to specific printers
 */

const storage = require('../../lib/storage');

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

  const { id } = req.query;
  const printerId = id || 'default';

  // Admin authentication check for POST (creating command)
  if (req.method === 'POST') {
    const adminToken = parseCookies(req.headers.cookie)['pf_admin'];
    if (!adminToken) return res.status(401).json({ error: 'Unauthorized' });

    const body = await readBody(req);
    if (!body.command) return res.status(400).json({ error: 'Command required' });

    const targetId = body.printerId || printerId;
    // Store the command (e.g. 'pause', 'resume', 'stop') in Redis
    await storage.setPrinterCommand(body.command, targetId);
    return res.status(200).json({ ok: true });
  }

  // Local print-agent.js polling this endpoint to get the command
  if (req.method === 'GET') {
    const cmd = await storage.getPrinterCommand(printerId);
    return res.status(200).json({ command: cmd || null });
  }

  // Local print-agent.js clearing the command after execution
  if (req.method === 'DELETE') {
    await storage.clearPrinterCommand(printerId);
    return res.status(200).json({ ok: true });
  }

  res.status(405).json({ error: 'Method not allowed' });
};
