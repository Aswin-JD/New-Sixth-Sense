/**
 * api/printer-status.js — Multi-printer dynamic status endpoint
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

  // ── POST /api/printer-status (Used by print-agent) ────────────
  if (req.method === 'POST') {
    const bodyStr = await readBodyAsString(req);
    let body = {};
    try { body = JSON.parse(bodyStr); } catch (_) {}
    
    const printerId = body.printerId || 'default';
    await storage.setPrinterStatus(
      { ...body, updatedAt: new Date().toISOString() }, 
      printerId
    );
    
    // Check for pending commands for THIS specific printer
    const cmd = await storage.getPrinterCommand(printerId);
    if (cmd) {
      await storage.clearPrinterCommand(printerId); // consume command
      return res.status(200).json({ ok: true, command: cmd });
    }

    res.status(200).json({ ok: true });
    return;
  }

  // ── GET /api/printer-status ───────────────────────────────────
  if (req.method === 'GET') {
    const { id } = req.query;

    if (id) {
      // Single printer status
      const status = await storage.getPrinterStatus(id);
      return res.status(200).json(status || { online: false, id });
    }

    // List all printers
    const ids = await storage.getPrinterIDs();
    const fleet = await Promise.all(ids.map(async pid => {
      const s = await storage.getPrinterStatus(pid);
      return { id: pid, ...(s || { online: false }) };
    }));
    
    res.status(200).json(fleet);
    return;
  }

  res.status(405).json({ error: 'Method not allowed' });
};
