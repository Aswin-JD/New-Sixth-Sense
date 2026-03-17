/**
 * api/proxy.js — Catch-all Thingiverse API proxy
 * Vercel Serverless Function
 *
 * Handles ALL /api/* requests that aren't reserved routes (orders, printer-status).
 * Proxies them straight to api.thingiverse.com keeping the path intact.
 *
 * e.g.  /api/popular         → api.thingiverse.com/popular
 *        /api/things/12345    → api.thingiverse.com/things/12345
 *        /api/things/12345/files → api.thingiverse.com/things/12345/files
 */

const https = require('https');
const url   = require('url');

const TV_TOKEN = process.env.TV_TOKEN || '20a6b1de56298e525d7ca0faefde2080';
const TV_BASE  = 'api.thingiverse.com';

// Reserved paths — handled by other serverless functions, don't proxy these
const RESERVED = ['/api/orders', '/api/printer-status'];

function tvFetch(tvPath, isDownload) {
  return new Promise((resolve, reject) => {
    const sep  = tvPath.includes('?') ? '&' : '?';
    const reqPath = `/${tvPath}${sep}access_token=${TV_TOKEN}`;
    const opts = {
      hostname: TV_BASE,
      path:     reqPath,
      method:   'GET',
      headers:  { 'User-Agent': 'VOXELIT/2.0', 'Accept': 'application/json' }
    };

    const req = https.get(opts, (res) => {
      // Follow redirects (for STL downloads)
      if (res.statusCode > 300 && res.statusCode < 400 && res.headers.location) {
        https.get(res.headers.location, (r) => {
          if (isDownload) {
            resolve({ status: r.statusCode, headers: r.headers, stream: r });
          } else {
            let raw = ''; r.setEncoding('utf8');
            r.on('data', c => raw += c);
            r.on('end', () => {
              try { resolve({ status: r.statusCode, body: JSON.parse(raw) }); }
              catch (_) { resolve({ status: r.statusCode, body: raw }); }
            });
          }
        }).on('error', reject);
        return;
      }

      if (isDownload) {
        resolve({ status: res.statusCode, headers: res.headers, stream: res });
        return;
      }

      let raw = ''; res.setEncoding('utf8');
      res.on('data', c => raw += c);
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body: JSON.parse(raw) }); }
        catch (e) { reject(new Error('JSON parse error: ' + e.message + '\nRaw: ' + raw.slice(0, 100))); }
      });
    });
    req.on('error', reject);
    req.setTimeout(15000, () => { req.destroy(); reject(new Error('Thingiverse request timeout')); });
  });
}

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }

  const parsed   = url.parse(req.url, true);
  const pathname = parsed.pathname;

  // Guard: don't proxy reserved internal routes
  if (RESERVED.some(r => pathname.startsWith(r))) {
    res.status(404).json({ error: 'Not found' });
    return;
  }

  // Strip /api/ prefix to get the Thingiverse path
  let tvPath = pathname.replace(/^\/api\//, '').replace(/^\/+/, '');

  // Re-append query string (excluding access_token if somehow present)
  const qs = Object.entries(parsed.query)
    .filter(([k]) => k !== 'access_token')
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
    .join('&');
  if (qs) tvPath += '?' + qs;

  const isDownload = tvPath.includes('/download');

  console.log('[TV Proxy]', tvPath);

  try {
    const apiRes = await tvFetch(tvPath, isDownload);

    if (isDownload) {
      res.setHeader('Content-Type',        apiRes.headers['content-type'] || 'application/octet-stream');
      res.setHeader('Content-Disposition', apiRes.headers['content-disposition'] || '');
      apiRes.stream.pipe(res);
      return;
    }

    res.status(apiRes.status).json(apiRes.body);
  } catch (err) {
    console.error('[TV Proxy ERROR]', err.message);
    res.status(502).json({ error: err.message });
  }
};
