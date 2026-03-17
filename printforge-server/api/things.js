/**
 * api/things.js — Thingiverse API proxy
 * Vercel Serverless Function
 * 
 * Handles all /api/things/* routes.
 * Strips the /api/things prefix and proxies to api.thingiverse.com
 */

const https = require('https');
const url   = require('url');

const TV_TOKEN = process.env.TV_TOKEN || '20a6b1de56298e525d7ca0faefde2080';
const TV_BASE  = 'api.thingiverse.com';

function tvFetch(tvPath, isDownload) {
  return new Promise((resolve, reject) => {
    const sep  = tvPath.includes('?') ? '&' : '?';
    const path = `/${tvPath}${sep}access_token=${TV_TOKEN}`;
    const opts = { hostname: TV_BASE, path, headers: { 'User-Agent': 'VOXELIT/2.0' } };

    const req = https.get(opts, (res) => {
      // Follow redirects (for STL downloads)
      if (res.statusCode > 300 && res.statusCode < 400 && res.headers.location) {
        https.get(res.headers.location, (r) => {
          if (isDownload) { resolve({ status: r.statusCode, headers: r.headers, stream: r }); }
          else {
            let raw = ''; r.setEncoding('utf8');
            r.on('data', c => raw += c);
            r.on('end', () => resolve({ status: r.statusCode, body: JSON.parse(raw) }));
          }
        }).on('error', reject);
        return;
      }
      if (isDownload) { resolve({ status: res.statusCode, headers: res.headers, stream: res }); return; }
      let raw = ''; res.setEncoding('utf8');
      res.on('data', c => raw += c);
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body: JSON.parse(raw) }); }
        catch (e) { reject(new Error('JSON parse error: ' + e.message)); }
      });
    });
    req.on('error', reject);
    req.setTimeout(15000, () => { req.destroy(); reject(new Error('Timeout')); });
  });
}

module.exports = async function handler(req, res) {
  // Handle CORS preflight
  if (req.method === 'OPTIONS') {
    res.status(204).end(); return;
  }

  // Build the Thingiverse path from the request URL
  // e.g. /api/things/12345/files → things/12345/files
  const parsed    = url.parse(req.url, true);
  let tvPath      = parsed.pathname
    .replace(/^\/api\/things\/?/, 'things/')
    .replace(/^\/+/, '');

  // Re-attach query string (page, per_page, etc.) — but not our added params
  const qs = Object.entries(parsed.query)
    .filter(([k]) => k !== 'access_token')
    .map(([k, v]) => `${k}=${encodeURIComponent(v)}`)
    .join('&');
  if (qs) tvPath += (tvPath.includes('?') ? '&' : '?') + qs;

  const isDownload = tvPath.includes('/download');

  try {
    console.log('[TV]', tvPath);
    const apiRes = await tvFetch(tvPath, isDownload);

    if (isDownload) {
      res.setHeader('Content-Type', apiRes.headers['content-type'] || 'application/octet-stream');
      res.setHeader('Content-Disposition', apiRes.headers['content-disposition'] || '');
      apiRes.stream.pipe(res); return;
    }

    const { status, body } = apiRes;
    res.status(status).json(body);
  } catch (err) {
    console.error('[TV ERROR]', err.message);
    res.status(502).json({ error: err.message });
  }
};
