/**
 * api/auth/google.js — Google ID Token Verification
 * Vercel Serverless Function
 */

const { OAuth2Client } = require('google-auth-library');
const storage = require('../../lib/storage');

const CLIENT_ID = process.env.GOOGLE_CLIENT_ID;
const client = new OAuth2Client(CLIENT_ID);

function readBodyAsString(req) {
  return new Promise((resolve) => {
    let raw = '';
    req.on('data', chunk => raw += chunk);
    req.on('end', () => resolve(raw));
  });
}

module.exports = async function handler(req, res) {
  if (req.method === 'OPTIONS') { res.status(204).end(); return; }
  if (req.method !== 'POST') { res.status(405).json({ error: 'Method not allowed' }); return; }

  const bodyStr = await readBodyAsString(req);
  let body = {};
  try { body = JSON.parse(bodyStr); } catch (_) {}

  const token = body.credential;
  if (!token) { return res.status(400).json({ error: 'Missing credential' }); }

  if (!CLIENT_ID) {
    console.error('[Google Auth] GOOGLE_CLIENT_ID is not set in environment variables.');
    return res.status(500).json({ error: 'Google Auth is misconfigured on the server' });
  }

  try {
    const ticket = await client.verifyIdToken({
      idToken: token,
      audience: CLIENT_ID,
    });
    const payload = ticket.getPayload();
    const email = payload['email'];

    if (!email) {
      return res.status(400).json({ error: 'Could not extract email from Google token' });
    }

    // Success — Issue a secure cookie (reusing the same logic as OTP verify)
    // In a real app, we'd set a secure httpOnly cookie here. 
    // For now, we return the email and let the frontend store it.
    // (Note: The existing pf_user token logic should be consolidated later)
    
    res.setHeader('Set-Cookie', `pf_user_token=${Buffer.from(email).toString('base64')}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000`);

    res.status(200).json({ success: true, email });
  } catch (err) {
    console.error('[Google Auth Error]', err.message);
    res.status(401).json({ error: 'Invalid Google token' });
  }
};
