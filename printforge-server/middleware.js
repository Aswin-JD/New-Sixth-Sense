/**
 * middleware.js — Vercel Edge Middleware
 *
 * Protects /admin and /admin.html behind a cookie check.
 * Returns undefined (pass-through) for authenticated users.
 * Redirects unauthenticated users to /admin-login.
 *
 * Set ADMIN_SECRET in Vercel: Settings → Environment Variables
 */

export const config = {
  matcher: ['/admin', '/admin.html']
};

export default function middleware(request) {
  const secret = process.env.ADMIN_SECRET || 'changeme';
  const cookie = parseCookies(request.headers.get('cookie') || '');
  const token  = cookie['pf_admin_token'];

  // ✅ Authenticated — let request pass through to origin (return undefined)
  if (token === secret) {
    return;
  }

  // ❌ Not authenticated — redirect to login page
  const url      = new URL(request.url);
  const loginUrl = new URL('/admin-login', url.origin);
  loginUrl.searchParams.set('redirect', url.pathname);

  return Response.redirect(loginUrl.toString(), 302);
}

function parseCookies(str) {
  if (!str) return {};
  return Object.fromEntries(
    str.split(';').map(c => {
      const idx = c.indexOf('=');
      if (idx === -1) return [c.trim(), ''];
      return [c.slice(0, idx).trim(), c.slice(idx + 1).trim()];
    })
  );
}
