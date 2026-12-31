import path from "node:path";
import type { NextConfig } from "next";

function resolveOrigin(rawUrl: string | undefined, fallback: string): string {
  try {
    return new URL((rawUrl || fallback).trim()).origin;
  } catch {
    return fallback;
  }
}

const publicSutraOrigin = resolveOrigin(
  process.env.NEXT_PUBLIC_SUTRADB_PUBLIC_URL,
  "https://sutradb.onrender.com",
);

const connectSources = Array.from(
  new Set([
    "'self'",
    "https://*.supabase.co",
    "wss://*.supabase.co",
    "https://sutradb.onrender.com",
    publicSutraOrigin,
  ]),
).join(" ");

// Note: Next.js static/cacheComponents pages emit inline RSC bootstrap scripts, so
// adding a script hash/nonce here without dynamic per-request middleware would disable
// `'unsafe-inline'` in CSP3 and break hydration. Frame, object, base, form, and connect
// directives remain strictly locked down.
const CONTENT_SECURITY_POLICY = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob: https://avatars.githubusercontent.com https://lh3.googleusercontent.com",
  "font-src 'self' data:",
  `connect-src ${connectSources}`,
  "frame-ancestors 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "object-src 'none'",
  "upgrade-insecure-requests",
].join("; ");

const SECURITY_HEADERS = [
  { key: "X-Frame-Options", value: "DENY" },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), interest-cohort=()" },
  { key: "Strict-Transport-Security", value: "max-age=63072000; includeSubDomains; preload" },
  { key: "Content-Security-Policy", value: CONTENT_SECURITY_POLICY },
];

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  images: {
    remotePatterns: [
      {
        protocol: "https",
        hostname: "avatars.githubusercontent.com",
      },
      {
        protocol: "https",
        hostname: "lh3.googleusercontent.com",
      },
    ],
  },
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: SECURITY_HEADERS,
      },
    ];
  },
  turbopack: {
    root: path.resolve(__dirname),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
