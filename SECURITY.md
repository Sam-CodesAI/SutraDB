# Security Policy

## Supported Versions

Only the latest patch release in each active minor line receives security fixes:

| Package | Supported Version |
| :--- | :--- |
| `sutradb-core` (Rust / Python / Node.js / `sutradb-server`) | `6.3.x` |
| `sutradb-mcp` (npm MCP Server) | `0.2.x` |

Older minor versions (including the legacy `v5.5.0` Docker Hub image) are unsupported and should be upgraded or rebuilt from [`Dockerfile.cloud`](Dockerfile.cloud).

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a public GitHub issue:

- **Email:** [samarthknimangre@gmail.com](mailto:samarthknimangre@gmail.com)
- **Subject:** `[SECURITY] SutraDB — <short summary>`

Include as much of the following as you can:
- Affected component, version, or commit SHA
- Steps to reproduce or a minimal proof of concept
- Potential impact (e.g., auth/tenant isolation bypass, data loss, DoS, credential exposure)

You can expect an acknowledgment within **72 hours**. Once verified, we will coordinate a fix and advisory timeline before public disclosure.

## Deployment Security Notes

- Always place `sutradb-server` behind a TLS-terminating reverse proxy (Caddy, Nginx, Cloudflare, or Render) when exposing it over a network so Bearer API keys are never transmitted in plaintext.
- Never commit `.env*` files, admin keys, or object-storage credentials. SutraDB Cloud persists only key metadata (`key_id`, `key_prefix`, `role`) in Supabase; raw API keys are verified solely via SHA-256 hashes.
- Use `node:22-slim` (not `node:22-alpine`) when containerizing `sutradb-mcp`.
