import type { ApiKeyRole } from "@/lib/types";

export function buildMcpConfigJson(params: {
  publicUrl: string;
  tenantNamespace: string;
  apiKey?: string;
  defaultCollection?: string;
}): string {
  const cleanUrl = params.publicUrl.replace(/\/+$/, "");
  const cleanCollection = (params.defaultCollection || "agent_memory").trim() || "agent_memory";
  return JSON.stringify(
    {
      mcpServers: {
        sutradb: {
          command: "npx",
          args: ["-y", "sutradb-mcp"],
          env: {
            SUTRA_URL: cleanUrl,
            SUTRA_API_KEY: params.apiKey || "sk_sutra_your_key",
            SUTRA_NAMESPACE: params.tenantNamespace,
            SUTRA_COLLECTION: cleanCollection,
          },
        },
      },
    },
    null,
    2,
  );
}

export function buildAgentSkillMarkdown(params: {
  publicUrl: string;
  tenantNamespace: string;
  collectionSuffix?: string;
  role?: ApiKeyRole;
  apiKey?: string;
}): string {
  const cleanUrl = params.publicUrl.replace(/\/+$/, "");
  const suffix = (params.collectionSuffix || "docs").trim() || "docs";
  const exampleCollection = `${params.tenantNamespace}_${suffix}`;
  const keyPlaceholder = params.apiKey || "sk_sutra_your_key";
  const isReadOnly = params.role === "read";

  return `---
name: sutradb-cloud
description: Connect Cursor, Claude Code, Windsurf, or Antigravity agents to SutraDB Cloud (v6.3) workspace ${params.tenantNamespace}.
---

# SutraDB Cloud Agent Skill (${params.tenantNamespace})

- **Base URL:** \`${cleanUrl}\`
- **MCP Server:** \`npx -y sutradb-mcp\` (\`SUTRA_URL\`, \`SUTRA_API_KEY\`, \`SUTRA_NAMESPACE\`, \`SUTRA_COLLECTION\`)
- **Workspace ID Prefix:** \`${params.tenantNamespace}_\` (Every collection must start with \`${params.tenantNamespace}_\`, e.g. \`${exampleCollection}\`)
- **Auth Header:** \`Authorization: Bearer ${keyPlaceholder}\` (Never send both \`Authorization\` and \`X-API-Key\`)
- **Key Scope:** ${isReadOnly ? "Read-Only (`role: read` — `POST /collections/{name}/query` & `GET` reads only)" : "Full Access (`role: admin` scoped strictly to prefix `" + params.tenantNamespace + "_`)"}

## Query Endpoint (Hybrid + Time-Decay + ISO-8601 Date Filters)
\`\`\`bash
curl -sS -X POST "${cleanUrl}/collections/${exampleCollection}/query" \\
  -H "Authorization: Bearer ${keyPlaceholder}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "hybrid memory search",
    "top_k": 5,
    "hybrid": true,
    "filter": {"created_at": {"$gte": "2026-01-01T00:00:00Z"}},
    "time_decay": {"field": "created_at", "scale_seconds": 86400, "curve": "exponential", "weight": 0.65}
  }'
\`\`\`
${
  isReadOnly
    ? ""
    : `
## Upsert Memory with v6.3 TTL & Atomic Superseding
\`\`\`bash
curl -sS -X POST "${cleanUrl}/collections/${exampleCollection}/upsert" \\
  -H "Authorization: Bearer ${keyPlaceholder}" \\
  -H "Content-Type: application/json" \\
  -d '{"documents":[{"id":"doc_1","vector":[0.9,0.1,0.0,0.0],"text":"User prefers concise Rust examples","logical_key":"user_style","ttl_secs":2592000,"metadata":{"created_at":"2026-12-19T00:00:00Z"}}]}'
\`\`\`
`
}
## Rules
1. Supported metadata filter operators: \`$eq\`, \`$ne\`, \`$gt\`, \`$gte\`, \`$lt\`, \`$lte\`, \`$in\`, \`$nin\`, \`$contains\`, \`$all\`, \`$size\`, \`$exists\`, \`$regex\`, \`$geo_within\`, \`$geo_box\`, \`$and\`, \`$or\`, \`$not\` (max depth 32). Unknown \`$\` operators return HTTP 400.
2. On HTTP \`429 Too Many Requests\`, honor the \`Retry-After\` response header.
`;
}
