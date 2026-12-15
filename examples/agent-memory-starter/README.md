# SutraDB AI Agent Memory Starter (Python & Node.js)

Copy-pasteable starter showing why **Hybrid BM25 + Vector** and **Time-Decay RRF** solve the two places vector-only agent memory breaks:

1. **Exact Identifiers & Rare Proper Nouns (`sk-stg-0041`, `Kestrel-9x`)** — Dense embeddings blur opaque keys and product codenames; SutraDB fuses BM25 + HNSW via RRF so exact tokens hit `#1`.
2. **Evolving User Preferences** — Two identical-topic memories conflict across time (45 days old vs. 1 hour old); SutraDB's native `time_decay` (`exponential`, 7-day half-life) boosts the latest preference to `#1` automatically.

Runs **$0 locally** on embedded `sutradb-core` with zero external LLM keys required, or switches to **SutraDB Cloud** by setting `SUTRA_URL` and `SUTRA_API_KEY`.

---

## 1. Run Locally ($0, Zero External Keys)

```bash
# Python (requires sutradb-core==6.2.0)
pip install sutradb-core==6.2.0
python3 examples/agent-memory-starter/python/agent_memory.py

# Node.js (requires sutradb-core@^6.2.0)
npm install sutradb-core@^6.2.0
node examples/agent-memory-starter/node/agent_memory.mjs
```

### Optional Neural Embeddings & Cloud Switch

| Env Var | Default | Behavior |
| :--- | :--- | :--- |
| `SUTRA_DATA_DIR` | `./sutra_agent_memory` | Local disk directory in embedded mode |
| `SUTRA_URL` + `SUTRA_API_KEY` | *(unset)* | Switches seamlessly to **SutraDB Cloud** (`SutraClient`) |
| `SUTRA_NAMESPACE` | *(unset)* | Prefix for Cloud tenant collections (e.g. `t_demo`) |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | *(unset)* | Upgrades vectors from $0 local fallback to neural 384-D embeddings |

---

## 2. Wire Into Your Agent (10-Line Snippets)

### LangChain (Python)

```python
from sutradb import DefaultEmbeddingFunction
from sutradb.integrations.langchain import SutraDBVectorStore

store = SutraDBVectorStore(
    collection_name="agent_memory",
    dimension=384,
    embedding_function=DefaultEmbeddingFunction(dimension=384),
    persist_directory="./sutra_agent_memory",
    hybrid=True,
)
retriever = store.as_retriever()
```

### Vercel AI SDK (TypeScript)

```ts
import { tool } from "ai";
import { z } from "zod";
import { SutraDB } from "sutradb-core";

const memory = new SutraDB("./sutra_agent_memory").getOrCreateCollection("agent_memory", 384);
export const recallMemory = tool({
  description: "Search agent memory with hybrid BM25 + vector + 7-day recency boost",
  parameters: z.object({ query: z.string() }),
  execute: async ({ query }) =>
    memory.query({ vector: await embed(query), text: query, topK: 4, hybrid: true, timeDecay: { field: "created_at", scaleSeconds: 7 * 86400, curve: "exponential", weight: 0.75 } }),
});
```
