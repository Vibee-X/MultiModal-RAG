# MM-RAG Lab — Multimodal Retrieval-Augmented Generation

**A working prototype for the study "Multimodal Retrieval-Augmented Generation: A Comparative Study of Cross-Modal Retrieval, Fusion and Grounded Generation".**

It retrieves evidence across **text, images, tables and audio transcripts**, fuses the ranked lists with different strategies, generates an answer with citations, and scores how well that answer is grounded. It also benchmarks 8 pipeline configurations side by side.

## Features (done)
| Tab | What it does |
|---|---|
| **Playground** | Ask by text, **image** (query-by-image) or **voice** (Web Speech). Configurable representation (text-only / caption / joint), retriever (BM25 / dense / hybrid α), fusion (early / late-score / RRF / intent-routed), top-k, modality-aware MMR, and modality filters. Shows a live 6-step pipeline trace, an intent-router prior, evidence cards with provenance (BM25/Dense/Visual rank, cosine), clickable citations, highlighted weakly-supported claims, and grounding metrics. |
| **Compare** | Runs up to 4 configurations on the same query and shows nDCG/Recall/MRR plus per-item relevance labels. |
| **Benchmark** | 18 graded queries (stratified by intent: text/image/table/audio) × 8 configurations (C1–C8). Measures nDCG@k, Recall@k, MRR, Hit@k, Modal Coverage, Faithfulness, Citation coverage and latency. Includes a sortable heat-map table, a per-intent bar chart, a radar chart, automatically written findings, and CSV export. |
| **Embedding Space** | PCA projection of every document vector and image visual vector. Shows modality-gap statistics, lets you project a query, and lists its nearest neighbours. |
| **Knowledge Base** | 33 built-in docs (14 text, 10 NASA/ESA public-domain images, 4 tables, 5 audio transcripts with TTS playback). You can **add your own** text/image/CSV-table/transcript; they are re-indexed immediately and saved in localStorage. |
| **Methodology** | Research questions, conditions, fusion formulas, metrics, dataset, threats to validity. |

## API
- `GET /api/health` – whether the embedding and LLM backends are available
- `POST /api/embed` `{texts[], dimensions}` – `text-embedding-3-small` vectors
- `POST /api/generate` `{query, contexts[], images[], model}` – grounded LLM answer with citations; can include the pixels of the top images
- `POST /api/caption` `{image: dataURL}` – vision-LLM caption plus concept tags for uploaded images

**Graceful degradation:** if the embedding API is down, the app uses a local hashed semantic embedder. If the LLM is down, it uses a deterministic extractive grounded generator, which handles table QA (superlatives, "active" filters) and quotes audio segments. Uploaded images then get colour-histogram concepts instead of LLM captions.

## Architecture
Hono on Cloudflare Pages. The backend only proxies the API calls, so the key stays server-side. All retrieval, fusion, MMR, metrics and PCA run in the browser (`public/static/engine.js`). The corpus and benchmark are in `public/static/corpus.js`, and the UI is in `public/static/app.js`. Embeddings are cached in localStorage.

## Run locally
```
npm run build && pm2 start ecosystem.config.cjs   # http://localhost:3000
```
`.dev.vars` needs `OPENAI_API_KEY` and `OPENAI_BASE_URL`. For production, set them with `wrangler secret put`.

## Status / next steps
- ⚠️ LLM generation currently returns `free_plan_block` on this account, so the app runs on the extractive generator. Embeddings work.
- Ideas: a real CLIP image encoder (e.g. Workers AI), real audio ASR (Whisper), an LLM-judge/NLI faithfulness metric, D1 persistence for user documents, statistical significance tests (bootstrap) for the benchmark.
