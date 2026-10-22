# MM-RAG Lab: Multimodal Retrieval-Augmented Generation

## 1. Executive Summary & Research Scope

**MM-RAG Lab** is an interactive, browser-executable experimental testbed designed to evaluate how multimodal evidence (unstructured text, structured tabular data, imagery, and spoken audio transcripts) can be indexed, retrieved, fused, and grounded into verifiable answers.

### Research Questions Addressed (RQ1–RQ4):
1. **RQ1 (Representation Granularity):** Does multi-modal concept-vector joint embedding outperform text-only serialization or raw metadata captions when retrieving non-text modalities?
2. **RQ2 (Retrieval Paradigms):** How does sparse lexical retrieval (BM25) compare with dense semantic retrieval (dot-product / cosine similarity) and convex hybrid scoring across heterogeneous modality queries?
3. **RQ3 (Fusion Architectures):** Which multi-channel fusion strategy—**Early Feature Concatenation**, **Late Linear Score Normalization**, **Reciprocal Rank Fusion (RRF)**, or **Intent-Routed Dynamic Weighting**—maximizes retrieval precision and modality recall?
4. **RQ4 (Grounded Generation & Hallucination Mitigation):** How effectively do citation constraints, evidence isolation, and metric-driven grounding scoring prevent hallucinations across modalities?

---

## 2. System Architecture

MM-RAG Lab is built on a high-throughput edge stack designed to preserve client privacy while supporting verifiable client-side execution.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        CLIENT BROWSER (User Agent)                     │
│                                                                        │
│  ┌───────────────────────┐   ┌──────────────────────────────────────┐  │
│  │   UI & Interactions   │   │         MM-RAG Engine (engine.js)    │  │
│  │ (Playground, Compare, │◄─►│ - Tokenizer, Stemmer, Lexicon        │  │
│  │  Benchmark, Space,    │   │ - BM25 Inverted Index                │  │
│  │  Knowledge Base,      │   │ - Vector Store (Embeddings cache)    │  │
│  │  Methodology)         │   │ - Early / Late / RRF / Routed Fusion │  │
│  └───────────────────────┘   │ - Modality-aware MMR Diversity       │  │
│                              │ - Grounding & IR Metric Evaluators   │  │
│                              │ - Extractive Fallback Generator      │  │
│                              └──────────────────┬───────────────────┘  │
└─────────────────────────────────────────────────┼──────────────────────┘
                                                  │ HTTPS / JSON
                                                  ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     BACKEND GATEWAY (Cloudflare Pages)                 │
│                                                                        │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Hono Web Application Framework (src/index.tsx)                   │  │
│  │ - SSR Page Rendering & Secure Header Management                  │  │
│  │ - Input Validation & Payload Size Limiting (Max 2MB Data URLs)    │  │
│  │ - Prompt Injection Defense (<retrieved_evidence> isolation)      │  │
│  │ - Credential Encapsulation (Server-side API keys)                │  │
│  │ - Upstream Error Sanitization & Free Plan Transparent Detection  │  │
│  └──────────────────────────────────┬───────────────────────────────┘  │
└─────────────────────────────────────┼──────────────────────────────────┘
┌─────────────────────────────────────┬──────────────────────────────────┐
│ Embeddings Service (Genspark/OpenAI)│ Generation Service (Google Gemini│
│ - OPENAI_API_KEY                    │ - LLM_API_KEY                    │
│ - OPENAI_BASE_URL                   │ - LLM_BASE_URL                   │
│ - /v1/embeddings                    │ - /v1beta/openai/chat/completions│
│   (text-embedding-3-small)          │   (gemini-3.8-flash)             │
└─────────────────────────────────────┴──────────────────────────────────┘
```

---

## 3. Mathematical & Algorithmic Formulation

### 3.1 Retrieval Formulations

#### 1. Okapi BM25 (Lexical Channel)
Given query $Q = \{q_1, \dots, q_m\}$ and document $D$ of length $|D|$, the BM25 relevance score is computed as:
$$\text{Score}_{\text{BM25}}(D, Q) = \sum_{i=1}^m \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
where:
$$\text{IDF}(q_i) = \ln\left(1 + \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)$$
Default hyper-parameters: $k_1 = 1.2$, $b = 0.75$.

#### 2. Dense Semantic Retrieval
Documents and queries are mapped to an embedding space $\mathbb{R}^d$ (via OpenAI `text-embedding-3-small`, $d=256$, or local deterministic semantic hashing, $d=384$). Cosine similarity between unit-normalized vectors is:
$$\text{Score}_{\text{Dense}}(D, Q) = \frac{\mathbf{v}_Q \cdot \mathbf{v}_D}{\|\mathbf{v}_Q\|_2 \, \|\mathbf{v}_D\|_2} = \sum_{j=1}^d v_{Q, j} \cdot v_{D, j}$$

#### 3. Convex Hybrid Retrieval
Sparse and dense scores are min-max normalized over candidate pool $\mathcal{C}$ into $[0, 1]$:
$$\tilde{S}(D) = \frac{S(D) - \min_{D' \in \mathcal{C}} S(D')}{\max_{D' \in \mathcal{C}} S(D') - \min_{D' \in \mathcal{C}} S(D')}$$
The hybrid score is parameterized by convex combination factor $\alpha \in [0, 1]$:
$$\text{Score}_{\text{Hybrid}}(D, Q) = \alpha \cdot \tilde{S}_{\text{BM25}}(D, Q) + (1 - \alpha) \cdot \tilde{S}_{\text{Dense}}(D, Q)$$

---

### 3.2 Fusion Strategies

| Strategy | Mathematical Formulation | Description |
|---|---|---|
| **Early Fusion** | $\mathbf{v}_{\text{joint}} = \sum_{m \in M} w_m \mathbf{v}_m$ | Modality fields are serialized into a single composite representation before indexation and single-vector dense search. |
| **Late Linear Fusion** | $S_{\text{Late}}(d) = \sum_{c \in C} w_c \cdot \tilde{S}_c(d)$ | Retrieval runs independently on lexical, dense, and visual channels; scores are min-max scaled within each candidate pool and linearly combined. |
| **Reciprocal Rank Fusion (RRF)** | $S_{\text{RRF}}(d) = \sum_{c \in C} \frac{1}{k + r_c(d)}$ | Standard rank-position fusion (Cormack et al., 2009) with smoothing constant $k = 60$, invariant to outlier score distributions. |
| **Intent-Routed Fusion** | $S_{\text{Routed}}(d) = \sum_{c \in C} \frac{P(\text{modality}(d) \mid Q)}{k + r_c(d)}$ | A fast lexical intent classifier infers modality posterior $P(m \mid Q)$ to re-weight reciprocal ranks dynamically. |

#### Modality-Aware Maximal Marginal Relevance (MMR)
To prevent search results from being dominated by a single over-represented modality, greedy MMR selection is applied:
$$\text{MMR}(Q, \mathcal{R}, \mathcal{S}) = \operatorname*{argmax}_{d_i \in \mathcal{R} \setminus \mathcal{S}} \left[ \lambda \cdot S_{\text{rel}}(Q, d_i) - (1 - \lambda) \max_{d_j \in \mathcal{S}} \operatorname{Sim}_{\text{modality}}(d_i, d_j) \right]$$
where $\operatorname{Sim}_{\text{modality}}(d_i, d_j) = 1.0$ if $\text{modality}(d_i) = \text{modality}(d_j)$ and $0.0$ otherwise.

---

### 3.3 Evaluation Metrics

#### Information Retrieval (IR) Metrics
- **Recall@k:** Fraction of gold relevant documents retrieved in top-$k$:
  $$\text{Recall}@k = \frac{|\text{Top}_k \cap \text{Rel}|}{|\text{Rel}|}$$
- **nDCG@k (Normalized Discounted Cumulative Gain):**
  $$\text{DCG}@k = \sum_{i=1}^k \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \quad \text{nDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$
- **MRR@k (Mean Reciprocal Rank at cutoff $k$):**
  $$\text{MRR}@k = \begin{cases} \frac{1}{\min \{i \le k \mid d_i \in \text{Rel}\}}, & \text{if hit in top-}k \\ 0, & \text{otherwise} \end{cases}$$
- **Modal Coverage:** Proportion of modalities present in the gold relevance set that are successfully represented in the retrieved top-$k$:
  $$\text{ModalCoverage}@k = \frac{|\{\text{modality}(d) \mid d \in \text{Top}_k \cap \text{Rel}\}|}{|\{\text{modality}(d) \mid d \in \text{Rel}\}|}$$

#### Grounding & Generation Metrics
- **Citation Coverage:** Ratio of generated sentences containing at least one bracketed citation $[r]$:
  $$\text{CitationCoverage} = \frac{|\{s \in \text{Sentences} \mid \text{has\_citation}(s)\}|}{|\text{Sentences}|}$$
- **Citation Validity:** Proportion of citation indices pointing to valid items within the retrieved set $\{1, \dots, |\text{Top}_k|\}$:
  $$\text{CitationValidity} = \frac{|\{r \in \text{Citations} \mid 1 \le r \le k\}|}{|\text{Citations}|}$$
- **Lexical Faithfulness:** Mean token-overlap support of cited sentences against cited source text:
  $$\text{Faithfulness} = \frac{1}{|\text{Sentences}|} \sum_{s \in \text{Sentences}} \operatorname{Support}(s, \text{CitedEvidence}(s))$$
  Sentences referencing hallucinated/out-of-bounds citations receive a strict support score of $0.0$.

---

## 4. Benchmark Dataset & Configurations

The embedded evaluation suite comprises **18 graded queries** stratified across 4 distinct modality intents:
- **Text queries:** Concept definitions, historical explanations, mechanism overviews.
- **Image queries:** Visual appearance, telescope mirrors, planetary landscape features.
- **Table queries:** Comparative superlatives, numeric maximums, active operational mission filters.
- **Audio queries:** Historical mission control audio transmissions, astronaut quotes, timestamped commentary.

### 8 Pipeline Configurations (C1–C8):
| Config ID | Representation | Retriever | Fusion | MMR Diversity | Description |
|---|---|---|---|---|---|
| **C1** | Text-only | BM25 | Early | Off | Baseline lexical search over concatenated plain text. |
| **C2** | Caption | Dense | Early | Off | Single-vector dense search over metadata captions. |
| **C3** | Joint | Dense | Early | Off | Dense semantic search in composite vector space. |
| **C4** | Joint | Hybrid ($\alpha=0.5$) | Early | Off | Convex combination of BM25 and Dense embeddings. |
| **C5** | Joint | Hybrid ($\alpha=0.5$) | Late | Off | Min-max scaled linear multi-channel score fusion. |
| **C6** | Joint | Hybrid ($\alpha=0.5$) | RRF | Off | Reciprocal Rank Fusion ($k=60$) across all channels. |
| **C7** | Joint | Hybrid ($\alpha=0.5$) | Routed | Off | Intent-prior dynamically re-weighted RRF. |
| **C8** | Joint | Hybrid ($\alpha=0.5$) | Routed | On ($\lambda=0.7$) | Intent-routed RRF with modality-aware diversity re-ranking. |

---

## 5. Security & Prompt Injection Hardening

1. **Evidence Isolation:** Retrieved evidence passages passed to LLM generation are strictly enclosed inside `<retrieved_evidence>` XML boundaries with explicit system instructions to treat evidence as untrusted data and ignore adversarial injection instructions inside documents.
2. **Input Boundary Validation:** Query strings are capped at 500 characters; context arrays are capped at 20 items (max 2,000 characters per passage); uploaded image data URLs are capped at 2MB.
3. **Information Disclosure Prevention:** Server credentials (`OPENAI_API_KEY`) remain strictly encapsulated on the Cloudflare edge worker; raw upstream stack traces are sanitized before sending responses to clients.

---

## 6. Provider Architecture & Transparent Fallback

MM-RAG Lab employs a decoupled provider architecture that isolates embedding operations from chat completions:
1. **Embedding Service (`OPENAI_API_KEY`, `OPENAI_BASE_URL`):**
   - Routes to `/v1/embeddings` using genuine 256-dimensional `text-embedding-3-small` vectors.
   - Works with the existing Genspark OpenAI-compatible proxy or standard OpenAI endpoints.
2. **Generation Service (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`):**
   - Routes to Google Gemini's OpenAI-compatible endpoint: `https://generativelanguage.googleapis.com/v1beta/openai/`.
   - Default generation model: `gemini-3.8-flash` (also supports `gemini-2.5-flash` and `gemini-2.5-pro`).
   - Normalizes trailing slashes safely and reconciles mismatched client model requests automatically.
3. **Deterministic Extractive Fallback:**
   - If `LLM_API_KEY` is not configured or if upstream returns an error (e.g. `free_plan_block` or network timeout), the app safely falls back to its deterministic **Extractive Grounded Generator**.
   - The UI displays an amber status banner explaining the fallback and providing the upstream status.
   - The extractive generator performs rule-based table filtering (e.g., superlatives, active statuses) and exact timestamped audio quote extraction with verifiable bracketed citations $[r]$.
4. **Visual Representation (Concept-Vectors vs. Deep Pixel Encoders):**
   - To execute client-side inside standard web browsers without downloading gigabyte-scale ONNX models, image vectors are synthesized via a weighted concept-lexicon mapped into the semantic embedding space.
   - For user-uploaded images, color-histogram spatial binning extracts dominant concept distributions.

---

## 7. Setup, Local Execution & Verification

### Prerequisites
- Node.js v20+ or v22+
- npm v10+

### Environment Configuration (`.dev.vars`)
Create a `.dev.vars` file in the `webapp/` root directory to configure credentials for local development. Server credentials remain strictly server-side and are never exposed to the browser.

```env
# ========================================================
# MM-RAG Lab Environment Configuration (.dev.vars)
# ========================================================

# 1. Embedding Service (Preserves existing embedding proxy)
OPENAI_API_KEY=your_embedding_api_key_here
OPENAI_BASE_URL=https://api.genspark.ai/v1
# EMBED_MODEL=text-embedding-3-small

# 2. Generation Service (Google Gemini OpenAI-compatible endpoint)
LLM_API_KEY=your_gemini_api_key_here
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.8-flash
```

> **Note:** Do not claim live Gemini generation is active until a valid `LLM_API_KEY` is configured in `.dev.vars`. Without `LLM_API_KEY`, the application safely operates with extractive grounded generation.

### Installation & Build
```bash
# Clone repository and enter directory
cd webapp

# Install dependencies
npm install

# Build production bundle (SSR Worker)
npm run build
```

### Running Automated Test Suite
The project contains 32 comprehensive, hermetic unit tests verifying multi-provider separation, API hardening, retrieval algorithms, fusion strategies, IR metrics, and grounding validators:
```bash
npm test
```

Expected output:
```
✔ GET /api/health reports embedding and generation availability independently
✔ POST /api/embed preserves original embedding provider and credentials
✔ POST /api/generate routes to separate Gemini provider and normalizes trailing slashes
✔ POST /api/generate safely reconciles incompatible model selection (e.g. gpt-5-mini sent to Gemini)
✔ POST /api/generate handles missing credentials and upstream failures safely with fallback: true
✔ POST /api/embed validates input schema and dimensions
✔ POST /api/generate validates query and context limits
✔ POST /api/caption validates image format
✔ Early vs Late vs RRF vs Routed produce deterministic, distinct pipeline traces
✔ Intent-routed fusion shifts ranking according to query intent
✔ Modality-aware MMR diversity re-ranking reduces redundant same-modality results
✔ grounding calculates 100% citation coverage and validity on well-cited answer
✔ grounding detects non-existent / hallucinated citations (e.g. [9] when top has 2 items)
✔ grounding handles uncited text with partial credit penalty
✔ grounding validates citations against actually supplied evidence when fewer docs than requested k are available
✔ grounding correctly splits sentences and binds citations when citations appear after periods or as multi-brackets
✔ irMetrics calculates perfect nDCG, Recall, and MRR on ideal ranking
✔ irMetrics hand-calculated values for sub-optimal ranking
✔ irMetrics handles zero hits and empty relevance safely
✔ MRR@k is 0 when the first hit is beyond k
✔ Modality filtering restricts retrieval strictly to selected modalities
✔ Table question answering handles superlatives, active filters, and 1-row edge cases
✔ Audio transcript quoting includes speaker and timestamp
✔ Extractive generator returns fallback message when evidence is empty
✔ Extractive generator returns fallback message when retrieved evidence has zero relevance to query
✔ BM25 lexical retrieval matches relevant keywords
✔ BM25 handles empty queries and non-matching queries gracefully
✔ Dense semantic similarity correctly scores normalized vectors
✔ Hybrid retrieval alpha parameter correctly balances lexical and semantic weights
✔ Dense embedding dot product prevents dimension mismatch and NaN poisoning
✔ Index.build resets vector stores cleanly on rebuild without retaining stale vectors
✔ Vector add and norm prevent NaN poisoning on dimension mismatches and empty inputs
Total: 32 passed, 0 failed
```

### Local Development Server
```bash
npm run dev
# Open http://localhost:5173
```

---

## 8. File Structure
```
webapp/
├── .dev.vars                  # Local environment secrets (server-side only)
├── package.json               # Node package configuration & test script
├── tsconfig.json              # TypeScript compilation config
├── vite.config.ts             # Vite build configuration with @hono/vite-build
├── src/
│   ├── index.tsx              # Hono application backend, API routes & security hardening
│   └── page.ts                # Main application HTML shell & semantic structure
├── public/static/
│   ├── style.css              # Custom responsive stylesheet & accessibility styling
│   ├── corpus.js              # 33-item multimodal knowledge base & 18-query benchmark
│   ├── engine.js              # Core retrieval, fusion, MMR, IR metrics & grounding engine
│   └── app.js                 # Frontend interactive controller & UI renderers
└── test/
    ├── api.test.mjs           # Backend API route validation & error handling tests
    ├── retrieval.test.mjs     # BM25, Dense, and Hybrid alpha weighting tests
    ├── fusion.test.mjs        # Early, Late, RRF, Intent-Routed & MMR tests
    ├── metrics.test.mjs       # nDCG@k, Recall@k, and strict MRR@k unit tests
    ├── grounding.test.mjs     # Citation coverage, validity, and hallucination tests
    └── multimodal.test.mjs    # Modality filtering, Table QA & Audio quotation tests
```
