export const PAGE = /* html */ `<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MM-RAG Lab — Cross-Modal Retrieval, Fusion & Grounded Generation</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
<script src="https://cdn.tailwindcss.com"></script>
<script>tailwind.config={theme:{extend:{fontFamily:{sans:['Inter','sans-serif'],mono:['JetBrains Mono','monospace']}}}}</script>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet" />
<link href="/static/style.css" rel="stylesheet" />
</head>
<body class="font-sans text-slate-200 antialiased">
<div class="bg-aurora"></div>

<header id="app-header" class="sticky top-0 z-40 border-b border-white/5 backdrop-blur-xl bg-[#070912]/70">
  <div class="max-w-[1500px] mx-auto px-5 h-16 flex items-center gap-6">
    <a href="#" class="flex items-center gap-3 shrink-0" data-tab="playground">
      <div class="logo-mark"><i class="fa-solid fa-layer-group"></i></div>
      <div class="leading-tight">
        <div class="font-bold tracking-tight text-white">MM-RAG <span class="text-gradient">Lab</span></div>
        <div class="text-[10px] uppercase tracking-[.2em] text-slate-500">Comparative Study Prototype</div>
      </div>
    </a>
    <nav id="main-nav" class="hidden lg:flex items-center gap-1 bg-white/[.03] border border-white/5 rounded-xl p-1">
      <button class="nav-tab active" data-tab="playground"><i class="fa-solid fa-flask"></i>Playground</button>
      <button class="nav-tab" data-tab="compare"><i class="fa-solid fa-table-columns"></i>Compare</button>
      <button class="nav-tab" data-tab="benchmark"><i class="fa-solid fa-chart-simple"></i>Benchmark</button>
      <button class="nav-tab" data-tab="space"><i class="fa-solid fa-circle-nodes"></i>Embedding Space</button>
      <button class="nav-tab" data-tab="corpus"><i class="fa-solid fa-database"></i>Knowledge Base</button>
      <button class="nav-tab" data-tab="method"><i class="fa-solid fa-book-open"></i>Methodology</button>
    </nav>
    <div class="ml-auto flex items-center gap-3">
      <div id="backend-status" class="status-pill"><span class="dot"></span><span class="label">Connecting…</span></div>
      <select id="embed-backend" class="select-sm hidden sm:block" title="Embedding backend">
        <option value="api">OpenAI 3-small</option>
        <option value="local">Local hashed</option>
      </select>
    </div>
  </div>
  <nav id="mobile-nav" class="lg:hidden flex overflow-x-auto gap-1 px-3 pb-2">
    <button class="nav-tab active" data-tab="playground">Playground</button>
    <button class="nav-tab" data-tab="compare">Compare</button>
    <button class="nav-tab" data-tab="benchmark">Benchmark</button>
    <button class="nav-tab" data-tab="space">Space</button>
    <button class="nav-tab" data-tab="corpus">KB</button>
    <button class="nav-tab" data-tab="method">Method</button>
  </nav>
</header>

<main class="max-w-[1500px] mx-auto px-5 py-8">

<!-- ═══════════════════════ PLAYGROUND ═══════════════════════ -->
<section id="tab-playground" class="tab-panel">
  <div id="hero-section" class="mb-7">
    <div class="eyebrow"><i class="fa-solid fa-sparkles"></i> Multimodal Retrieval-Augmented Generation</div>
    <h1 class="text-3xl md:text-[2.6rem] font-extrabold tracking-tight text-white leading-tight mt-3">
      Cross-Modal Retrieval, <span class="text-gradient">Fusion</span> &amp; Grounded Generation
    </h1>
    <p class="text-slate-400 mt-3 max-w-3xl">Ask a question in text (and optionally an image). The pipeline retrieves evidence across <b class="text-slate-200">text, images, tables and audio</b>, fuses the ranked lists, and generates an answer where every claim is cited and scored for faithfulness.</p>
  </div>

  <div class="grid grid-cols-12 gap-6">
    <!-- Config -->
    <aside id="config-panel" class="col-span-12 lg:col-span-3 space-y-4">
      <div class="card p-5">
        <div class="card-title"><i class="fa-solid fa-sliders"></i>Pipeline Configuration</div>
        <label class="field-label">Preset</label>
        <select id="cfg-preset" class="select mb-4"></select>

        <label class="field-label">Representation</label>
        <div class="seg mb-4" data-key="representation">
          <button data-v="textonly">Text-only</button><button data-v="caption">Caption</button><button data-v="joint">Joint</button>
        </div>
        <label class="field-label">Retriever</label>
        <div class="seg mb-4" data-key="retriever">
          <button data-v="bm25">BM25</button><button data-v="dense">Dense</button><button data-v="hybrid">Hybrid</button>
        </div>
        <label class="field-label">Fusion strategy</label>
        <div class="seg seg-2 mb-4" data-key="fusion">
          <button data-v="early">Early</button><button data-v="late">Late (score)</button><button data-v="rrf">RRF</button><button data-v="routed">Intent-routed</button>
        </div>

        <div class="flex items-center justify-between mb-1"><label class="field-label !mb-0">Top-k</label><span id="v-k" class="mono-val">5</span></div>
        <input id="cfg-k" type="range" min="1" max="10" value="5" class="range mb-4" />
        <div id="alpha-row">
          <div class="flex items-center justify-between mb-1"><label class="field-label !mb-0">Hybrid α (sparse weight)</label><span id="v-alpha" class="mono-val">0.35</span></div>
          <input id="cfg-alpha" type="range" min="0" max="1" step="0.05" value="0.35" class="range mb-4" />
        </div>
        <label class="toggle-row"><span><i class="fa-solid fa-shuffle mr-2 text-violet-300"></i>MMR diversity rerank</span><input id="cfg-mmr" type="checkbox" class="toggle" /></label>
        <div id="lambda-row" class="mt-3 hidden">
          <div class="flex items-center justify-between mb-1"><label class="field-label !mb-0">MMR λ (relevance)</label><span id="v-lambda" class="mono-val">0.70</span></div>
          <input id="cfg-lambda" type="range" min="0.3" max="1" step="0.05" value="0.7" class="range" />
        </div>
      </div>

      <div class="card p-5">
        <div class="card-title"><i class="fa-solid fa-shapes"></i>Searchable Modalities</div>
        <div id="modality-toggles" class="grid grid-cols-2 gap-2"></div>
      </div>

      <div class="card p-5">
        <div class="card-title"><i class="fa-solid fa-wand-magic-sparkles"></i>Generator</div>
        <div class="seg mb-3" data-key="generator">
          <button data-v="llm" id="btn-gen-llm">LLM (Gemini)</button><button data-v="extractive">Extractive</button>
        </div>
        <select id="cfg-model" class="select mb-2">
          <option value="gemini-3.8-flash">gemini-3.8-flash (Gemini balanced)</option>
          <option value="gemini-2.5-flash">gemini-2.5-flash (Gemini fast)</option>
          <option value="gemini-2.5-pro">gemini-2.5-pro (Gemini pro)</option>
          <option value="gpt-4o-mini">gpt-4o-mini (OpenAI)</option>
          <option value="gpt-5-mini">gpt-5-mini (Genspark)</option>
        </select>
        <p id="gen-note" class="text-[11px] text-slate-500 leading-relaxed">The LLM receives numbered evidence (+ top image pixels) and must cite. The extractive generator is a deterministic, citation-preserving baseline that never hallucinates.</p>
      </div>
    </aside>

    <!-- Query + results -->
    <div class="col-span-12 lg:col-span-9 space-y-6">
      <div id="query-card" class="card p-2 glow-border">
        <form id="query-form" class="flex flex-col md:flex-row gap-2">
          <div class="flex-1 flex items-center gap-3 px-4">
            <i class="fa-solid fa-magnifying-glass text-slate-500"></i>
            <input id="query-input" autocomplete="off" class="w-full bg-transparent py-3.5 outline-none text-[15px] placeholder:text-slate-500" placeholder="e.g. What did Buzz Aldrin look like standing on the lunar surface?" />
            <div id="query-image-chip" class="hidden items-center gap-2 bg-white/5 rounded-lg pl-1 pr-2 py-1 shrink-0">
              <img id="query-image-thumb" class="w-8 h-8 rounded object-cover" alt="query image" /><span class="text-xs text-slate-400">image query</span>
              <button type="button" id="query-image-clear" class="text-slate-500 hover:text-white"><i class="fa-solid fa-xmark"></i></button>
            </div>
          </div>
          <div class="flex gap-2 p-1">
            <label class="btn-ghost cursor-pointer" title="Add an image to the query (query-by-image)"><i class="fa-regular fa-image"></i><input id="query-image" type="file" accept="image/*" class="hidden" /></label>
            <button type="button" id="mic-btn" class="btn-ghost" title="Voice query"><i class="fa-solid fa-microphone"></i></button>
            <button id="run-btn" class="btn-primary"><i class="fa-solid fa-bolt"></i><span>Retrieve &amp; Generate</span></button>
          </div>
        </form>
        <div id="example-queries" class="flex flex-wrap gap-2 px-4 pb-3 pt-1"></div>
      </div>

      <!-- pipeline -->
      <div id="pipeline" class="card p-5">
        <div class="flex items-center justify-between mb-4">
          <div class="card-title !mb-0"><i class="fa-solid fa-diagram-project"></i>Pipeline Trace</div>
          <div id="intent-badge" class="text-xs text-slate-400"></div>
        </div>
        <div id="pipeline-steps" class="grid grid-cols-2 md:grid-cols-6 gap-2"></div>
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-5 gap-6">
        <section id="answer-section" class="xl:col-span-3 card p-6 min-h-[260px]">
          <div class="flex items-center justify-between mb-4">
            <div class="card-title !mb-0"><i class="fa-solid fa-message"></i>Grounded Answer</div>
            <div id="answer-meta" class="text-[11px] text-slate-500 font-mono"></div>
          </div>
          <div id="answer-body" class="answer-body text-[15px] leading-7 text-slate-200">
            <div class="empty-state"><i class="fa-solid fa-satellite"></i><p>Run a query to see a cited, multimodal answer.</p></div>
          </div>
          <div id="grounding-metrics" class="grid grid-cols-2 md:grid-cols-4 gap-3 mt-6"></div>
        </section>
        <section id="evidence-section" class="xl:col-span-2 card p-5">
          <div class="flex items-center justify-between mb-4">
            <div class="card-title !mb-0"><i class="fa-solid fa-layer-group"></i>Retrieved Evidence</div>
            <div id="modality-mix" class="flex gap-1"></div>
          </div>
          <div id="evidence-list" class="space-y-3 max-h-[720px] overflow-y-auto pr-1 thin-scroll">
            <div class="empty-state"><i class="fa-solid fa-inbox"></i><p>No evidence yet.</p></div>
          </div>
        </section>
      </div>
    </div>
  </div>
</section>

<!-- ═══════════════════════ COMPARE ═══════════════════════ -->
<section id="tab-compare" class="tab-panel hidden">
  <div class="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
    <div>
      <div class="eyebrow"><i class="fa-solid fa-table-columns"></i> Side-by-side</div>
      <h2 class="section-h">Compare pipeline variants on one query</h2>
      <p class="text-slate-400 mt-1">Same query, different representation / retrieval / fusion choices. Relevance labels are shown when the query belongs to the benchmark.</p>
    </div>
  </div>
  <div class="card p-2 glow-border mb-6">
    <form id="compare-form" class="flex flex-col md:flex-row gap-2">
      <div class="flex-1 flex items-center gap-3 px-4"><i class="fa-solid fa-magnifying-glass text-slate-500"></i>
        <input id="compare-input" list="bench-list" class="w-full bg-transparent py-3.5 outline-none placeholder:text-slate-500" placeholder="Pick a benchmark query or type your own…" />
        <datalist id="bench-list"></datalist>
      </div>
      <div class="flex gap-2 p-1"><button class="btn-primary"><i class="fa-solid fa-code-compare"></i>Compare</button></div>
    </form>
  </div>
  <div id="compare-presets" class="flex flex-wrap gap-2 mb-5"></div>
  <div id="compare-grid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4"></div>
</section>

<!-- ═══════════════════════ BENCHMARK ═══════════════════════ -->
<section id="tab-benchmark" class="tab-panel hidden">
  <div class="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
    <div>
      <div class="eyebrow"><i class="fa-solid fa-chart-simple"></i> Comparative evaluation</div>
      <h2 class="section-h">Benchmark: <span id="bench-count"></span> graded queries × <span id="bench-configs"></span> configurations</h2>
      <p class="text-slate-400 mt-1">Retrieval metrics (nDCG@k with standard error, Recall@k, MRR@k, Hit@k, Modal Coverage) and Grounded Generation metrics (Citation coverage, Citation validity, Faithfulness).</p>
    </div>
    <div class="flex items-center gap-3">
      <div class="flex items-center gap-2 text-sm text-slate-400">k = <select id="bench-k" class="select-sm"><option>3</option><option selected>5</option><option>10</option></select></div>
      <button id="bench-run" class="btn-primary"><i class="fa-solid fa-play"></i>Run benchmark</button>
      <button id="bench-export" class="btn-ghost" title="Export Comprehensive CSV (Summary &amp; Query-Level Runs)"><i class="fa-solid fa-file-csv"></i><span class="hidden sm:inline text-xs ml-1.5 font-medium">Export CSV</span></button>
    </div>
  </div>
  <div id="bench-progress" class="hidden mb-6"><div class="progress"><div id="bench-bar"></div></div><div id="bench-progress-label" class="text-xs text-slate-500 mt-2 font-mono"></div></div>
  <div id="bench-highlights" class="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6"></div>
  <div class="card p-0 overflow-hidden mb-6"><div class="overflow-x-auto"><table id="bench-table" class="data-table"></table></div></div>
  <div class="grid grid-cols-1 xl:grid-cols-2 gap-6">
    <div class="card p-5"><div class="card-title"><i class="fa-solid fa-chart-column"></i>nDCG@k by query intent</div><div class="h-[320px]"><canvas id="chart-intent"></canvas></div></div>
    <div class="card p-5"><div class="card-title"><i class="fa-solid fa-chart-pie"></i>Metric profile (top configurations)</div><div class="h-[320px]"><canvas id="chart-radar"></canvas></div></div>
  </div>
  <div class="card p-5 mt-6"><div class="card-title"><i class="fa-solid fa-lightbulb"></i>Automatic findings</div><ul id="bench-findings" class="space-y-2 text-sm text-slate-300"></ul></div>
</section>

<!-- ═══════════════════════ SPACE ═══════════════════════ -->
<section id="tab-space" class="tab-panel hidden">
  <div class="mb-6">
    <div class="eyebrow"><i class="fa-solid fa-circle-nodes"></i> Shared embedding space</div>
    <h2 class="section-h">Where do modalities live in vector space?</h2>
    <p class="text-slate-400 mt-1">2-D PCA projection of every document embedding (and image visual vectors). Type a query to project it and draw links to its nearest neighbours — the "modality gap" becomes visible.</p>
  </div>
  <div class="grid grid-cols-12 gap-6">
    <div class="col-span-12 lg:col-span-9 card p-3 relative">
      <canvas id="space-canvas" class="w-full h-[620px] rounded-xl"></canvas>
      <div id="space-tip" class="space-tip hidden"></div>
    </div>
    <div class="col-span-12 lg:col-span-3 space-y-4">
      <div class="card p-5">
        <label class="field-label">Project a query</label>
        <form id="space-form" class="flex gap-2"><input id="space-input" class="input" placeholder="giant storm on a planet" /><button class="btn-primary !px-3"><i class="fa-solid fa-location-crosshairs"></i></button></form>
        <label class="toggle-row mt-4"><span>Show visual vectors</span><input id="space-vis" type="checkbox" class="toggle" checked /></label>
        <label class="toggle-row mt-2"><span>Show labels</span><input id="space-labels" type="checkbox" class="toggle" checked /></label>
      </div>
      <div class="card p-5"><div class="card-title"><i class="fa-solid fa-ruler"></i>Modality gap</div><div id="gap-stats" class="space-y-2 text-sm"></div></div>
      <div class="card p-5"><div class="card-title"><i class="fa-solid fa-list-ol"></i>Nearest neighbours</div><ol id="space-nn" class="space-y-2 text-sm"></ol></div>
    </div>
  </div>
</section>

<!-- ═══════════════════════ CORPUS ═══════════════════════ -->
<section id="tab-corpus" class="tab-panel hidden">
  <div class="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
    <div>
      <div class="eyebrow"><i class="fa-solid fa-database"></i> Knowledge base</div>
      <h2 class="section-h">Multimodal corpus</h2>
      <p class="text-slate-400 mt-1" id="corpus-summary"></p>
    </div>
    <div class="flex gap-2">
      <div id="corpus-filter" class="seg !w-auto"><button data-v="all" class="on">All</button><button data-v="text">Text</button><button data-v="image">Images</button><button data-v="table">Tables</button><button data-v="audio">Audio</button></div>
      <button id="add-doc-btn" class="btn-primary"><i class="fa-solid fa-plus"></i>Add document</button>
    </div>
  </div>
  <div id="corpus-grid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4"></div>
</section>

<!-- ═══════════════════════ METHOD ═══════════════════════ -->
<section id="tab-method" class="tab-panel hidden">
  <div class="max-w-5xl">
    <div class="eyebrow"><i class="fa-solid fa-book-open"></i> Study design</div>
    <h2 class="section-h">Multimodal RAG: A Comparative Study of Cross-Modal Retrieval, Fusion and Grounded Generation</h2>
    <div id="method-body" class="prose-custom mt-6"></div>
  </div>
</section>
</main>

<!-- modal -->
<div id="modal" class="fixed inset-0 z-50 hidden items-center justify-center p-4 bg-black/70 backdrop-blur-sm">
  <div class="card w-full max-w-2xl max-h-[90vh] overflow-y-auto p-6 thin-scroll" id="modal-body"></div>
</div>
<div id="toast" class="toast hidden"></div>

<footer class="border-t border-white/5 mt-10 py-6 text-center text-xs text-slate-500">
  MM-RAG Lab · research prototype · images courtesy of NASA / JPL / ESA (public domain) · audio entries are transcribed excerpts
</footer>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<script src="/static/corpus.js"></script>
<script src="/static/engine.js"></script>
<script src="/static/app.js"></script>
</body>
</html>`
