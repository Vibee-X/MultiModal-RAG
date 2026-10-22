/* MM-RAG Lab — UI controller */
(() => {
  const MRAG = window.MRAG
  const { Emb, Index, retrieve, extractiveAnswer, grounding, irMetrics, pca2, evidenceText, tokens, fmtT, categorizeEvidence } = MRAG
  const $ = (s, r = document) => r.querySelector(s)
  const $$ = (s, r = document) => [...r.querySelectorAll(s)]
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
  const pct = (x) => (x * 100).toFixed(1)
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
  const MOD = { text: { icon: 'fa-file-lines', label: 'Text', color: '#60a5fa' }, image: { icon: 'fa-image', label: 'Image', color: '#f472b6' }, table: { icon: 'fa-table', label: 'Table', color: '#34d399' }, audio: { icon: 'fa-wave-square', label: 'Audio', color: '#fbbf24' } }
  const badge = (m) => `<span class="badge m-${m}"><i class="fa-solid ${MOD[m].icon}"></i>${MOD[m].label}</span>`
  const toast = (msg, ms = 2600) => { const t = $('#toast'); t.innerHTML = msg; t.classList.remove('hidden'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add('hidden'), ms) }

  // ───────────── configurations (study conditions) ─────────────
  const PRESETS = [
    { id: 'C1', name: 'Text-only · BM25', representation: 'textonly', retriever: 'bm25', fusion: 'rrf', mmr: false },
    { id: 'C2', name: 'Text-only · Dense', representation: 'textonly', retriever: 'dense', fusion: 'rrf', mmr: false },
    { id: 'C3', name: 'Caption · Dense · Early', representation: 'caption', retriever: 'dense', fusion: 'early', mmr: false },
    { id: 'C4', name: 'Caption · Hybrid · Late', representation: 'caption', retriever: 'hybrid', fusion: 'late', mmr: false },
    { id: 'C5', name: 'Caption · Hybrid · RRF', representation: 'caption', retriever: 'hybrid', fusion: 'rrf', mmr: false },
    { id: 'C6', name: 'Joint · Hybrid · RRF', representation: 'joint', retriever: 'hybrid', fusion: 'rrf', mmr: false },
    { id: 'C7', name: 'Joint · Hybrid · Routed', representation: 'joint', retriever: 'hybrid', fusion: 'routed', mmr: false },
    { id: 'C8', name: 'Joint · Hybrid · Routed + MMR', representation: 'joint', retriever: 'hybrid', fusion: 'routed', mmr: true }
  ]
  const cfg = { ...PRESETS[7], k: 5, alpha: 0.35, lambda: 0.7, generator: 'llm', model: 'gemini-3.8-flash', modalities: ['text', 'image', 'table', 'audio'] }
  let health = { embeddings: false, llm: false }
  let queryImage = null // {dataURL, caption, concepts, vec}

  // ───────────── tabs ─────────────
  let spaceDrawn = false
  function showTab(t) {
    $$('.nav-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === t))
    $$('.tab-panel').forEach((p) => p.classList.toggle('hidden', p.id !== 'tab-' + t))
    if (t === 'space' && !spaceDrawn) { spaceDrawn = true; Space.init() } else if (t === 'space') Space.draw()
    if (t === 'corpus') renderCorpus()
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  $$('[data-tab]').forEach((b) => b.addEventListener('click', (e) => { e.preventDefault(); showTab(b.dataset.tab) }))

  // ───────────── config panel ─────────────
  function syncCfgUI() {
    $$('.seg[data-key]').forEach((seg) => $$('button', seg).forEach((b) => b.classList.toggle('on', String(cfg[seg.dataset.key]) === b.dataset.v)))
    $('#cfg-mmr').checked = cfg.mmr; $('#lambda-row').classList.toggle('hidden', !cfg.mmr)
    $('#alpha-row').classList.toggle('opacity-40', cfg.retriever !== 'hybrid')
    $('#cfg-k').value = cfg.k; $('#v-k').textContent = cfg.k
    $('#cfg-alpha').value = cfg.alpha; $('#v-alpha').textContent = (+cfg.alpha).toFixed(2)
    $('#cfg-lambda').value = cfg.lambda; $('#v-lambda').textContent = (+cfg.lambda).toFixed(2)
    $('#cfg-model').disabled = cfg.generator !== 'llm'; $('#cfg-model').classList.toggle('opacity-40', cfg.generator !== 'llm')
    const match = PRESETS.find((p) => p.representation === cfg.representation && p.retriever === cfg.retriever && p.fusion === cfg.fusion && p.mmr === cfg.mmr)
    $('#cfg-preset').value = match ? match.id : 'custom'
    $$('.mod-toggle').forEach((b) => { const on = cfg.modalities.includes(b.dataset.m); b.classList.toggle('on', on); b.disabled = cfg.representation === 'textonly' && b.dataset.m !== 'text'; b.classList.toggle('opacity-30', b.disabled) })
  }
  $('#cfg-preset').innerHTML = PRESETS.map((p) => `<option value="${p.id}">${p.id} — ${p.name}</option>`).join('') + '<option value="custom">Custom</option>'
  $('#cfg-preset').addEventListener('change', (e) => { const p = PRESETS.find((x) => x.id === e.target.value); if (p) Object.assign(cfg, { representation: p.representation, retriever: p.retriever, fusion: p.fusion, mmr: p.mmr }); syncCfgUI() })
  $$('.seg[data-key]').forEach((seg) => seg.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return
    const provName = (health.llmProvider || 'LLM').toUpperCase()
    if (seg.dataset.key === 'generator' && b.dataset.v === 'llm' && !health.llm) {
      toast(`<i class="fa-solid fa-triangle-exclamation text-amber-300 mr-2"></i>${provName} endpoint unavailable — answers will use the extractive grounded generator.`, 3800)
    }
    cfg[seg.dataset.key] = b.dataset.v; syncCfgUI()
  }))
  $('#cfg-k').addEventListener('input', (e) => { cfg.k = +e.target.value; syncCfgUI() })
  $('#cfg-alpha').addEventListener('input', (e) => { cfg.alpha = +e.target.value; syncCfgUI() })
  $('#cfg-lambda').addEventListener('input', (e) => { cfg.lambda = +e.target.value; syncCfgUI() })
  $('#cfg-mmr').addEventListener('change', (e) => { cfg.mmr = e.target.checked; syncCfgUI() })
  $('#cfg-model').addEventListener('change', (e) => (cfg.model = e.target.value))
  $('#modality-toggles').innerHTML = Object.entries(MOD).map(([m, v]) => `<button class="mod-toggle m-${m}" data-m="${m}" style="--c:${v.color}"><i class="fa-solid ${v.icon}"></i>${v.label}<span class="ml-auto text-[10px] text-slate-500" data-count="${m}"></span></button>`).join('')
  $('#modality-toggles').addEventListener('click', (e) => {
    const b = e.target.closest('.mod-toggle'); if (!b || b.disabled) return
    const m = b.dataset.m; cfg.modalities = cfg.modalities.includes(m) ? cfg.modalities.filter((x) => x !== m) : [...cfg.modalities, m]
    if (!cfg.modalities.length) cfg.modalities = ['text']; syncCfgUI()
  })

  // ───────────── example queries ─────────────
  const ICON_INTENT = { image: 'fa-image', text: 'fa-file-lines', table: 'fa-table', audio: 'fa-wave-square' }
  $('#example-queries').innerHTML = ['q1', 'q3', 'q5', 'q6', 'q4', 'q14', 'q9'].map((id) => { const b = BENCH.find((x) => x.id === id); return `<button class="chip" data-q="${esc(b.q)}"><i class="fa-solid ${ICON_INTENT[b.intent]}"></i>${esc(b.q)}</button>` }).join('')
  $('#example-queries').addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $('#query-input').value = b.dataset.q; runPlayground() })

  // ───────────── health / backend ─────────────
  async function checkHealth() {
    const pill = $('#backend-status')
    try { health = await (await fetch('/api/health')).json() } catch { health = { embeddings: false, llm: false } }
    Emb.apiOk = !!health.embeddings
    if (!health.embeddings) { $('#embed-backend').value = 'local'; Emb.backend = 'local' } else Emb.backend = $('#embed-backend').value

    if (health.model) {
      cfg.model = health.model
    }

    if (Array.isArray(health.availableModels) && health.availableModels.length) {
      $('#cfg-model').innerHTML = health.availableModels.map((m) => `<option value="${m.id}">${m.name}</option>`).join('')
      $('#cfg-model').value = cfg.model
    }

    const provName = (health.llmProvider || 'LLM').toUpperCase()
    const genBtn = $('#btn-gen-llm')
    if (genBtn) genBtn.textContent = `LLM (${provName})`

    if (!health.llm) {
      cfg.generator = 'extractive'
      const reasonStr = health.llmReason || health.reason
      $('#gen-note').innerHTML = `<i class="fa-solid fa-circle-info text-amber-300 mr-1"></i>${provName} generation endpoint is currently unavailable${reasonStr ? ` (<span class="font-mono">${esc(reasonStr.slice(0, 90))}</span>)` : ''}. Using the extractive grounded generator.`
    } else {
      $('#gen-note').innerHTML = `<i class="fa-solid fa-circle-check text-emerald-400 mr-1"></i>${provName} online (<span class="font-mono text-violet-300">${esc(cfg.model)}</span>). Answers are strictly grounded in verified evidence passages.`
    }

    const isOk = health.embeddings && health.llm
    pill.className = 'status-pill ' + (isOk ? 'ok' : health.embeddings || health.llm ? 'warn' : 'warn')
    pill.querySelector('.label').textContent = isOk ? `Embeddings + ${provName} online` : health.embeddings ? `Embeddings online · ${provName} off` : health.llm ? `Offline embeddings · ${provName} online` : 'Offline mode'
    pill.title = health.reason || ''
    syncCfgUI()
  }
  $('#embed-backend').addEventListener('change', async (e) => {
    if (e.target.value === 'api' && !health.embeddings) { toast('Embedding API unavailable — staying on local embeddings.'); e.target.value = 'local'; return }
    Emb.backend = e.target.value; await buildIndex(); Space.reset(); toast(`<i class="fa-solid fa-check text-emerald-300 mr-2"></i>Index rebuilt with <b>${Emb.name()}</b>`)
  })

  async function buildIndex() {
    const custom = loadCustom()
    await Index.build([...CORPUS, ...custom])
    const st = Index.stats()
    $$('[data-count]').forEach((s) => (s.textContent = st[s.dataset.count] || 0))
    $('#corpus-summary').innerHTML = `${Index.docs.length} documents · ${Object.entries(st).map(([m, n]) => `${n} ${m}`).join(' · ')} · embedded with <span class="font-mono text-violet-300">${Emb.name()}</span> in ${Index.buildMs.toFixed(0)} ms`
  }

  // ───────────── pipeline trace ─────────────
  const STEPS = [['Encode', 'query → vector'], ['Retrieve', 'sparse · dense · visual'], ['Fuse', 'cross-modal'], ['Rerank', 'MMR / none'], ['Generate', 'grounded'], ['Verify', 'attribution']]
  function renderSteps(state = {}) {
    $('#pipeline-steps').innerHTML = STEPS.map(([t, d], i) => `<div class="step ${state[i] || ''}"><div class="s-n">0${i + 1}</div><div class="s-t">${t}</div><div class="s-d" data-sd="${i}">${state['d' + i] || d}</div></div>`).join('')
  }
  renderSteps()

  // ───────────── query image / voice ─────────────
  $('#query-image').addEventListener('change', async (e) => {
    const f = e.target.files[0]; if (!f) return
    const dataURL = await new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(f) })
    const small = await MRAG.imageToDataURL(dataURL, 512)
    queryImage = { dataURL: small, name: f.name }
    $('#query-image-thumb').src = small; $('#query-image-chip').classList.remove('hidden'); $('#query-image-chip').classList.add('flex')
    toast('<i class="fa-solid fa-eye mr-2 text-violet-300"></i>Analysing image…')
    queryImage = { ...queryImage, ...(await analyzeImage(small, f.name)) }
    toast(`<i class="fa-solid fa-check mr-2 text-emerald-300"></i>Image encoded: <i>${esc(queryImage.caption.slice(0, 90))}</i>`, 3500)
  })
  $('#query-image-clear').addEventListener('click', () => { queryImage = null; $('#query-image').value = ''; $('#query-image-chip').classList.add('hidden'); $('#query-image-chip').classList.remove('flex') })
  async function analyzeImage(dataURL, name = '') {
    let caption = '', concepts = {}, via = 'color-histogram'
    if (health.llm) {
      try { const r = await fetch('/api/caption', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: dataURL }) }); if (r.ok) { const j = await r.json(); caption = j.caption; concepts = j.concepts || {}; via = 'vision-LLM' } } catch { }
    }
    if (!caption) {
      const img = await new Promise((r) => { const im = new Image(); im.onload = () => r(im); im.src = dataURL })
      concepts = MRAG.colorConcepts(img)
      tokens(name.replace(/\.[a-z]+$/i, '').replace(/[_-]/g, ' ')).forEach((t) => (concepts[t] = 1))
      caption = `Uploaded image with dominant ${Object.keys(concepts).join(', ')} features`
    }
    const vec = await MRAG.visualVecFromConcepts(concepts)
    return { caption, concepts, vec, via }
  }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition
  $('#mic-btn').addEventListener('click', () => {
    if (!SR) return toast('Speech recognition is not supported in this browser (try Chrome).')
    const rec = new SR(); rec.lang = 'en-US'; rec.interimResults = true; const btn = $('#mic-btn'); btn.classList.add('rec')
    rec.onresult = (e) => ($('#query-input').value = [...e.results].map((r) => r[0].transcript).join(''))
    rec.onend = () => { btn.classList.remove('rec'); if ($('#query-input').value.trim()) runPlayground() }
    rec.onerror = () => btn.classList.remove('rec'); rec.start()
  })

  // ───────────── PLAYGROUND RUN ─────────────
  $('#query-form').addEventListener('submit', (e) => { e.preventDefault(); runPlayground() })
  let lastResult = null
  async function runPlayground() {
    const text = $('#query-input').value.trim()
    if (!text && !queryImage) return toast('Type a question or attach an image.')
    const btn = $('#run-btn'); btn.disabled = true
    const st = {}; const mark = (i, cls, d) => { st[i] = cls; if (d) st['d' + i] = d; renderSteps(st) }
    $('#answer-body').innerHTML = '<div class="space-y-3"><div class="shimmer h-4 w-11/12"></div><div class="shimmer h-4 w-10/12"></div><div class="shimmer h-4 w-8/12"></div></div>'
    $('#grounding-metrics').innerHTML = ''; $('#answer-meta').textContent = ''
    $('#evidence-list').innerHTML = Array(3).fill('<div class="shimmer h-24"></div>').join('')
    try {
      mark(0, 'active'); await sleep(120)
      const hasImage = !!queryImage
      const isVisualQuery = MRAG.isVisualDescriptionQuery(text, hasImage)
      const query = { text, imageVec: queryImage?.vec, imageText: queryImage?.caption }
      const res = await retrieve(query, cfg)
      const T = res.timings
      mark(0, 'done', `${T.encode.toFixed(0)} ms · ${Emb.name().replace('text-embedding-', 'te-')}`); mark(1, 'active'); await sleep(160)
      const chans = [cfg.retriever !== 'dense' && 'bm25', cfg.retriever !== 'bm25' && 'dense', cfg.representation === 'joint' && 'visual'].filter(Boolean)
      mark(1, 'done', `${chans.join('+')} · ${T.retrieve.toFixed(1)} ms`); mark(2, 'active'); await sleep(160)
      mark(2, 'done', `${cfg.fusion}${cfg.fusion === 'routed' ? ' → ' + res.intent.top : ''} · ${T.fuse.toFixed(1)} ms`); mark(3, 'active'); await sleep(120)
      mark(3, 'done', cfg.mmr ? `MMR λ=${cfg.lambda} · ${T.rerank.toFixed(1)} ms` : 'skipped')
      renderIntent(res.intent)

      // Assess relevance of each retrieved item to avoid forcing unrelated documents
      res.top.forEach((h) => {
        h.isRelevant = MRAG.isEvidenceRelevant(h, query, isVisualQuery)
      })
      const relevantTop = res.top.filter((h) => h.isRelevant)

      renderEvidence(res.top, text, { queryImage, isVisualQuery, relevantTop })
      mark(4, 'active')
      const gen = await generate(text || queryImage.caption, res.top, queryImage, isVisualQuery, relevantTop)
      mark(4, 'done', `${gen.via} · ${gen.ms.toFixed(0)} ms`); mark(5, 'active')
      const g = grounding(gen.answer, res.top, { hasQueryImage: hasImage, isVisualQuery, relevantTop })
      await typeAnswer(gen.answer, g, res.top)
      const faithLabel = g.faithfulness != null ? `faithfulness ${pct(g.faithfulness)}%` : 'image-grounded'
      mark(5, 'done', faithLabel)
      renderGrounding(g, res.top)
      renderEvidence(res.top, text, { queryImage, isVisualQuery, relevantTop, grounding: g })

      // Provenance display in metadata
      let metaSources = ''
      if (g.isImageOnly) {
        metaSources = ' · Source: Uploaded image (0 KB sources used)'
      } else if (g.isMixed) {
        metaSources = ` · Sources: Uploaded image + KB (${g.citedDocIds.length} cited)`
      } else {
        metaSources = ` · Source: Knowledge base (${g.citedDocIds.length} cited of ${res.top.length} retrieved)`
      }
      $('#answer-meta').textContent = `${gen.via}${gen.model ? ' · ' + gen.model : ''}${metaSources}`
      lastResult = { res, gen, g }
    } catch (err) {
      console.error(err); $('#answer-body').innerHTML = `<div class="text-rose-300 text-sm"><i class="fa-solid fa-circle-exclamation mr-2"></i>${esc(err.message)}</div>`
    } finally { btn.disabled = false }
  }

  function renderIntent(intent) {
    $('#intent-badge').innerHTML = `<span class="mr-2">Intent router:</span>` + Object.entries(intent.weights).sort((a, b) => b[1] - a[1]).map(([m, w]) => `<span class="inline-flex items-center gap-1 mr-3"><i class="fa-solid ${MOD[m].icon}" style="color:${MOD[m].color}"></i><span class="font-mono ${m === intent.top ? 'text-white' : ''}">${(w * 100).toFixed(0)}%</span></span>`).join('')
  }

  async function generate(q, top, qImg, isVisualQuery = false, relevantTop = null) {
    const t0 = performance.now()
    const evidenceToSupply = relevantTop != null ? relevantTop : top
    if (cfg.generator === 'llm' && health.llm) {
      try {
        const contexts = evidenceToSupply.map((h, i) => ({
          modality: h.doc.modality,
          title: h.doc.title,
          content: evidenceText(h.doc),
          ref: h.rank || (i + 1)
        }))
        const images = []
        for (const [i, h] of evidenceToSupply.entries()) {
          if (h.doc.modality === 'image' && images.length < 2) {
            try { images.push({ ref: h.rank || (i + 1), data: h.doc.dataURL || await MRAG.imageToDataURL(h.doc.src, 512) }) } catch { }
          }
        }
        const payload = { query: q, contexts, images, model: cfg.model, isVisualQuery }
        if (qImg && qImg.dataURL) payload.queryImage = qImg.dataURL
        const r = await fetch('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
        const j = await r.json()
        if (r.ok && j.answer) return { answer: j.answer, via: 'LLM', model: j.model, ms: performance.now() - t0 }
        health.llm = false
        const prov = (health.llmProvider || 'LLM').toUpperCase()
        const errMsg = j?.error ? ` (${esc(j.error.slice(0, 80))})` : ''
        toast(`<i class="fa-solid fa-triangle-exclamation text-amber-300 mr-2"></i>${prov} generation failed${errMsg} — using extractive grounded generator.`, 4000)
        $('#gen-note').innerHTML = `<i class="fa-solid fa-circle-info text-amber-300 mr-1"></i>${prov} generation unavailable${errMsg}. Using deterministic extractive grounded generator.`
      } catch (err) {
        health.llm = false
        toast('<i class="fa-solid fa-triangle-exclamation text-amber-300 mr-2"></i>LLM connection failed — fell back to extractive generator.', 4000)
      }
    }
    await sleep(250)
    // Extractive fallback for uploaded image queries when no matching KB evidence exists
    if (qImg && (!evidenceToSupply || !evidenceToSupply.length || isVisualQuery)) {
      const imgDesc = qImg.caption || 'the uploaded image'
      return {
        answer: `Direct visual observation: ${imgDesc}. No matching knowledge-base documents were found in the local corpus to supplement this image.`,
        via: 'Extractive (Vision)',
        ms: performance.now() - t0
      }
    }
    return { answer: extractiveAnswer(q, evidenceToSupply), via: 'Extractive', ms: performance.now() - t0 }
  }

  async function typeAnswer(answer, g, top) {
    const body = $('#answer-body'); body.innerHTML = '<p class="typing"></p>'; const p = body.firstChild
    const words = answer.split(/(\s+)/); let acc = ''
    for (let i = 0; i < words.length; i += 3) { acc += words.slice(i, i + 3).join(''); p.textContent = acc; await sleep(14) }
    // final render: sentence spans + clickable citations
    const topLen = top ? top.length : 5
    const html = g.sentences && g.sentences.length
      ? g.sentences.map((s) => {
          if (s.isVisual) {
            return `<span class="sent sent-visual" title="Grounded in uploaded query image">${fmtAnswer(s.s, topLen)}</span>`
          }
          return `<span class="sent ${s.support != null && s.support < 0.35 ? 'weak' : ''}" title="${s.support != null ? 'support ' + pct(s.support) + '%' : 'grounded'}">${fmtAnswer(s.s, topLen)}</span>`
        }).join(' ')
      : fmtAnswer(answer, topLen)
    body.innerHTML = `<p class="fade-in">${html}</p>`
    $$('.cite', body).forEach((c) => c.addEventListener('click', () => focusEvidence(+c.dataset.ref, true, topLen)))
    $$('.cite', body).forEach((c) => c.addEventListener('mouseenter', () => focusEvidence(+c.dataset.ref, false, topLen)))
  }
  const fmtAnswer = (s, topLen = 5) => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\[(\d+)\]/g, (_, ref) => {
    const r = +ref
    if (r >= 1 && r <= topLen) {
      return `<span class="cite" data-ref="${r}">[${r}]</span>`
    } else {
      return `<span class="cite cite-bad" data-ref="${r}" title="Invalid citation: evidence source [${r}] was not in retrieved top-${topLen}!">[${r} ⚠️]</span>`
    }
  })
  function focusEvidence(ref, scroll = true, topLen = 5) {
    if (ref < 1 || ref > topLen) {
      toast(`<i class="fa-solid fa-triangle-exclamation text-rose-400 mr-2"></i>Citation [${ref}] is invalid — source was not in retrieved evidence.`, 3000)
      return
    }
    $$('.ev-card').forEach((c) => c.classList.toggle('hl', +c.dataset.ref === ref))
    const el = $(`.ev-card[data-ref="${ref}"]`)
    if (el) {
      const details = el.closest('details')
      if (details) details.open = true
      if (scroll) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }

  function highlight(text, q) {
    const qt = new Set(tokens(q)); if (!qt.size) return esc(text)
    return esc(text).replace(/[A-Za-z0-9]+/g, (w) => (qt.has(tokens(w)[0]) ? `<mark class="bg-violet-500/25 text-white rounded px-0.5">${w}</mark>` : w))
  }
  function snippet(text, q, n = 260) {
    const sents = text.match(/[^.!?]+[.!?]+/g) || [text]; const qt = new Set(tokens(q))
    const sc = sents.map((s, i) => ({ i, s, v: tokens(s).filter((t) => qt.has(t)).length }))
    const best = sc.sort((a, b) => b.v - a.v)[0]; let out = best.s
    if (out.length < n && sents[best.i + 1]) out += sents[best.i + 1]
    return out.trim().slice(0, n + 60)
  }
  function evidenceBody(d, q) {
    if (d.modality === 'text') return `<p class="text-[13px] text-slate-400 leading-relaxed mt-2">${highlight(snippet(d.text, q), q)}</p>`
    if (d.modality === 'image') return `<div class="flex gap-3 mt-2"><img src="${d.dataURL || d.src}" class="w-28 h-20 rounded-lg object-cover shrink-0 border border-white/10" loading="lazy" alt="${esc(d.title)}"/><p class="text-[12.5px] text-slate-400 leading-relaxed">${highlight(d.caption, q)}<span class="block text-[10.5px] text-slate-600 mt-1">© ${esc(d.source)}</span></p></div>`
    if (d.modality === 'table') {
      const qt = new Set(tokens(q)); const rows = d.rows.map((r) => ({ r, hit: tokens(String(r[0])).some((t) => qt.has(t)) }))
      const show = rows.length > 6 ? [...rows.filter((x) => x.hit), ...rows.filter((x) => !x.hit)].slice(0, 6) : rows
      return `<div class="mt-2 overflow-x-auto"><table class="mini-table"><tr>${d.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr>${show.map(({ r, hit }) => `<tr class="${hit ? 'hit' : ''}">${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table>${rows.length > 6 ? `<div class="text-[10.5px] text-slate-600 mt-1">+${rows.length - 6} more rows</div>` : ''}</div>`
    }
    if (d.modality === 'audio') return `<div class="mt-2 space-y-1.5">${d.segments.map((s) => `<div class="flex gap-2 text-[12.5px]"><button class="play-seg text-amber-300/80 hover:text-amber-200 font-mono text-[11px] shrink-0" data-say="${esc(s.text)}"><i class="fa-solid fa-play text-[9px] mr-1"></i>${fmtT(s.t)}</button><span class="text-slate-500 shrink-0">${esc(s.speaker)}:</span><span class="text-slate-300">${highlight(s.text, q)}</span></div>`).join('')}</div>`
    return ''
  }
  function provLine(h) {
    const p = h.prov; const parts = []
    if (p.bm25) parts.push(`<span title="rank in BM25 list">BM25 #${p.bm25}</span>`)
    if (p.dense) parts.push(`<span title="rank in dense list">Dense #${p.dense}</span>`)
    if (p.visual) parts.push(`<span title="rank in visual list" class="text-pink-300/80">Visual #${p.visual}</span>`)
    if (h.dense != null) parts.push(`<span>cos ${h.dense.toFixed(3)}</span>`)
    return parts.join('<span class="text-slate-700">·</span>')
  }
  function renderEvidence(top, q, opts = {}) {
    const qImg = opts.queryImage
    const isVisual = !!opts.isVisualQuery
    const g = opts.grounding
    const mx = top[0]?.score || 1

    const cat = MRAG.categorizeEvidence(top, opts)
    let outHtml = ''

    // 1. Query Image Card (visually and logically separate from KB evidence)
    if (qImg && qImg.dataURL) {
      outHtml += `
        <div class="query-img-card mb-4 p-3.5 rounded-xl border border-violet-500/30 bg-violet-950/20 shadow-lg">
          <div class="flex items-center justify-between mb-2">
            <span class="badge m-image"><i class="fa-solid fa-camera"></i>Query Image</span>
            <span class="text-[10px] font-mono text-violet-300 uppercase tracking-wider">User Upload · Primary Evidence</span>
          </div>
          <div class="flex gap-3 items-center">
            <img src="${qImg.dataURL}" class="w-20 h-20 rounded-lg object-cover border border-violet-400/30 shrink-0 shadow" alt="Query Image" />
            <div class="min-w-0 flex-1">
              <div class="text-[13px] font-semibold text-white truncate">${esc(qImg.name || 'Uploaded image')}</div>
              <p class="text-[11.5px] text-slate-300 leading-snug mt-1 line-clamp-2">${esc(qImg.caption || 'Image directly forwarded to vision model.')}</p>
              <div class="flex items-center gap-2 mt-2">
                <span class="text-[10px] text-emerald-400 font-mono inline-flex items-center gap-1"><i class="fa-solid fa-circle-check"></i>Supplied to vision model</span>
                <span class="text-[10.5px] text-slate-600">·</span>
                <span class="text-[10px] text-slate-400 font-mono">${isVisual ? 'Direct visual query' : 'Multimodal query'}</span>
              </div>
            </div>
          </div>
        </div>
      `
    }

    // 2. Knowledge-Base Evidence
    if (top.length === 0) {
      outHtml += `<div class="empty-state"><i class="fa-solid fa-inbox"></i><p>No matching evidence found.</p></div>`
    } else if (cat.isImageOnlyAnswer) {
      // Direct visual query / answer used ONLY the uploaded image; 0 KB sources were used
      outHtml += `
        <div class="kb-status-card p-4 rounded-xl border border-white/5 bg-white/[0.02] text-center my-3">
          <div class="text-[13px] font-medium text-slate-300"><i class="fa-solid fa-circle-info text-sky-400 mr-2"></i>No relevant knowledge-base evidence was used</div>
          <p class="text-[11.5px] text-slate-500 mt-1 leading-relaxed">The answer is grounded directly in the uploaded Query Image (0 KB sources used). Retaining unrelated knowledge-base documents was avoided.</p>
        </div>
        <details class="diagnostic-details mt-3 text-xs">
          <summary class="cursor-pointer text-slate-500 hover:text-slate-300 py-1.5 font-mono text-[11px] flex items-center gap-1.5 select-none">
            <i class="fa-solid fa-flask text-violet-400"></i><span>Diagnostic view: Inspect ${cat.unusedCandidates.length} unreferenced candidate(s)</span>
          </summary>
          <div class="mt-2 space-y-2.5 opacity-70">
            ${cat.unusedCandidates.map(({ h, i, badgeLabel }) => `
              <article class="ev-card ev-unused" data-ref="${i + 1}" data-id="${h.id}">
                <div class="flex items-center justify-between mb-1">
                  <div class="flex items-center gap-2"><span class="ev-ref !bg-slate-700 !text-slate-300">${i + 1}</span>${badge(h.doc.modality)}<span class="text-[12px] font-semibold text-slate-300 truncate">${esc(h.doc.title)}</span></div>
                  <span class="text-[10px] text-amber-300/80 font-mono bg-amber-500/10 px-1.5 py-0.5 rounded border border-amber-500/20">${badgeLabel}</span>
                </div>
                ${evidenceBody(h.doc, q)}
                <div class="flex items-center gap-3 mt-2"><div class="score-bar flex-1"><div style="width:${Math.max(4, (h.score / mx) * 100)}%"></div></div><span class="font-mono text-[10px] text-slate-500">${h.score.toFixed(4)}</span></div>
                <div class="flex flex-wrap gap-2 mt-1 text-[10px] font-mono text-slate-500">${provLine(h)}</div>
              </article>
            `).join('')}
          </div>
        </details>
      `
    } else {
      // Genuine KB sources or mixed answer with KB citations
      if (cat.activeEvidence.length > 0) {
        outHtml += `
          <div class="space-y-3">
            ${cat.activeEvidence.map(({ h, i, isCited }) => {
              const badgeHtml = isCited
                ? '<span class="text-[10px] text-emerald-400 font-mono bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20"><i class="fa-solid fa-check mr-1"></i>Cited in answer</span>'
                : '<span class="text-[10px] text-sky-400 font-mono bg-sky-500/10 px-1.5 py-0.5 rounded border border-sky-500/20">Relevant</span>'

              return `
                <article class="ev-card fade-in" data-ref="${i + 1}" style="animation-delay:${i * 50}ms" data-id="${h.id}">
                  <div class="flex items-center justify-between mb-1">
                    <div class="flex items-center gap-2"><span class="ev-ref">${i + 1}</span>${badge(h.doc.modality)}<span class="text-[13px] font-semibold text-white truncate">${esc(h.doc.title)}</span></div>
                    ${badgeHtml}
                  </div>
                  ${evidenceBody(h.doc, q)}
                  <div class="flex items-center gap-3 mt-3"><div class="score-bar flex-1"><div style="width:${Math.max(4, (h.score / mx) * 100)}%"></div></div><span class="font-mono text-[10.5px] text-slate-500">${h.score.toFixed(4)}</span></div>
                  <div class="flex flex-wrap gap-2 mt-1.5 text-[10.5px] font-mono text-slate-500">${provLine(h)}</div>
                </article>
              `
            }).join('')}
          </div>
        `
      } else {
        outHtml += `
          <div class="kb-status-card p-4 rounded-xl border border-white/5 bg-white/[0.02] text-center my-3">
            <div class="text-[13px] font-medium text-slate-300"><i class="fa-solid fa-circle-info text-sky-400 mr-2"></i>No relevant knowledge-base evidence found</div>
            <p class="text-[11.5px] text-slate-500 mt-1 leading-relaxed">Retrieved candidates did not meet relevance criteria for this question.</p>
          </div>
        `
      }

      if (cat.unusedCandidates.length > 0) {
        outHtml += `
          <details class="diagnostic-details mt-3 text-xs">
            <summary class="cursor-pointer text-slate-500 hover:text-slate-300 py-1.5 font-mono text-[11px] flex items-center gap-1.5 select-none">
              <i class="fa-solid fa-flask text-violet-400"></i><span>Diagnostic view: Inspect ${cat.unusedCandidates.length} unreferenced candidate(s)</span>
            </summary>
            <div class="mt-2 space-y-2.5 opacity-70">
              ${cat.unusedCandidates.map(({ h, i, badgeLabel }) => `
                <article class="ev-card ev-unused" data-ref="${i + 1}" data-id="${h.id}">
                  <div class="flex items-center justify-between mb-1">
                    <div class="flex items-center gap-2"><span class="ev-ref !bg-slate-700 !text-slate-300">${i + 1}</span>${badge(h.doc.modality)}<span class="text-[12px] font-semibold text-slate-300 truncate">${esc(h.doc.title)}</span></div>
                    <span class="text-[10px] text-amber-300/80 font-mono bg-amber-500/10 px-1.5 py-0.5 rounded border border-amber-500/20">${badgeLabel}</span>
                  </div>
                  ${evidenceBody(h.doc, q)}
                  <div class="flex items-center gap-3 mt-2"><div class="score-bar flex-1"><div style="width:${Math.max(4, (h.score / mx) * 100)}%"></div></div><span class="font-mono text-[10px] text-slate-500">${h.score.toFixed(4)}</span></div>
                  <div class="flex flex-wrap gap-2 mt-1 text-[10px] font-mono text-slate-500">${provLine(h)}</div>
                </article>
              `).join('')}
            </div>
          </details>
        `
      }
    }

    $('#evidence-list').innerHTML = outHtml

    const mix = {}
    if (cat.isImageOnlyAnswer && qImg) {
      mix.image = 1
    } else {
      cat.activeEvidence.forEach(({ h }) => (mix[h.doc.modality] = (mix[h.doc.modality] || 0) + 1))
      if (qImg && !mix.image) mix.image = 1
    }
    $('#modality-mix').innerHTML = Object.entries(mix).map(([m, n]) => `<span class="badge m-${m}" title="${n} ${m}"><i class="fa-solid ${MOD[m].icon}"></i>${n}</span>`).join('')
    $$('.play-seg').forEach((b) => b.addEventListener('click', (e) => { e.stopPropagation(); speak(b.dataset.say) }))
    $$('.ev-card').forEach((c) => c.addEventListener('click', () => openDoc(Index.byId[c.dataset.id])))
  }
  function speak(t) { if (!window.speechSynthesis) return toast('Speech synthesis unsupported'); speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.rate = 0.95; speechSynthesis.speak(u) }

  function metricCard(label, v, color, hint) {
    if (v === null || v === undefined) {
      return `<div class="metric" title="${esc(hint)}"><div class="m-l">${label}</div><div class="m-v text-slate-400 font-normal text-lg">N/A</div><div class="m-bar"><div style="width:0%;background:rgba(255,255,255,0.1)"></div></div></div>`
    }
    return `<div class="metric" title="${esc(hint)}"><div class="m-l">${label}</div><div class="m-v">${pct(v)}<span class="text-sm text-slate-500">%</span></div><div class="m-bar"><div style="width:${Math.min(100, Math.max(0, v * 100))}%;background:${color}"></div></div></div>`
  }
  function renderGrounding(g, top) {
    let invalidAlert = ''
    if (g.invalidCitations && g.invalidCitations.length) {
      invalidAlert = `<div class="mt-2 text-rose-300 text-[11px] font-medium"><i class="fa-solid fa-triangle-exclamation mr-1"></i>Hallucinated citations: [${g.invalidCitations.join(', ')}]</div>`
    } else if (g.citedDocIds && g.citedDocIds.length > 0) {
      invalidAlert = `<div class="mt-2 text-emerald-400/90 text-[11px]"><i class="fa-solid fa-check mr-1"></i>All citations grounded in retrieved sources</div>`
    }

    let imageCard = ''
    if (g.imageGroundingStatus) {
      imageCard = `
        <div class="metric col-span-2 md:col-span-4 bg-violet-950/20 border-violet-500/30">
          <div class="flex items-center justify-between">
            <div class="m-l !text-violet-300"><i class="fa-solid fa-camera mr-1.5"></i>Visual Grounding</div>
            <span class="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">Supplied to vision model</span>
          </div>
          <div class="text-[13px] text-white font-medium mt-1.5">${esc(g.imageGroundingStatus)}</div>
          <div class="text-[10.5px] text-slate-400 mt-1 flex flex-wrap gap-x-3 gap-y-1">
            <span>Sources used: <b class="text-slate-200">${esc(g.sourcesUsed.join(' + ') || 'Uploaded Image')}</b></span>
            <span>·</span>
            <span class="text-slate-400">Independently verified pixel grounding score unavailable</span>
          </div>
        </div>
      `
    }

    const faithHint = g.isImageOnly
      ? 'Not applicable: direct visual response grounded in uploaded image rather than KB document passages.'
      : 'Heuristic: lexical token support of each cited sentence by its retrieved evidence'
    const covHint = g.isImageOnly
      ? 'Not applicable: response describes uploaded image without requiring external KB citations.'
      : 'Share of sentences carrying at least one knowledge-base citation'
    const valHint = g.isImageOnly
      ? 'Not applicable: no knowledge-base citations made in pure visual response.'
      : 'Proportion of citations pointing to genuine retrieved evidence [1..k]'
    const utilHint = g.isImageOnly
      ? 'Share of retrieved KB items cited (0% — answer generated directly from uploaded image).'
      : 'Share of retrieved items that were cited in the answer'

    $('#grounding-metrics').innerHTML =
      metricCard('KB Faithfulness', g.faithfulness, 'linear-gradient(90deg,#34d399,#22d3ee)', faithHint) +
      metricCard('Citation coverage', g.citationCoverage, 'linear-gradient(90deg,#a78bfa,#60a5fa)', covHint) +
      metricCard('Citation validity', g.citationValidity, 'linear-gradient(90deg,#22d3ee,#a78bfa)', valHint) +
      metricCard('Evidence utilisation', g.utilization, 'linear-gradient(90deg,#f472b6,#a78bfa)', utilHint) +
      `<div class="metric"><div class="m-l">Modalities cited</div><div class="flex flex-wrap gap-1 mt-2">${(g.modalities || []).map(badge).join('') || '<span class="text-slate-500 text-sm">none</span>'}</div><div class="text-[10.5px] text-slate-500 mt-2">${(g.sentences || []).filter((s) => s.support != null && s.support < 0.35 && !s.isVisual).length} weakly-supported claim(s)</div>${invalidAlert}</div>` +
      imageCard
  }

  // ───────────── document modal ─────────────
  function openDoc(d) {
    if (!d) return
    let body = ''
    if (d.modality === 'image') body = `<img src="${d.dataURL || d.src}" class="w-full rounded-xl mb-4 max-h-[420px] object-contain bg-black/40"/><p class="text-slate-300">${esc(d.caption)}</p><div class="flex flex-wrap gap-1.5 mt-3">${Object.entries(d.concepts || {}).sort((a, b) => b[1] - a[1]).map(([c, w]) => `<span class="chip !cursor-default">${esc(c)} <span class="font-mono text-slate-500">${(+w).toFixed(1)}</span></span>`).join('')}</div>`
    else if (d.modality === 'table') body = `<p class="text-slate-400 text-sm mb-3">${esc(d.caption)}</p><div class="overflow-x-auto"><table class="mini-table !text-[13px]"><tr>${d.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr>${d.rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table></div>`
    else if (d.modality === 'audio') body = `<div class="flex items-center gap-3 mb-4"><button id="play-all" class="btn-primary !py-2"><i class="fa-solid fa-play"></i>Play transcript (TTS)</button><span class="text-xs text-slate-500">${d.duration || ''}s excerpt</span></div>` + evidenceBody(d, '')
    else body = `<p class="text-slate-300 leading-7">${esc(d.text)}</p>`
    $('#modal-body').innerHTML = `<div class="flex items-start justify-between gap-4 mb-4"><div><div class="mb-2">${badge(d.modality)} <span class="font-mono text-[11px] text-slate-500 ml-2">${d.id}</span></div><h3 class="text-xl font-bold text-white">${esc(d.title)}</h3><div class="text-xs text-slate-500 mt-1">${esc(d.source || '')}</div></div><button id="modal-close" class="btn-ghost !px-3 !py-2"><i class="fa-solid fa-xmark"></i></button></div>${body}
      <details class="mt-5"><summary class="text-xs text-slate-500 cursor-pointer">Serialized form used for indexing</summary><pre class="text-[11px] text-slate-400 whitespace-pre-wrap font-mono mt-2 bg-black/30 p-3 rounded-lg">${esc(MRAG.serialize(d))}</pre></details>`
    openModal()
    $('#modal-close').onclick = closeModal
    const pa = $('#play-all'); if (pa) pa.onclick = () => speak(d.segments.map((s) => `${s.speaker} says: ${s.text}`).join('. '))
    $$('.play-seg', $('#modal-body')).forEach((b) => b.addEventListener('click', () => speak(b.dataset.say)))
  }
  const openModal = () => { $('#modal').classList.remove('hidden'); $('#modal').classList.add('flex') }
  const closeModal = () => { $('#modal').classList.add('hidden'); $('#modal').classList.remove('flex'); window.speechSynthesis?.cancel() }
  $('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') closeModal() })
  document.addEventListener('keydown', (e) => e.key === 'Escape' && closeModal())

  // ───────────── COMPARE ─────────────
  let cmpSel = ['C1', 'C3', 'C5', 'C8']
  $('#bench-list').innerHTML = BENCH.map((b) => `<option value="${esc(b.q)}">`).join('')
  function renderCmpPresets() {
    $('#compare-presets').innerHTML = '<span class="text-xs text-slate-500 self-center mr-1">Variants (pick up to 4):</span>' + PRESETS.map((p) => `<button class="chip ${cmpSel.includes(p.id) ? '!bg-violet-500/30 !text-white !border-violet-400/50' : ''}" data-p="${p.id}">${p.id} · ${p.name}</button>`).join('')
  }
  renderCmpPresets()
  $('#compare-presets').addEventListener('click', (e) => {
    const b = e.target.closest('[data-p]'); if (!b) return; const id = b.dataset.p
    cmpSel = cmpSel.includes(id) ? cmpSel.filter((x) => x !== id) : [...cmpSel, id].slice(-4)
    cmpSel.sort(); renderCmpPresets(); if ($('#compare-input').value.trim()) runCompare()
  })
  $('#compare-form').addEventListener('submit', (e) => { e.preventDefault(); runCompare() })
  async function runCompare() {
    const q = $('#compare-input').value.trim(); if (!q) return
    const bench = BENCH.find((b) => b.q.toLowerCase() === q.toLowerCase())
    const qv = (await Emb.embed([q]))[0]
    const cards = []
    for (const id of cmpSel) {
      const p = PRESETS.find((x) => x.id === id)
      const r = await retrieve({ text: q }, { ...cfg, ...p, k: cfg.k, modalities: ['text', 'image', 'table', 'audio'] }, { qv })
      const m = bench ? irMetrics(r.ranked.map((x) => x.id), bench.rel, cfg.k) : null
      const g = grounding(extractiveAnswer(q, r.top), r.top)
      cards.push({ p, r, m, g })
    }
    const best = bench ? Math.max(...cards.map((c) => c.m.ndcg)) : null
    $('#compare-grid').innerHTML = cards.map(({ p, r, m, g }, ci) => `
      <div class="card p-5 cmp-card fade-in" style="animation-delay:${ci * 70}ms">
        <div class="flex items-center justify-between"><span class="font-mono text-xs text-violet-300">${p.id}</span>${m && m.ndcg === best ? '<span class="badge m-table"><i class="fa-solid fa-trophy"></i>best</span>' : ''}</div>
        <div class="text-white font-semibold mt-1">${p.name}</div>
        <div class="text-[11px] text-slate-500 font-mono mt-1">${p.representation} · ${p.retriever} · ${p.fusion}${p.mmr ? ' · mmr' : ''}</div>
        ${m ? `<div class="grid grid-cols-3 gap-2 mt-4">${[['nDCG', m.ndcg], ['Recall', m.recall], ['MRR', m.mrr]].map(([l, v]) => `<div class="bg-white/[.03] rounded-lg p-2 text-center"><div class="text-[10px] uppercase text-slate-500 tracking-wider">${l}</div><div class="font-bold text-white">${v.toFixed(2)}</div></div>`).join('')}</div>` : ''}
        <ol class="mt-4 space-y-2">${r.top.map((h) => { const g2 = bench ? (bench.rel[h.id] || 0) : null; return `<li class="flex items-center gap-2 text-[13px]"><span class="rk">${h.rank}</span><i class="fa-solid ${MOD[h.doc.modality].icon} w-4" style="color:${MOD[h.doc.modality].color}"></i><span class="truncate flex-1 ${g2 === 0 ? 'text-slate-500' : 'text-slate-200'}">${esc(h.doc.title)}</span>${g2 != null ? `<i class="fa-solid ${g2 ? 'fa-circle-check' : 'fa-circle-xmark'} rel-${g2}" title="relevance ${g2}"></i>` : ''}</li>` }).join('')}</ol>
        <div class="mt-4 pt-3 border-t border-white/5 text-[11px] text-slate-500 flex justify-between"><span>Faithfulness <b class="text-slate-300">${pct(g.faithfulness)}%</b></span><span>Modalities <b class="text-slate-300">${new Set(r.top.map((h) => h.doc.modality)).size}</b></span></div>
      </div>`).join('')
  }

  // ───────────── BENCHMARK ─────────────
  $('#bench-count').textContent = BENCH.length; $('#bench-configs').textContent = PRESETS.length
  let benchRows = [], benchSort = { key: 'ndcg', dir: -1 }, charts = {}
  let detailedQueryRuns = []
  const COLS = [['id', 'ID'], ['name', 'Configuration'], ['ndcg', 'nDCG@k (±SE)'], ['recall', 'Recall@k'], ['mrr', 'MRR@k'], ['hit', 'Hit@k'], ['modalCoverage', 'Modal cov.'], ['faith', 'Faithfulness'], ['citeVal', 'Citation validity'], ['ms', 'Latency (ms)']]
  $('#bench-run').addEventListener('click', runBenchmark)

  function calcSE(values) {
    if (!values || values.length < 2) return 0
    const mean = values.reduce((s, x) => s + x, 0) / values.length
    const variance = values.reduce((s, x) => s + Math.pow(x - mean, 2), 0) / (values.length - 1)
    return Math.sqrt(variance / values.length)
  }

  async function runBenchmark() {
    const k = +$('#bench-k').value; const btn = $('#bench-run'); btn.disabled = true
    $('#bench-progress').classList.remove('hidden')
    const qvs = await Emb.embed(BENCH.map((b) => b.q))
    benchRows = []; detailedQueryRuns = []; const total = PRESETS.length * BENCH.length; let done = 0
    for (const p of PRESETS) {
      const acc = { ndcg: 0, recall: 0, mrr: 0, hit: 0, modalCoverage: 0, faith: 0, cite: 0, citeVal: 0, ms: 0 }
      const byIntent = {}
      const configQueryRuns = []
      for (const [qi, b] of BENCH.entries()) {
        const t0 = performance.now()
        const r = await retrieve({ text: b.q }, { ...p, k, alpha: 0.35, lambda: 0.7, modalities: ['text', 'image', 'table', 'audio'] }, { qv: qvs[qi] })
        const ms = performance.now() - t0
        const m = irMetrics(r.ranked.map((x) => x.id), b.rel, k)
        const g = grounding(extractiveAnswer(b.q, r.top), r.top)
        for (const key of ['ndcg', 'recall', 'mrr', 'hit', 'modalCoverage']) acc[key] += m[key]
        acc.faith += g.faithfulness; acc.cite += g.citationCoverage; acc.citeVal += g.citationValidity; acc.ms += ms
        ;(byIntent[b.intent] = byIntent[b.intent] || []).push(m.ndcg)
        const qRecord = {
          cfgId: p.id, cfgName: p.name, qid: b.id, query: b.q, intent: b.intent,
          ndcg: m.ndcg, recall: m.recall, mrr: m.mrr, hit: m.hit, modalCoverage: m.modalCoverage,
          faith: g.faithfulness, cite: g.citationCoverage, citeVal: g.citationValidity, ms
        }
        configQueryRuns.push(qRecord)
        detailedQueryRuns.push(qRecord)
        done++; if (done % 6 === 0) { $('#bench-bar').style.width = (done / total) * 100 + '%'; $('#bench-progress-label').textContent = `${p.id} · ${b.id} · ${done}/${total} runs`; await sleep(0) }
      }
      const n = BENCH.length; const row = { id: p.id, name: p.name, p, queryRuns: configQueryRuns }
      Object.keys(acc).forEach((key) => (row[key] = acc[key] / n))
      row.ndcg_se = calcSE(configQueryRuns.map((x) => x.ndcg))
      row.intent = Object.fromEntries(Object.entries(byIntent).map(([i, a]) => [i, a.reduce((s, x) => s + x, 0) / a.length]))
      benchRows.push(row)
    }
    $('#bench-bar').style.width = '100%'; $('#bench-progress-label').textContent = `${total} retrieval+generation runs complete · embeddings: ${Emb.name()} · k=${k}`
    btn.disabled = false; renderBench()
  }
  function heatColor(v) { const h = 0 + v * 150; return `background:hsla(${h},70%,45%,${0.12 + v * 0.25});color:hsl(${h},80%,${70 + v * 10}%)` }
  function renderBench() {
    const rows = [...benchRows].sort((a, b) => { const x = a[benchSort.key], y = b[benchSort.key]; return (typeof x === 'string' ? x.localeCompare(y) : x - y) * benchSort.dir })
    const best = {}; COLS.slice(2).forEach(([k]) => (best[k] = k === 'ms' ? Math.min(...benchRows.map((r) => r[k])) : Math.max(...benchRows.map((r) => r[k]))))
    $('#bench-table').innerHTML = `<thead><tr>${COLS.map(([k, l]) => `<th data-k="${k}">${l}${benchSort.key === k ? ` <i class="fa-solid fa-caret-${benchSort.dir < 0 ? 'down' : 'up'}"></i>` : ''}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${COLS.map(([k]) => {
      if (k === 'id') return `<td class="font-mono text-violet-300">${r.id}</td>`
      if (k === 'name') return `<td><div class="text-white font-medium">${r.name}</div><div class="text-[11px] text-slate-500 font-mono">${r.p.representation} · ${r.p.retriever} · ${r.p.fusion}${r.p.mmr ? ' · mmr' : ''}</div></td>`
      if (k === 'ms') return `<td class="font-mono text-slate-400 ${r[k] === best[k] ? 'best' : ''}">${r[k].toFixed(2)}</td>`
      if (k === 'ndcg') return `<td><span class="heat" style="${heatColor(r[k])}">${r[k].toFixed(3)}</span><span class="text-[10px] text-slate-500 font-mono ml-1">±${(r.ndcg_se || 0).toFixed(3)}</span>${r[k] === best[k] ? ' <i class="fa-solid fa-star text-amber-300 text-[10px]"></i>' : ''}</td>`
      return `<td><span class="heat" style="${heatColor(r[k])}">${r[k].toFixed(3)}</span>${r[k] === best[k] ? ' <i class="fa-solid fa-star text-amber-300 text-[10px]"></i>' : ''}</td>`
    }).join('')}</tr>`).join('')}</tbody>`
    $$('#bench-table th').forEach((th) => th.addEventListener('click', () => { const k = th.dataset.k; benchSort = { key: k, dir: benchSort.key === k ? -benchSort.dir : -1 }; renderBench() }))
    // highlights
    const R = Object.fromEntries(benchRows.map((r) => [r.id, r]))
    const top = [...benchRows].sort((a, b) => b.ndcg - a.ndcg)[0]
    const gain = (top.ndcg - R.C1.ndcg) / Math.max(1e-6, R.C1.ndcg)
    const hl = [
      ['fa-trophy', 'Best configuration', top.id, top.name + ` · nDCG ${top.ndcg.toFixed(3)} (±${(top.ndcg_se || 0).toFixed(3)})`],
      ['fa-arrow-trend-up', 'Gain vs text-only BM25', `${gain >= 0 ? '+' : ''}${(gain * 100).toFixed(0)}%`, `nDCG ${R.C1.ndcg.toFixed(3)} → ${top.ndcg.toFixed(3)}`],
      ['fa-code-merge', 'RRF vs score fusion', `${((R.C5.ndcg - R.C4.ndcg) * 100).toFixed(1)} pts`, `C5 ${R.C5.ndcg.toFixed(3)} vs C4 ${R.C4.ndcg.toFixed(3)} (nDCG)`],
      ['fa-shuffle', 'MMR → modal coverage', `${((R.C8.modalCoverage - R.C7.modalCoverage) * 100).toFixed(1)} pts`, `C7 ${pct(R.C7.modalCoverage)}% → C8 ${pct(R.C8.modalCoverage)}%`]
    ]
    $('#bench-highlights').innerHTML = hl.map(([ic, l, v, s]) => `<div class="hl-card fade-in"><div class="text-[11px] uppercase tracking-wider text-slate-400"><i class="fa-solid ${ic} text-violet-300 mr-2"></i>${l}</div><div class="text-3xl font-extrabold text-white mt-2">${v}</div><div class="text-xs text-slate-400 mt-1">${s}</div></div>`).join('')
    renderCharts(R)
    // findings
    const intents = ['text', 'image', 'table', 'audio']
    const f = []
    f.push(`Adding non-text modalities lifts mean nDCG from <b>${R.C2.ndcg.toFixed(3)}</b> (text-only dense) to <b>${R.C6.ndcg.toFixed(3)}</b> (joint hybrid RRF); the effect is concentrated on <b>image</b> (${R.C2.intent.image.toFixed(2)} → ${R.C6.intent.image.toFixed(2)}) and <b>audio</b> (${R.C2.intent.audio.toFixed(2)} → ${R.C6.intent.audio.toFixed(2)}) intents.`)
    const dT = R.C5.intent.table - R.C3.intent.table
    f.push(`Hybrid sparse+dense retrieval ${R.C5.ndcg >= R.C3.ndcg ? 'outperforms' : 'underperforms'} dense-only early fusion (C5 ${R.C5.ndcg.toFixed(3)} vs C3 ${R.C3.ndcg.toFixed(3)}); on <b>table</b> queries the difference is ${Math.abs(dT) < 0.01 ? 'negligible' : (dT > 0 ? '+' : '') + dT.toFixed(3)} (${R.C3.intent.table.toFixed(3)} → ${R.C5.intent.table.toFixed(3)}). Sparse matching matters more with weaker embedders — switch to local embeddings to see a larger gap.`)
    f.push(`Rank-based fusion (RRF) is ${R.C5.ndcg >= R.C4.ndcg ? 'more robust than' : 'weaker than'} min-max score fusion (C5 vs C4) because scores from different modality channels are not calibrated against each other.`)
    f.push(`Intent-routed fusion ${R.C7.ndcg >= R.C6.ndcg ? 'improves' : 'changes'} nDCG from ${R.C6.ndcg.toFixed(3)} to ${R.C7.ndcg.toFixed(3)}; MMR trades ${((R.C7.ndcg - R.C8.ndcg) * 100).toFixed(1)} nDCG pts for ${((R.C8.modalCoverage - R.C7.modalCoverage) * 100).toFixed(1)} pts of modal coverage.`)
    const mm = benchRows.filter((r) => r.p.representation !== 'textonly'); const fb = [...mm].sort((a, b) => b.faith - a.faith)[0]
    f.push(`Text-only baselines score ~${pct(R.C1.faith)}% faithfulness only because they copy passages verbatim — yet they miss the evidence (recall ${R.C1.recall.toFixed(2)}). Among multimodal pipelines, <b>${fb.id}</b> is the most faithful (${pct(fb.faith)}%) while keeping recall at ${fb.recall.toFixed(2)}: faithfulness is meaningful only together with retrieval quality. Per-intent winners: ${intents.map((i) => `${i}: <b>${[...benchRows].sort((a, b) => b.intent[i] - a.intent[i])[0].id}</b>`).join(', ')}.`)
    $('#bench-findings').innerHTML = f.map((x) => `<li class="flex gap-3"><i class="fa-solid fa-circle-check text-emerald-400 mt-1"></i><span>${x}</span></li>`).join('')
  }
  const PAL = ['#64748b', '#94a3b8', '#60a5fa', '#38bdf8', '#22d3ee', '#a78bfa', '#c084fc', '#f472b6']
  function renderCharts(R) {
    Chart.defaults.color = '#94a3b8'; Chart.defaults.borderColor = 'rgba(255,255,255,.06)'; Chart.defaults.font.family = 'Inter'
    Object.values(charts).forEach((c) => c.destroy())
    const intents = ['text', 'image', 'table', 'audio']
    charts.bar = new Chart($('#chart-intent'), { type: 'bar', data: { labels: intents.map((i) => i[0].toUpperCase() + i.slice(1) + ' queries'), datasets: benchRows.map((r, i) => ({ label: r.id, data: intents.map((x) => r.intent[x] || 0), backgroundColor: PAL[i], borderRadius: 4 })) }, options: { maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { labels: { boxWidth: 10 } }, tooltip: { callbacks: { label: (c) => `${c.dataset.label} ${benchRows[c.datasetIndex].name}: ${c.raw.toFixed(3)}` } } } } })
    const pick = [R.C1, ...[...benchRows].sort((a, b) => b.ndcg - a.ndcg).filter((r) => r.id !== 'C1').slice(0, 3)]
    const keys = [['ndcg', 'nDCG'], ['recall', 'Recall'], ['mrr', 'MRR'], ['hit', 'Hit'], ['modalCoverage', 'Modal cov.'], ['faith', 'Faithful']]
    const rc = ['#64748b', '#22d3ee', '#a78bfa', '#f472b6']
    charts.radar = new Chart($('#chart-radar'), { type: 'radar', data: { labels: keys.map((k) => k[1]), datasets: pick.map((r, i) => ({ label: `${r.id} ${r.name}`, data: keys.map(([k]) => r[k]), borderColor: rc[i], backgroundColor: rc[i] + '22', pointRadius: 2 })) }, options: { maintainAspectRatio: false, scales: { r: { min: 0, max: 1, ticks: { display: false }, grid: { color: 'rgba(255,255,255,.07)' }, angleLines: { color: 'rgba(255,255,255,.07)' } } }, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10 } } } } })
  }
  $('#bench-export').addEventListener('click', () => {
    if (!benchRows.length) return toast('Run the benchmark first.')
    const headSummary = ['# CONFIGURATION SUMMARY', 'id', 'name', 'representation', 'retriever', 'fusion', 'mmr', 'ndcg', 'ndcg_se', 'recall', 'mrr', 'hit', 'modal_coverage', 'faithfulness', 'citation_coverage', 'citation_validity', 'latency_ms', 'ndcg_text', 'ndcg_image', 'ndcg_table', 'ndcg_audio']
    const summaryLines = benchRows.map((r) => ['', r.id, `"${r.name}"`, r.p.representation, r.p.retriever, r.p.fusion, r.p.mmr, r.ndcg, r.ndcg_se || 0, r.recall, r.mrr, r.hit, r.modalCoverage, r.faith, r.cite, r.citeVal || 1, r.ms, r.intent.text, r.intent.image, r.intent.table, r.intent.audio].map((x) => (typeof x === 'number' ? x.toFixed(4) : x)).join(','))

    const headDetail = ['', '# QUERY-LEVEL RUNS', 'config_id', 'query_id', 'intent', 'query', 'ndcg', 'recall', 'mrr', 'hit', 'modal_coverage', 'faithfulness', 'citation_coverage', 'citation_validity', 'latency_ms']
    const detailLines = detailedQueryRuns.map((q) => ['', q.cfgId, q.qid, q.intent, `"${q.query.replace(/"/g, '""')}"`, q.ndcg, q.recall, q.mrr, q.hit, q.modalCoverage, q.faith, q.cite, q.citeVal, q.ms].map((x) => (typeof x === 'number' ? x.toFixed(4) : x)).join(','))

    const csvContent = [headSummary.join(','), ...summaryLines, '', headDetail.join(','), ...detailLines].join('\n')
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csvContent], { type: 'text/csv' })); a.download = `mmrag_benchmark_${Emb.name()}_detailed.csv`; a.click()
  })

  // ───────────── EMBEDDING SPACE ─────────────
  const Space = {
    pts: [], q: null, nn: [], hover: null,
    reset() { this.pts = []; this.q = null; this.nn = []; if (!$('#tab-space').classList.contains('hidden')) this.init(); else spaceDrawn = false },
    init() {
      const items = []
      for (const d of Index.docs) items.push({ id: d.id, d, kind: d.modality, v: Index.vec[d.id] })
      for (const d of Index.docs) if (Index.vis[d.id]) items.push({ id: d.id + '#vis', d, kind: 'visual', v: Index.vis[d.id] })
      this.proj = pca2(items.map((x) => x.v))
      this.items = items.map((x, i) => ({ ...x, p: this.proj.points[i] }))
      this.q = null; this.nn = []
      this.gap(); this.draw(); this.bind()
    },
    gap() {
      const dot = MRAG.dot; const by = (k) => this.items.filter((x) => x.kind === k)
      const mean = (A, B) => { let s = 0, n = 0; A.forEach((a) => B.forEach((b) => { if (a !== b) { s += dot(a.v, b.v); n++ } })); return n ? s / n : 0 }
      const T = by('text'), I = by('image'), V = by('visual'), B = by('table'), A = by('audio')
      const rows = [['text ↔ text', mean(T, T)], ['text ↔ image (caption)', mean(T, I)], ['text ↔ image (visual)', mean(T, V)], ['caption ↔ visual', mean(I, V)], ['text ↔ table', mean(T, B)], ['text ↔ audio', mean(T, A)]]
      // paired: caption vec vs its own visual vec
      const paired = I.map((i) => dot(i.v, Index.vis[i.d.id])).reduce((s, x) => s + x, 0) / Math.max(1, I.length)
      rows.push(['caption ↔ own visual (paired)', paired])
      const mx = Math.max(...rows.map((r) => r[1]))
      $('#gap-stats').innerHTML = `<div class="text-[11px] text-slate-500 mb-2">Mean cosine similarity between groups (${Emb.name()})</div>` + rows.map(([l, v]) => `<div><div class="flex justify-between text-[12px]"><span class="text-slate-400">${l}</span><span class="font-mono text-slate-200">${v.toFixed(3)}</span></div><div class="score-bar mt-1"><div style="width:${Math.max(3, (v / mx) * 100)}%"></div></div></div>`).join('')
    },
    async project(text) {
      const qv = (await Emb.embed([text]))[0]
      this.q = { p: this.proj.project(qv), text }
      const sims = this.items.map((x) => ({ x, s: MRAG.dot(qv, x.v) })).sort((a, b) => b.s - a.s).slice(0, 6)
      this.nn = sims
      $('#space-nn').innerHTML = sims.map(({ x, s }, i) => `<li class="flex items-center gap-2"><span class="font-mono text-[11px] text-slate-500 w-4">${i + 1}</span><i class="fa-solid ${x.kind === 'visual' ? 'fa-eye' : MOD[x.kind].icon}" style="color:${x.kind === 'visual' ? '#e879f9' : MOD[x.kind].color}"></i><span class="truncate flex-1 text-slate-300">${esc(x.d.title)}${x.kind === 'visual' ? ' <span class="text-[10px] text-fuchsia-300">(visual)</span>' : ''}</span><span class="font-mono text-[11px] text-slate-400">${s.toFixed(3)}</span></li>`).join('')
      this.draw()
    },
    bounds() {
      const all = this.items.map((x) => x.p).concat(this.q ? [this.q.p] : [])
      const xs = all.map((p) => p[0]), ys = all.map((p) => p[1])
      return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) }
    },
    draw() {
      const cv = $('#space-canvas'); if (!cv || !this.items) return
      const dpr = window.devicePixelRatio || 1; const W = cv.clientWidth, H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr
      const g = cv.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H)
      const b = this.bounds(); const pad = 50
      const X = (x) => pad + ((x - b.x0) / (b.x1 - b.x0 || 1)) * (W - 2 * pad), Y = (y) => pad + ((y - b.y0) / (b.y1 - b.y0 || 1)) * (H - 2 * pad)
      this.toScreen = (p) => [X(p[0]), Y(p[1])]
      // grid
      g.strokeStyle = 'rgba(255,255,255,.04)'; for (let i = 0; i < W; i += 40) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i, H); g.stroke() } for (let i = 0; i < H; i += 40) { g.beginPath(); g.moveTo(0, i); g.lineTo(W, i); g.stroke() }
      const showVis = $('#space-vis').checked, labels = $('#space-labels').checked
      // pair links caption↔visual
      if (showVis) for (const it of this.items.filter((x) => x.kind === 'visual')) { const c = this.items.find((x) => x.id === it.d.id); const [a, bb] = [this.toScreen(c.p), this.toScreen(it.p)]; g.strokeStyle = 'rgba(232,121,249,.25)'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(...a); g.lineTo(...bb); g.stroke(); g.setLineDash([]) }
      // query links
      if (this.q) { const qp = this.toScreen(this.q.p); this.nn.forEach(({ x, s }) => { if (x.kind === 'visual' && !showVis) return; const p = this.toScreen(x.p); const grd = g.createLinearGradient(...qp, ...p); grd.addColorStop(0, 'rgba(255,255,255,.8)'); grd.addColorStop(1, 'rgba(167,139,250,.15)'); g.strokeStyle = grd; g.lineWidth = 1 + s * 2; g.beginPath(); g.moveTo(...qp); g.lineTo(...p); g.stroke() }); g.lineWidth = 1 }
      for (const it of this.items) {
        if (it.kind === 'visual' && !showVis) continue
        const [x, y] = this.toScreen(it.p); it.sx = x; it.sy = y
        const col = it.kind === 'visual' ? '#e879f9' : MOD[it.kind].color
        g.shadowColor = col; g.shadowBlur = this.hover === it ? 18 : 8; g.fillStyle = col
        g.beginPath()
        if (it.kind === 'visual') { g.moveTo(x, y - 7); g.lineTo(x + 7, y); g.lineTo(x, y + 7); g.lineTo(x - 7, y); g.closePath() }
        else if (it.kind === 'table') g.rect(x - 5, y - 5, 10, 10)
        else if (it.kind === 'audio') { g.moveTo(x, y - 7); g.lineTo(x + 6.5, y + 5); g.lineTo(x - 6.5, y + 5); g.closePath() }
        else g.arc(x, y, this.hover === it ? 7 : 5.5, 0, Math.PI * 2)
        g.fill(); g.shadowBlur = 0
        if (labels) { g.fillStyle = 'rgba(203,213,225,.55)'; g.font = '10.5px Inter'; g.fillText(it.d.title.slice(0, 26) + (it.kind === 'visual' ? ' ◇' : ''), x + 9, y + 3) }
      }
      if (this.q) { const [x, y] = this.toScreen(this.q.p); g.fillStyle = 'white'; g.shadowColor = 'white'; g.shadowBlur = 20; g.beginPath(); g.arc(x, y, 8, 0, Math.PI * 2); g.fill(); g.shadowBlur = 0; g.font = '600 12px Inter'; g.fillText('Q: ' + this.q.text.slice(0, 40), x + 12, y - 10) }
      // legend
      const leg = [['Text', '#60a5fa'], ['Image (caption)', '#f472b6'], ['Image (visual)', '#e879f9'], ['Table', '#34d399'], ['Audio', '#fbbf24']]
      g.font = '11px Inter'; leg.forEach(([l, c], i) => { g.fillStyle = c; g.beginPath(); g.arc(18, 18 + i * 18, 4, 0, Math.PI * 2); g.fill(); g.fillStyle = '#94a3b8'; g.fillText(l, 28, 22 + i * 18) })
      g.fillStyle = '#475569'; g.fillText(`PCA of ${this.items.length} vectors · ${Emb.name()}`, W - 230, H - 12)
    },
    bind() {
      if (this.bound) return; this.bound = true
      const cv = $('#space-canvas'), tip = $('#space-tip')
      cv.addEventListener('mousemove', (e) => {
        const r = cv.getBoundingClientRect(); const mx = e.clientX - r.left, my = e.clientY - r.top
        let best = null, bd = 14
        for (const it of this.items) { if (it.sx == null) continue; const d = Math.hypot(it.sx - mx, it.sy - my); if (d < bd) { bd = d; best = it } }
        if (best !== this.hover) { this.hover = best; this.draw() }
        if (best) { tip.classList.remove('hidden'); tip.style.left = Math.min(mx + 14, r.width - 270) + 'px'; tip.style.top = my + 14 + 'px'; tip.innerHTML = `${badge(best.d.modality)}${best.kind === 'visual' ? ' <span class="text-fuchsia-300 text-[10px]">visual vector</span>' : ''}<div class="text-white font-semibold mt-1">${esc(best.d.title)}</div><div class="text-slate-400 text-[11px] mt-1">${esc(MRAG.serialize(best.d).slice(0, 140))}…</div>` }
        else tip.classList.add('hidden')
      })
      cv.addEventListener('mouseleave', () => { tip.classList.add('hidden'); this.hover = null; this.draw() })
      cv.addEventListener('click', () => this.hover && openDoc(this.hover.d))
      window.addEventListener('resize', () => !$('#tab-space').classList.contains('hidden') && this.draw())
      $('#space-vis').addEventListener('change', () => this.draw()); $('#space-labels').addEventListener('change', () => this.draw())
      $('#space-form').addEventListener('submit', (e) => { e.preventDefault(); const v = $('#space-input').value.trim(); if (v) this.project(v) })
    }
  }

  // ───────────── CORPUS ─────────────
  const loadCustom = () => { try { return JSON.parse(localStorage.getItem('mmrag_custom') || '[]') } catch { return [] } }
  const saveCustom = (a) => localStorage.setItem('mmrag_custom', JSON.stringify(a))
  let corpusFilter = 'all'
  $('#corpus-filter').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; corpusFilter = b.dataset.v; $$('#corpus-filter button').forEach((x) => x.classList.toggle('on', x === b)); renderCorpus() })
  function renderCorpus() {
    const custom = new Set(loadCustom().map((d) => d.id))
    $('#corpus-grid').innerHTML = Index.docs.filter((d) => corpusFilter === 'all' || d.modality === corpusFilter).map((d) => {
      let prev = ''
      if (d.modality === 'image') prev = `<img src="${d.dataURL || d.src}" loading="lazy" alt="${esc(d.title)}"/>`
      const txt = d.modality === 'text' ? d.text : d.modality === 'image' ? d.caption : d.modality === 'table' ? `${d.rows.length} rows × ${d.columns.length} columns — ${d.columns.join(', ')}` : d.segments.map((s) => `${s.speaker}: “${s.text}”`).join(' ')
      return `<article class="card corpus-card cursor-pointer hover:border-violet-400/30 transition fade-in" data-id="${d.id}">${prev}<div class="p-4"><div class="flex items-center gap-2 mb-2">${badge(d.modality)}${custom.has(d.id) ? '<span class="badge m-audio">custom</span><button class="del-doc ml-auto text-slate-500 hover:text-rose-400" data-del="' + d.id + '"><i class="fa-solid fa-trash"></i></button>' : `<span class="ml-auto font-mono text-[10px] text-slate-600">${d.id}</span>`}</div><div class="font-semibold text-white">${esc(d.title)}</div><p class="text-[12.5px] text-slate-400 mt-1.5 line-clamp-3">${esc(txt.slice(0, 220))}</p></div></article>`
    }).join('')
    $$('#corpus-grid [data-id]').forEach((c) => c.addEventListener('click', (e) => { if (e.target.closest('[data-del]')) return; openDoc(Index.byId[c.dataset.id]) }))
    $$('[data-del]').forEach((b) => b.addEventListener('click', async () => { saveCustom(loadCustom().filter((d) => d.id !== b.dataset.del)); await buildIndex(); Space.reset(); renderCorpus(); toast('Document removed & index rebuilt') }))
  }
  $('#add-doc-btn').addEventListener('click', () => {
    $('#modal-body').innerHTML = `
      <div class="flex items-center justify-between mb-4"><h3 class="text-xl font-bold text-white">Add a document to the knowledge base</h3><button id="modal-close" class="btn-ghost !px-3 !py-2"><i class="fa-solid fa-xmark"></i></button></div>
      <div class="mb-4 p-3 rounded-lg bg-white/[.03] border border-white/5 text-[11px] text-slate-400 leading-relaxed">
        <i class="fa-solid fa-shield-halved text-emerald-400 mr-1.5"></i><strong>Client-side Privacy:</strong> Documents are stored in your browser's local storage and indexed into the in-memory retrieval engine. No files are persisted to external cloud databases.
      </div>
      <label class="field-label">Modality</label>
      <div class="seg !grid-cols-4 mb-4" id="nd-type"><button data-v="text" class="on">Text</button><button data-v="image">Image</button><button data-v="table">Table</button><button data-v="audio">Audio</button></div>
      <label class="field-label">Title</label><input id="nd-title" maxlength="120" class="input mb-4" placeholder="e.g. Voyager Golden Record"/>
      <div id="nd-image-row" class="hidden mb-4"><label class="field-label">Image file (max 5MB)</label><input id="nd-file" type="file" accept="image/*" class="text-sm text-slate-400"/><img id="nd-prev" class="hidden mt-3 max-h-40 rounded-lg"/></div>
      <label class="field-label" id="nd-content-label">Content</label>
      <textarea id="nd-content" rows="6" maxlength="50000" class="input font-mono text-[12.5px]" placeholder="Paste a passage…"></textarea>
      <p id="nd-hint" class="text-[11px] text-slate-500 mt-2"></p>
      <div class="flex justify-end gap-2 mt-5"><button id="nd-cancel" class="btn-ghost">Cancel</button><button id="nd-save" class="btn-primary"><i class="fa-solid fa-plus"></i>Index document</button></div>`
    openModal(); $('#modal-close').onclick = closeModal; $('#nd-cancel').onclick = closeModal
    let type = 'text', imgData = null
    const hints = {
      text: ['Content', 'Paste a passage…', 'Plain text. It will be BM25-indexed and embedded.'],
      image: ['Caption (optional — auto-generated if empty)', 'Describe the image…', 'If the vision LLM is available the caption and concept tags are generated automatically; otherwise colour features + your caption are used.'],
      table: ['CSV (first row = header)', 'Mission,Year,Target\nVoyager 1,1977,Interstellar', 'Rows are serialized as "column: value" pairs for retrieval and used for exact-value table QA.'],
      audio: ['Transcript (one line per segment: Speaker: text)', 'Commentator: Liftoff!\nFlight: Roll program.', 'Each line becomes a timestamped segment.']
    }
    const setType = (t) => { type = t; $$('#nd-type button').forEach((b) => b.classList.toggle('on', b.dataset.v === t)); $('#nd-image-row').classList.toggle('hidden', t !== 'image'); const [l, p, h] = hints[t]; $('#nd-content-label').textContent = l; $('#nd-content').placeholder = p; $('#nd-hint').textContent = h }
    setType('text')
    $('#nd-type').addEventListener('click', (e) => { const b = e.target.closest('button'); b && setType(b.dataset.v) })
    $('#nd-file').addEventListener('change', async (e) => {
      const f = e.target.files[0]; if (!f) return
      if (f.size > 5 * 1024 * 1024) return toast('Image exceeds maximum allowed size of 5MB')
      const r = await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(f) })
      imgData = await MRAG.imageToDataURL(r, 640)
      $('#nd-prev').src = imgData; $('#nd-prev').classList.remove('hidden')
      if (!$('#nd-title').value) $('#nd-title').value = f.name.replace(/\.[a-z]+$/i, '').slice(0, 80)
    })
    $('#nd-save').onclick = async () => {
      const title = $('#nd-title').value.trim(), content = $('#nd-content').value.trim()
      if (!title) return toast('Title is required')
      if (Index.docs.some((d) => d.title.toLowerCase() === title.toLowerCase())) {
        return toast('A document with this title already exists in the knowledge base.')
      }
      const id = 'u_' + Date.now().toString(36); let doc
      try {
        if (type === 'text') {
          if (!content) return toast('Content is required')
          doc = { id, modality: 'text', title, text: content, source: 'User upload' }
        }
        if (type === 'table') {
          const lines = content.split(/\n/).filter(Boolean).map((l) => l.split(',').map((c) => c.trim()))
          if (lines.length < 2) return toast('Table requires a header row + at least 1 data row')
          doc = { id, modality: 'table', title, columns: lines[0], rows: lines.slice(1).map((r) => r.map((c) => (c !== '' && !isNaN(+c) ? +c : c))), caption: `${title}: table with columns ${lines[0].join(', ')}.`, source: 'User upload' }
        }
        if (type === 'audio') {
          const segs = content.split(/\n/).filter(Boolean).map((l, i) => { const m = l.match(/^([^:]{1,40}):\s*(.+)$/); return { t: i * 8, speaker: m ? m[1].trim() : 'Speaker', text: m ? m[2] : l } })
          if (!segs.length) return toast('Transcript is required')
          doc = { id, modality: 'audio', title, segments: segs, duration: segs.length * 8, source: 'User upload' }
        }
        if (type === 'image') {
          if (!imgData) return toast('Please select an image file')
          $('#nd-save').disabled = true; $('#nd-save').innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-1"></i>Analysing…'
          const a = await analyzeImage(imgData, title)
          const caption = content || a.caption
          tokens(caption).slice(0, 10).forEach((t) => (a.concepts[t] = a.concepts[t] || 0.7))
          doc = { id, modality: 'image', title, dataURL: imgData, caption, concepts: a.concepts, source: `User upload (${a.via})` }
        }
        const arr = loadCustom(); arr.push(doc); saveCustom(arr)
      } catch (e) {
        $('#nd-save').disabled = false; $('#nd-save').innerHTML = '<i class="fa-solid fa-plus"></i>Index document'
        return toast('Could not save document: ' + e.message)
      }
      closeModal(); await buildIndex(); Space.reset(); renderCorpus(); toast(`<i class="fa-solid fa-check text-emerald-300 mr-2"></i>Indexed <b>${esc(title)}</b> — it is now retrievable.`)
    }
  })

  // ───────────── METHOD ─────────────
  $('#method-body').innerHTML = marked.parse(`
### 1 · Research questions
- **RQ1 — Representation.** Is it better to *verbalise* non-text media (captions, serialized tables, ASR transcripts) into a single text space, or to keep a **joint visual-semantic** space alongside?
- **RQ2 — Retrieval.** How do sparse (BM25), dense (embedding) and **hybrid** retrievers compare when the corpus mixes modalities?
- **RQ3 — Fusion.** Which fusion strategy — **early** (one unified index), **late score** fusion, **Reciprocal Rank Fusion**, or **intent-routed** RRF — best merges per-modality ranked lists?
- **RQ4 — Grounded generation.** Does better cross-modal evidence translate into answers that are more faithful and better attributed?

### 2 · Pipeline
<div class="formula">query (text | image | voice) → encode → { BM25, dense, visual } × { text, image, table, audio } → fuse → (MMR) → top-k evidence → generator (LLM w/ citations | extractive) → attribution check</div>

### 3 · Independent variables (study conditions)
| ID | Representation | Retriever | Fusion | Rerank |
|---|---|---|---|---|
${PRESETS.map((p) => `| ${p.id} | ${p.representation} | ${p.retriever} | ${p.fusion} | ${p.mmr ? 'MMR' : '—'} |`).join('\n')}

- **Text-only** indexes only passages (classic RAG baseline). **Caption** adds verbalised images, serialized tables and transcripts. **Joint** additionally scores images with a *visual* vector — a weighted sum of concept-prototype embeddings — emulating a CLIP-style shared space.
- **Embeddings:** \`text-embedding-3-small\` (256-d, via API) or an offline hashed semantic embedder (384-d, unigrams + concept synonyms + char 4-grams).

### 4 · Fusion formulas
<div class="formula">Early:  s(d) = α·norm(BM25) + (1-α)·norm(cos(q, v_text(d) ⊕ v_vis(d)))</div>
<div class="formula">Late:   s(d) = Σ_c w_c · minmax_c,m(s_c(d)) + 0.8·minmax(cos_global)</div>
<div class="formula">RRF:    s(d) = Σ_lists w_c / (60 + rank_list(d))</div>
<div class="formula">Routed: s(d) = Σ_lists 4·P(m(d) | q) · w_c / (60 + rank_list(d))      — P from a lightweight intent router</div>
<div class="formula">MMR:    argmax_d  λ·s(d) − (1−λ)·max_{d'∈S} [cos(d, d') + 0.08·𝟙(m(d)=m(d'))]</div>

### 5 · Metrics
- **Retrieval:** Recall@k, graded **nDCG@k** (gain 2^rel−1), **MRR**, Hit@k (any grade-2 item), **Modal Coverage** = |modalities of relevant items retrieved| / |modalities of relevant items|.
- **Knowledge-base grounding:** **Citation coverage** (share of sentences carrying ≥1 knowledge-base citation), **KB Faithfulness** (mean lexical support of each sentence by its cited retrieved evidence passages), **Citation validity** (proportion of citations pointing to genuine retrieved evidence [1..k]), **Evidence utilisation** (fraction of retrieved items cited in the answer). When no external knowledge-base citations are needed or applicable (e.g. pure visual-description queries answered directly from an uploaded image), KB citation metrics report **N/A** rather than misleading zero scores.
- **Visual grounding:** Uploaded query images are supplied directly to multimodal vision models. Visual observations are separated from external knowledge-base facts. For mixed-source answers, visual claims are attributed to the uploaded image and knowledge-base claims are cited against retrieved documents.
- **Efficiency:** end-to-end retrieval latency per query in the browser.

### 6 · Dataset
${CORPUS.length} documents in a space-exploration domain (${['text', 'image', 'table', 'audio'].map((m) => `${CORPUS.filter((d) => d.modality === m).length} ${m}`).join(', ')}) and ${BENCH.length} queries with graded relevance (2 = answers it, 1 = related), stratified by intent: ${['text', 'image', 'table', 'audio'].map((m) => `${BENCH.filter((b) => b.intent === m).length} ${m}`).join(', ')}. Images are NASA / ESA public-domain photographs; audio items are transcribed historical excerpts.

### 7 · Threats to validity
- Small, curated benchmark — results indicate trends, not statistically-significant rankings.
- Visual vectors are concept-based rather than learned pixel encoders; the uploaded-image path uses a vision LLM when available, else colour features.
- Lexical faithfulness is a proxy; an NLI/LLM-judge would be stricter. The extractive generator is used in the benchmark so that generation metrics are deterministic and comparable across configurations.
`)

  // ───────────── boot ─────────────
  ;(async () => {
    await Emb.init(); syncCfgUI()
    await checkHealth()
    await buildIndex()
    $('#query-input').value = BENCH[0].q
    $('#compare-input').value = BENCH[3].q
  })()
})()
