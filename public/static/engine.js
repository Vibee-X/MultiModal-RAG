/* ==========================================================================
   MM-RAG Engine — cross-modal retrieval, fusion, reranking, grounded generation
   and evaluation. Runs in the browser; uses /api/embed and /api/generate when
   available and falls back to local models otherwise.
   ========================================================================== */
(function () {
  const STOP = new Set('a an the of to in on at for from by with and or is are was were be been being it its this that these those as what which who whom when where how why does do did can could should would will shall may might me my show tell about into than then there their they them you your i we our us has have had not no yes also any all some'.split(' '))

  // ---------- text utils ----------
  const stem = (w) => {
    if (w.length > 5 && w.endsWith('ing')) return w.slice(0, -3)
    if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y'
    if (w.length > 4 && w.endsWith('ed')) return w.slice(0, -2)
    if (w.length > 4 && w.endsWith('es') && !w.endsWith('ses')) return w.slice(0, -2)
    if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss') && !w.endsWith('us')) return w.slice(0, -1)
    return w
  }
  const rawTokens = (s) => (s || '').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').match(/[a-z0-9]+(?:\.[0-9]+)?/g) || []
  const tokens = (s) => rawTokens(s).filter((w) => !STOP.has(w) && w.length > 1).map(stem)

  // synonym / concept lexicon (used by local embedder + joint visual space fallback)
  const SYN = {
    lunar: 'moon', moonwalk: 'moon', spaceman: 'astronaut', astronaut: 'astronaut', cosmonaut: 'astronaut', suit: 'spacesuit',
    hurricane: 'storm', cyclone: 'storm', vortex: 'storm', anticyclone: 'storm', anticyclonic: 'storm', spot: 'storm',
    globe: 'earth', world: 'earth', whole: 'globe', planetary: 'planet', heart: 'heart', shap: 'heart',
    born: 'starformation', birth: 'starformation', nursery: 'starformation', forming: 'starformation', format: 'starformation',
    pillar: 'columns', column: 'columns', tower: 'columns', golden: 'gold', hexagonal: 'hexagon', segment: 'segments', honeycomb: 'honeycomb',
    solar: 'sun', star: 'stars', flare: 'flare', eruption: 'eruption', station: 'station', iss: 'station', panel: 'solarpanels', array: 'solarpanels',
    rover: 'rover', robot: 'robot', selfie: 'selfie', ring: 'rings', ringed: 'rings', icy: 'ice', sea: 'ocean', ocean: 'ocean',
    picture: 'photo', image: 'photo', photograph: 'photo', look: 'photo', seen: 'photo', view: 'photo',
    telescope: 'telescope', webb: 'telescope', jwst: 'telescope', hubble: 'telescope', mirror: 'mirror', nebula: 'nebula', gas: 'gas', dust: 'dust',
    jupiter: 'jupiter', saturn: 'saturn', mars: 'mars', martian: 'mars', pluto: 'pluto', sun: 'sun', earth: 'earth', moon: 'moon'
  }
  const canon = (t) => SYN[t] || t

  // ---------- vectors ----------
  const dot = (a, b) => {
    if (!a || !b || !a.length || a.length !== b.length) return 0
    let s = 0
    for (let i = 0; i < a.length; i++) s += a[i] * b[i]
    return Number.isFinite(s) ? s : 0
  }
  const norm = (a) => {
    if (!a || !a.length) return []
    const d = dot(a, a)
    const n = Math.sqrt(d) || 1
    return a.map((x) => (Number.isFinite(x) ? x / n : 0))
  }
  const add = (a, b, w = 1) => {
    if (!a || !b || !a.length || a.length !== b.length) return a || b || []
    return a.map((x, i) => x + w * (b[i] ?? 0))
  }
  const fnv = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) } return h >>> 0 }

  // Local "hashed semantic" embedder (offline fallback): unigrams + canonical concepts + char 4-grams
  const LDIM = 384
  function localEmbed(text) {
    const v = new Array(LDIM).fill(0)
    const put = (f, w) => { const h = fnv(f); v[h % LDIM] += (h & 0x80000000 ? -1 : 1) * w }
    for (const t of tokens(text)) {
      put('w:' + t, 1.0); const c = canon(t); if (c !== t) put('w:' + c, 0.9)
      const p = `__${t}__`; for (let i = 0; i + 4 <= p.length; i++) put('g:' + p.slice(i, i + 4), 0.25)
    }
    return norm(v)
  }

  // ---------- document serialization (modality -> text) ----------
  function serialize(d) {
    if (d.modality === 'text') return `${d.title}. ${d.text}`
    if (d.modality === 'image') return `Image: ${d.title}. ${d.caption}`
    if (d.modality === 'table') return `Table: ${d.title}. ${d.caption} Columns: ${d.columns.join(', ')}. ` + d.rows.map((r) => r.map((c, i) => `${d.columns[i]}: ${c}`).join('; ')).join('. ')
    if (d.modality === 'audio') return `Audio transcript: ${d.title}. ` + d.segments.map((s) => `${s.speaker}: ${s.text}`).join(' ')
    return d.title
  }
  function evidenceText(d) {
    if (d.modality === 'text') return d.text
    if (d.modality === 'image') return `Image description: ${d.caption} Visual concepts: ${Object.keys(d.concepts || {}).join(', ')}. Credit: ${d.source}.`
    if (d.modality === 'table') return `${d.caption}\n| ${d.columns.join(' | ')} |\n` + d.rows.map((r) => `| ${r.join(' | ')} |`).join('\n')
    if (d.modality === 'audio') return d.segments.map((s) => `[${fmtT(s.t)}] ${s.speaker}: "${s.text}"`).join('\n')
    return ''
  }
  const fmtT = (t) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(Math.floor(t % 60)).padStart(2, '0')}`

  // ---------- BM25 ----------
  class BM25 {
    constructor(docs, k1 = 1.2, b = 0.75) {
      this.k1 = k1; this.b = b; this.docs = docs.map((d) => ({ id: d.id, tf: {}, len: 0 }))
      this.df = {}
      docs.forEach((d, i) => {
        const ts = tokens(d.__text); const e = this.docs[i]; e.len = ts.length
        ts.forEach((t) => (e.tf[t] = (e.tf[t] || 0) + 1))
        Object.keys(e.tf).forEach((t) => (this.df[t] = (this.df[t] || 0) + 1))
      })
      this.N = docs.length; this.avg = this.docs.reduce((s, d) => s + d.len, 0) / Math.max(1, this.N)
    }
    score(q) {
      const qt = [...new Set(tokens(q))]; const out = {}
      for (const d of this.docs) {
        let s = 0
        for (const t of qt) {
          const f = d.tf[t]; if (!f) continue
          const idf = Math.log(1 + (this.N - this.df[t] + 0.5) / (this.df[t] + 0.5))
          s += idf * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + this.b * d.len / this.avg))
        }
        out[d.id] = s
      }
      return out
    }
  }

  // ---------- Embedding backends ----------
  const Emb = {
    backend: 'local', // 'api' | 'local'
    apiOk: false, model: 'local-hash-384', cache: {},
    async init() {
      try {
        const parsed = JSON.parse(localStorage.getItem('mmrag_emb_v2') || '{}')
        this.cache = {}
        for (const [k, v] of Object.entries(parsed)) {
          if (Array.isArray(v) && v.length === 256) this.cache[k] = v
        }
      } catch { this.cache = {} }
    },
    save() { try { localStorage.setItem('mmrag_emb_v2', JSON.stringify(this.cache)) } catch { } },
    async api(texts) {
      const need = texts.filter((t) => !this.cache[t] || !Array.isArray(this.cache[t]) || this.cache[t].length !== 256)
      for (let i = 0; i < need.length; i += 128) {
        const r = await fetch('/api/embed', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ texts: need.slice(i, i + 128), dimensions: 256 }) })
        if (!r.ok) throw new Error('embed api failed')
        const j = await r.json(); need.slice(i, i + 128).forEach((t, k) => (this.cache[t] = j.vectors[k].map((x) => +x.toFixed(5))))
        this.model = j.model || 'text-embedding-3-small'
      }
      if (need.length) this.save()
      return texts.map((t) => this.cache[t])
    },
    async embed(texts) {
      if (this.backend === 'api' && this.apiOk) {
        try { return await this.api(texts) } catch (e) { console.warn('API embedding failed, falling back', e); this.apiOk = false }
      }
      return texts.map(localEmbed)
    },
    name() { return this.backend === 'api' && this.apiOk ? this.model : 'local-hash-384' }
  }

  // ---------- Intent router (query -> modality prior) ----------
  function routeIntent(q = '') {
    const s = String(q || '').toLowerCase()
    const w = { text: 1, image: 0.6, table: 0.6, audio: 0.6 }
    if (/\b(show|photo|picture|image|look(s|ed)? like|seen|view of|what does .* look|visual|color|colour)\b/.test(s)) w.image += 1.6
    if (/\b(say|said|says|quote|heard|hear|commentary|announce|audio|broadcast|call(ed)?|words|spoken|mission control)\b/.test(s)) w.audio += 1.6
    if (/\b(which|most|least|largest|smallest|biggest|how many|how large|compare|compared|list|still active|active|number of|highest|fewest|launch(ed)? year|diameter|mass)\b/.test(s)) w.table += 1.3
    if (/\b(why|explain|how did|what is|history|when)\b/.test(s)) w.text += 0.6
    const z = Object.values(w).reduce((a, b) => a + b, 0)
    const p = {}; for (const k in w) p[k] = w[k] / z
    const top = Object.entries(p).sort((a, b) => b[1] - a[1])[0][0]
    return { weights: p, top }
  }

  // ---------- Visual query intent & retrieval relevance classifiers ----------
  function isVisualDescriptionQuery(q = '', hasImage = false) {
    if (!hasImage) return false
    const s = String(q || '').trim().toLowerCase()
    if (!s) return true // empty text with query image is pure visual query

    // Explicit knowledge-seeking signals requiring external documentation / facts
    const knowledgeSeeking = /\b(specification|specifications|specs|technical|manual|document|documents|database|registry|history|when was|when did|who built|who designed|compare|comparison|versus|vs|where does .* live|habitat|cost|price|budget|weight|mass|diameter|dimensions|radius|orbit|speed|article|paper|find more|more information)\b/i
    if (knowledgeSeeking.test(s)) return false

    // Direct visual description patterns
    const visualPatterns = [
      /\bwhat('s| is| are| can you see| do you see)? in this (image|picture|photo|photograph|scene)\b/i,
      /\bdescribe (this|the) (picture|image|photo|photograph|scene)\b/i,
      /\bwhat (objects|things|vehicle|car|suv|animal|person|colors?|colours?) (can you see|do you see|are (in|there)|is this)\b/i,
      /\bwhat (colour|color) is (the|this)\b/i,
      /\bwhat is happening in this (scene|image|picture|photo)\b/i,
      /\bwhat does this (look like|show|depict)\b/i,
      /\btell me about (this|what is in this) (image|picture|photo)\b/i,
      /\bidentify (the|all) (objects|features|elements)\b/i,
      /\bwho is in this (photo|picture|image)\b/i,
      /^what('s| is) (this|that)\??$/i
    ]

    return visualPatterns.some((re) => re.test(s))
  }

  function isEvidenceRelevant(h, query = {}, isVisualQuery = false) {
    if (!h || !h.doc) return false
    const d = h.doc
    const qText = String(query.text || '').toLowerCase()
    const qImgText = String(query.imageText || '').toLowerCase()

    const stop = new Set([
      'what', 'whats', "what's", 'is', 'are', 'in', 'this', 'that', 'the', 'a', 'an', 'of', 'to', 'and', 'or',
      'on', 'at', 'for', 'from', 'by', 'with', 'about', 'picture', 'image', 'photo', 'photograph',
      'describe', 'description', 'show', 'tell', 'me', 'can', 'you', 'see', 'look', 'looks', 'scene',
      'objects', 'object', 'happening', 'there', 'here', 'please', 'give', 'find', 'document', 'documents',
      // Colors and generic visual descriptors that must NOT trigger false KB relevance
      'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'black', 'white', 'grey', 'gray', 'brown', 'gold',
      'color', 'colour', 'colors', 'colours', 'dark', 'bright', 'light', 'view', 'surface', 'background',
      // Common scene / environment words that appear in many image captions but do NOT indicate topical relevance
      // between the uploaded image subject and a KB document subject (e.g. a beach photo caption saying "ocean"
      // should not match a NASA "Blue Marble" document just because both mention "ocean")
      'ocean', 'sky', 'cloud', 'clouds', 'water', 'sand', 'tree', 'trees', 'rock', 'rocks', 'ground',
      'grass', 'mountain', 'hill', 'road', 'street', 'building', 'house', 'field', 'horizon', 'shore',
      'lake', 'river', 'forest', 'landscape', 'outdoor', 'indoor', 'day', 'night', 'morning', 'evening',
      'sunny', 'clear', 'large', 'small', 'big', 'tall', 'long', 'wide', 'round', 'flat', 'front', 'side',
      'part', 'area', 'place', 'near', 'under', 'over', 'above', 'below', 'behind', 'next', 'between',
      'parked', 'standing', 'sitting', 'moving', 'visible', 'appears', 'seen', 'shown', 'located', 'surrounded'
    ])

    const qTokens = tokens(qText).filter((t) => !stop.has(t) && t.length > 2)
    const imgTokens = tokens(qImgText).filter((t) => !stop.has(t) && t.length > 2)
    const dTokens = new Set(tokens(evidenceText(d) + ' ' + (d.title || '')).map(canon))

    const qHits = qTokens.filter((t) => dTokens.has(canon(t))).length
    const imgHits = imgTokens.filter((t) => dTokens.has(canon(t))).length

    const denseSim = h.dense != null ? h.dense : 0
    const visSim = h.visual != null ? h.visual : 0
    const maxSim = Math.max(denseSim, visSim)

    if (isVisualQuery) {
      // Pure visual query:
      // Direct visual questions (e.g. "What's in this image?") ask about the uploaded image itself.
      // Unrelated corpus docs must NEVER be marked relevant based on generic color or visual similarities.
      // A KB document is only relevant if there are explicit substantive topic tokens in the query text that match,
      // or specific non-color image concept matches with STRONG topical alignment — not just
      // incidental scene-word overlap (e.g. "ocean" in a beach photo matching "ocean" in a NASA image).
      if (qTokens.length > 0 && qHits >= 1) return true
      // Require at least 3 substantive non-stop-word image token hits AND >= 30% overlap ratio
      // with the evidence document, plus high semantic similarity to avoid false matches from
      // incidental generic vocabulary overlap.
      const imgHitRatio = imgTokens.length > 0 ? imgHits / imgTokens.length : 0
      if (imgTokens.length > 0 && imgHits >= 3 && imgHitRatio >= 0.3 && maxSim >= 0.5) return true
      return false
    } else {
      // Knowledge-seeking or standard queries:
      if (qTokens.length > 0 && qHits >= 1) return true
      if (qTokens.length === 0 && imgHits >= 1) return true
      if (maxSim >= 0.35) return true
      if (h.bm25 != null && h.bm25 > 0.5) return true
      if (h.score != null && h.score > 0.04) return true
      return false
    }
  }

  // ---------- Index ----------
  const Index = {
    docs: [], byId: {}, bm25: null, vec: {}, vis: {}, conceptVec: {}, dim: 0, backend: '', built: false, buildMs: 0,
    async build(corpus) {
      const t0 = performance.now()
      this.docs = corpus.map((d) => ({ ...d, __text: serialize(d) }))
      this.byId = Object.fromEntries(this.docs.map((d) => [d.id, d]))
      this.bm25 = new BM25(this.docs)
      // Reset vector stores on rebuild to prevent stale or cross-backend mixing
      this.vec = {}
      this.vis = {}
      this.conceptVec = {}

      // dense vectors over serialized docs
      const vs = await Emb.embed(this.docs.map((d) => d.__text))
      this.dim = vs[0]?.length || 0
      this.backend = Emb.name()
      this.docs.forEach((d, i) => (this.vec[d.id] = vs[i]))
      // joint visual-semantic space: image = weighted sum of concept prototype embeddings
      const concepts = [...new Set(this.docs.filter((d) => d.modality === 'image').flatMap((d) => Object.keys(d.concepts || {})))]
      const cvs = await Emb.embed(concepts.map((c) => `a photo showing ${c.replace(/(solar)(panels)/, '$1 $2').replace('gasgiant', 'gas giant').replace('starformation', 'star formation').replace('dwarfplanet', 'dwarf planet').replace('deepspace', 'deep space').replace('cleanroom', 'clean room')}`))
      concepts.forEach((c, i) => (this.conceptVec[c] = cvs[i]))
      for (const d of this.docs) if (d.modality === 'image') {
        let v = new Array(cvs[0]?.length || this.dim || LDIM).fill(0)
        for (const [c, w] of Object.entries(d.concepts || {})) v = add(v, this.conceptVec[c], w)
        this.vis[d.id] = norm(v)
      }
      this.buildMs = performance.now() - t0; this.built = true
    },
    stats() {
      const m = {}; this.docs.forEach((d) => (m[d.modality] = (m[d.modality] || 0) + 1)); return m
    }
  }

  // ---------- helpers ----------
  const rankList = (scores, ids) => ids.map((id) => ({ id, s: scores[id] ?? 0 })).sort((a, b) => b.s - a.s)
  const minmax = (list) => {
    if (!list.length) return list
    const mx = Math.max(...list.map((x) => x.s)), mn = Math.min(...list.map((x) => x.s))
    return list.map((x) => ({ ...x, n: mx - mn > 1e-9 ? (x.s - mn) / (mx - mn) : (mx > 0 ? 1 : 0) }))
  }

  /* --------------------------------------------------------------------------
     retrieve(query, cfg)
     cfg.representation: 'textonly' | 'caption' | 'joint'
     cfg.retriever:      'bm25' | 'dense' | 'hybrid'
     cfg.fusion:         'early' | 'late' | 'rrf' | 'routed'
     cfg.k, cfg.mmr (bool), cfg.lambda, cfg.alpha (bm25 weight in hybrid), cfg.modalities (Array)
     -------------------------------------------------------------------------- */
  async function retrieve(query, cfg, opts = {}) {
    const T = {}; let t = performance.now()
    const mods = cfg.representation === 'textonly' ? ['text'] : (cfg.modalities || ['text', 'image', 'table', 'audio'])
    const pool = Index.docs.filter((d) => mods.includes(d.modality))
    const ids = pool.map((d) => d.id)
    const useB = cfg.retriever !== 'dense', useD = cfg.retriever !== 'bm25'
    const useV = cfg.representation === 'joint' && mods.includes('image')

    // 1. Encode query
    const qText = query.text || ''
    let qv = opts.qv || (qText ? (await Emb.embed([qText]))[0] : null)
    if (query.imageVec) {
      if (qv && Array.isArray(query.imageVec) && query.imageVec.length === qv.length) {
        qv = norm(add(qv, query.imageVec, 1.2))
      } else if (!qv && Array.isArray(query.imageVec) && query.imageVec.length > 0) {
        qv = query.imageVec
      } else if (qv && Array.isArray(query.imageVec)) {
        console.warn(`Query image vector dimension (${query.imageVec.length}) does not match text query vector dimension (${qv.length}). Skipping image vector mixing.`)
      }
    }
    if (qv && Index.dim && qv.length !== Index.dim) {
      console.warn(`Query vector dimension (${qv.length}) does not match index dimension (${Index.dim}). Skipping dense comparison to prevent vector corruption.`)
      qv = null
    }
    T.encode = performance.now() - t; t = performance.now()

    // 2. Channel raw scores
    const ch = {}
    if (useB) ch.bm25 = Index.bm25 ? Index.bm25.score(qText + ' ' + (query.imageText || '')) : {}
    if (useD && qv) { ch.dense = {}; for (const id of ids) ch.dense[id] = dot(qv, Index.vec[id] || []) }
    if (useV && qv) { ch.visual = {}; for (const id of ids) if (Index.vis[id]) ch.visual[id] = dot(qv, Index.vis[id]) }
    T.retrieve = performance.now() - t; t = performance.now()

    // 3. Query intent distribution
    const intent = routeIntent(qText)
    if (query.imageVec) {
      intent.weights.image = (intent.weights.image || 0) + 0.35
      const z = Object.values(intent.weights).reduce((a, b) => a + b, 0)
      for (const m in intent.weights) intent.weights[m] /= z
      intent.top = Object.entries(intent.weights).sort((a, b) => b[1] - a[1])[0][0]
    }

    const fused = {}
    const prov = {}
    const note = (id, k, v) => ((prov[id] = prov[id] || {})[k] = v)
    const alpha = cfg.alpha != null ? cfg.alpha : 0.35
    const wBM25 = cfg.retriever === 'hybrid' ? alpha : (cfg.retriever === 'bm25' ? 1.0 : 0.0)
    const wDense = cfg.retriever === 'hybrid' ? (1 - alpha) : (cfg.retriever === 'dense' ? 1.0 : 0.0)

    // Pre-record channel ranks for provenance
    if (ch.bm25) {
      rankList(ch.bm25, ids).forEach((x, r) => { if (x.s > 0) note(x.id, 'bm25', r + 1) })
    }
    if (ch.dense) {
      rankList(ch.dense, ids).forEach((x, r) => note(x.id, 'dense', r + 1))
    }
    if (ch.visual) {
      rankList(ch.visual, ids).forEach((x, r) => { if (Index.vis[x.id]) note(x.id, 'visual', r + 1) })
    }

    // 4. Fusion strategies
    if (cfg.fusion === 'early') {
      // Early representation fusion: unified dense representation where joint space combines text and visual vectors
      const earlyScores = {}
      if (useD && qv) {
        for (const id of ids) {
          if (useV && Index.vis[id]) {
            // Joint representation: unified vector = norm(text_vec + visual_vec)
            const unified = norm(add(Index.vec[id], Index.vis[id]))
            earlyScores[id] = dot(qv, unified)
          } else {
            earlyScores[id] = ch.dense[id] || 0
          }
        }
      }

      const normBM25 = ch.bm25 ? minmax(rankList(ch.bm25, ids)) : []
      const normDense = Object.keys(earlyScores).length ? minmax(rankList(earlyScores, ids)) : []

      const bm25Map = Object.fromEntries(normBM25.map((x) => [x.id, x.n]))
      const denseMap = Object.fromEntries(normDense.map((x) => [x.id, x.n]))

      for (const id of ids) {
        fused[id] = wBM25 * (bm25Map[id] || 0) + wDense * (denseMap[id] || 0)
      }
    } else if (cfg.fusion === 'late') {
      // Late score fusion: min-max normalizes scores across the candidate set and computes weighted linear sum
      const normBM25 = ch.bm25 ? minmax(rankList(ch.bm25, ids)) : []
      const normDense = ch.dense ? minmax(rankList(ch.dense, ids)) : []
      const normVis = ch.visual ? minmax(rankList(ch.visual, ids)) : []

      const bm25Map = Object.fromEntries(normBM25.map((x) => [x.id, x.n]))
      const denseMap = Object.fromEntries(normDense.map((x) => [x.id, x.n]))
      const visMap = Object.fromEntries(normVis.map((x) => [x.id, x.n]))

      for (const id of ids) {
        let denseScore = denseMap[id] || 0
        if (useV && Index.vis[id]) {
          denseScore = 0.5 * denseScore + 0.5 * (visMap[id] || 0)
        }
        fused[id] = wBM25 * (bm25Map[id] || 0) + wDense * denseScore
      }
    } else if (cfg.fusion === 'rrf' || cfg.fusion === 'routed') {
      // Reciprocal Rank Fusion: Cormack et al. (SIGIR 2009)
      // RRF(d) = sum_{c} w_c / (60 + r_c(d))
      const kRRF = 60
      const activeChannels = []

      if (useB && ch.bm25) {
        const sorted = rankList(ch.bm25, ids).filter((x) => x.s > 0)
        activeChannels.push({ name: 'bm25', weight: wBM25, ranks: Object.fromEntries(sorted.map((x, r) => [x.id, r + 1])) })
      }
      if (useD && ch.dense) {
        if (useV && ch.visual) {
          // In joint representation, split semantic budget between caption-dense and visual
          const sortedDense = rankList(ch.dense, ids)
          const sortedVis = rankList(ch.visual, ids).filter((x) => Index.vis[x.id])
          activeChannels.push({ name: 'dense', weight: 0.5 * wDense, ranks: Object.fromEntries(sortedDense.map((x, r) => [x.id, r + 1])) })
          activeChannels.push({ name: 'visual', weight: 0.5 * wDense, ranks: Object.fromEntries(sortedVis.map((x, r) => [x.id, r + 1])) })
        } else {
          const sortedDense = rankList(ch.dense, ids)
          activeChannels.push({ name: 'dense', weight: wDense, ranks: Object.fromEntries(sortedDense.map((x, r) => [x.id, r + 1])) })
        }
      }

      for (const id of ids) {
        let rrfScore = 0
        for (const channel of activeChannels) {
          const rank = channel.ranks[id]
          if (rank != null) {
            rrfScore += channel.weight / (kRRF + rank)
          }
        }
        if (cfg.fusion === 'routed') {
          // Intent routing: scale RRF score according to predicted modality prior
          const docMod = Index.byId[id]?.modality || 'text'
          const intentWeight = intent.weights[docMod] != null ? intent.weights[docMod] : 0.25
          const routingMultiplier = 0.5 + 1.5 * intentWeight
          fused[id] = rrfScore * routingMultiplier
        } else {
          fused[id] = rrfScore
        }
      }
    } else {
      // Fallback: raw dense or bm25
      for (const id of ids) {
        fused[id] = (ch.dense ? ch.dense[id] || 0 : 0) + (ch.bm25 ? ch.bm25[id] || 0 : 0)
      }
    }

    let ranked = Object.entries(fused).map(([id, s]) => ({ id, s })).sort((a, b) => b.s - a.s)
    T.fuse = performance.now() - t; t = performance.now()

    // 5. Modality-aware MMR diversity rerank
    const k = cfg.k || 5
    if (cfg.mmr && ranked.length > 1) {
      const lam = cfg.lambda ?? 0.7
      const cand = ranked.slice(0, Math.max(15, k * 3))
      const sel = []
      const mx = cand[0]?.s || 1
      const mn = cand[cand.length - 1]?.s || 0

      while (sel.length < k && cand.length) {
        let best = -Infinity
        let bi = 0
        cand.forEach((c, i) => {
          const red = sel.length
            ? Math.max(...sel.map((s) => {
                const same = Index.byId[c.id]?.modality === Index.byId[s.id]?.modality
                const sim = dot(Index.vec[c.id] || [], Index.vec[s.id] || [])
                return Math.max(0, sim) * (same ? 1.0 : 0.25)
              }))
            : 0
          const relScore = (c.s - mn) / (mx - mn || 1)
          const mmrScore = lam * relScore - (1 - lam) * red
          if (mmrScore > best) {
            best = mmrScore
            bi = i
          }
        })
        sel.push(cand.splice(bi, 1)[0])
      }
      ranked = [...sel, ...cand, ...ranked.slice(Math.max(15, k * 3))]
    }
    T.rerank = performance.now() - t

    const top = ranked.slice(0, k).map((x, i) => ({
      rank: i + 1,
      id: x.id,
      score: x.s,
      doc: Index.byId[x.id],
      prov: prov[x.id] || {},
      dense: ch.dense?.[x.id],
      bm25: ch.bm25?.[x.id],
      visual: ch.visual?.[x.id]
    }))

    return { top, ranked, intent, timings: T, qv }
  }

  // ---------- Extractive grounded generator (offline fallback) ----------
  const NUM_HINTS = {
    moon: ['moons'], diameter: ['diameter'], size: ['diameter', 'mirror'], large: ['diameter', 'mirror'],
    big: ['diameter', 'mirror'], mirror: ['mirror'], distance: ['distance'], far: ['distance'],
    day: ['day'], mass: ['mass'], heavy: ['mass'], launch: ['launch'], old: ['launch']
  }

  function tableAnswer(q, d, cite) {
    if (!d || !d.columns || !d.rows || !d.rows.length) return []
    const qt = tokens(q); const ql = q.toLowerCase(); const out = []
    const colIdx = (names) => d.columns.findIndex((c) => names.some((n) => c.toLowerCase().includes(n)))

    // Entity rows mentioned in query
    const ents = d.rows.filter((r) => { const k = tokens(String(r[0])); return k.length && k.some((x) => qt.includes(x)) })
    let hintCols = []
    for (const t of qt) {
      for (const [h, cols] of Object.entries(NUM_HINTS)) {
        if (t.startsWith(h)) {
          cols.forEach((c) => {
            const i = colIdx([c])
            if (i > 0 && !hintCols.includes(i)) hintCols.push(i)
          })
        }
      }
    }

    const sup = /\b(most|largest|biggest|highest|greatest|farthest|longest|heaviest)\b/.test(ql) ? 1
              : /\b(least|fewest|smallest|lowest|closest|shortest|lightest)\b/.test(ql) ? -1 : 0

    if (sup !== 0 && hintCols.length) {
      const ci = hintCols[0]
      const rows = d.rows.filter((r) => typeof r[ci] === 'number')
      if (rows.length > 0) {
        const sorted = [...rows].sort((a, b) => sup * (b[ci] - a[ci]))
        const best = sorted[0]
        const runnerUp = sorted.length > 1 ? `, followed by ${sorted[1][0]} (${sorted[1][ci]})` : ''
        out.push(`${best[0]} has the ${sup > 0 ? 'highest' : 'lowest'} ${d.columns[ci].toLowerCase()} in the ${d.title.toLowerCase()} at ${best[ci]}${runnerUp} ${cite}.`)
      }
    }

    const statusCol = colIdx(['status'])
    if (statusCol > 0 && /\bactive\b/.test(ql)) {
      const act = d.rows.filter((r) => String(r[statusCol]).toLowerCase() === 'active')
      if (act.length) {
        out.push(`According to the ${d.title.toLowerCase()}, the missions still active are ${act.map((r) => r[0]).join(' and ')} ${cite}.`)
      }
    }

    const res = out.map((s) => ({ s, w: 2.4 }))
    if (ents.length && !out.length && hintCols.length) {
      for (const r of ents.slice(0, 2)) {
        res.push({ s: `${r[0]}: ${hintCols.map((i) => `${d.columns[i].toLowerCase()} ${r[i]}`).join(', ')} ${cite}.`, w: 1.9 })
      }
    } else if (ents.length && !out.length) {
      for (const r of ents.slice(0, 2)) {
        res.push({ s: `${r[0]}: ${d.columns.slice(1).map((c, i) => `${c.toLowerCase()} ${r[i + 1]}`).join(', ')} ${cite}.`, w: 1.0 })
      }
    }
    return res
  }

  function splitSentences(s) {
    return s.split(/(?<=[.!?]["”’)]?(?:\s*\[\d+\])+)\s+(?=[A-Z"“\(])|(?<=[.!?]["”’)]?)\s+(?=[A-Z"“\(])/).map((x) => x.trim()).filter((x) => x.length > 12)
  }

  function extractiveAnswer(q, top) {
    if (!top || !top.length) return 'The retrieved evidence does not contain enough information to answer this question.'
    const qt = new Set(tokens(q).map(canon))
    const qvLocal = localEmbed(q)
    const units = []

    top.forEach((h, i) => {
      const d = h.doc
      if (!d) return
      const c = `[${i + 1}]`
      const prior = 1 / (1 + i * 0.25)
      if (d.modality === 'table') {
        tableAnswer(q, d, c).forEach((x) => units.push({ s: x.s, score: x.w * prior, ref: i + 1, d }))
      } else if (d.modality === 'image') {
        const cap = d.caption || d.title || ''
        const capText = cap ? (cap.charAt(0).toLowerCase() + cap.slice(1).replace(/\.$/, '')) : 'the subject'
        units.push({
          s: `The image "${d.title}" shows ${capText} ${c}.`,
          raw: (d.caption || '') + ' ' + Object.keys(d.concepts || {}).join(' '),
          d,
          ref: i + 1,
          prior
        })
      } else if (d.modality === 'audio') {
        ;(d.segments || []).forEach((sg) => {
          const spk = sg.speaker || 'Speaker'
          const txt = sg.text || ''
          units.push({
            s: `In the recording "${d.title}" at ${fmtT(sg.t || 0)}, ${spk} says: “${txt}” ${c}.`,
            raw: txt + ' ' + (d.title || ''),
            d,
            ref: i + 1,
            prior
          })
        })
      } else {
        splitSentences(d.text || '').forEach((sn) => {
          units.push({
            s: `${sn.replace(/[.!?]$/, '')} ${c}.`,
            raw: sn + ' ' + (d.title || ''),
            d,
            ref: i + 1,
            prior
          })
        })
      }
    })

    for (const u of units) {
      if (u.score == null) {
        const ut = new Set(tokens(u.raw).map(canon))
        let ov = 0
        qt.forEach((t) => ut.has(t) && ov++)
        u.ov = ov
        u.score = (ov / Math.max(1, qt.size)) * 1.4 + dot(qvLocal, localEmbed(u.raw)) + 0.35 * u.prior
      }
    }

    units.sort((a, b) => b.score - a.score)
    const chosen = []
    const seen = new Set()

    for (const u of units) {
      if (chosen.length >= 3) break
      if (chosen.some((c) => dot(localEmbed(c.s), localEmbed(u.s)) > 0.8)) continue
      if (seen.has(u.ref) && chosen.length >= 2) continue
      if (!chosen.length && (u.ov === 0 && dot(qvLocal, localEmbed(u.raw || '')) < 0.22)) continue
      if (chosen.length && (u.score < chosen[0].score * 0.55 || u.ov === 0)) continue
      chosen.push(u)
      seen.add(u.ref)
    }

    if (!chosen.length) return 'The retrieved evidence does not contain enough information to answer this question.'
    return chosen.map((c) => c.s).join(' ')
  }

  // ---------- Grounding / attribution metrics ----------
  function grounding(answer, top = [], options = {}) {
    const hasQueryImage = !!options.hasQueryImage
    const isVisualQuery = !!options.isVisualQuery

    if (!answer || typeof answer !== 'string') {
      return {
        citationCoverage: 0,
        faithfulness: 0,
        utilization: 0,
        citationValidity: 1,
        invalidCitations: [],
        citedDocIds: [],
        evidenceCount: top.length,
        modalities: [],
        sentences: [],
        hallucinationRisk: 1,
        sourceType: 'none',
        sourcesUsed: [],
        imageGroundingStatus: hasQueryImage ? 'Source: Uploaded image — supplied to the vision model (independently verified grounding score unavailable)' : null,
        isImageOnly: hasQueryImage,
        isMixed: false
      }
    }
    const sents = splitSentences(answer.replace(/\n+/g, ' ')).filter((s) => tokens(s.replace(/\[\d+\]/g, '')).length > 2)
    if (!sents.length) {
      return {
        citationCoverage: 0,
        faithfulness: 0,
        utilization: 0,
        citationValidity: 1,
        invalidCitations: [],
        citedDocIds: [],
        evidenceCount: top.length,
        modalities: [],
        sentences: [],
        hallucinationRisk: 1,
        sourceType: 'none',
        sourcesUsed: [],
        imageGroundingStatus: hasQueryImage ? 'Source: Uploaded image — supplied to the vision model (independently verified grounding score unavailable)' : null,
        isImageOnly: hasQueryImage,
        isMixed: false
      }
    }

    const ev = top.map((h) => new Set(tokens(evidenceText(h.doc) + ' ' + (h.doc?.title || '')).map(canon)))
    let citedSents = 0
    let totalSupport = 0
    const usedRefs = new Set()
    const allCitations = []
    const invalidCitations = []
    const per = []

    for (const s of sents) {
      const rawMatches = [...s.matchAll(/\[(\d+)\]/g)].map((m) => +m[1])
      const validRefs = rawMatches.filter((r) => r >= 1 && r <= top.length)
      const badRefs = rawMatches.filter((r) => r < 1 || r > top.length)

      rawMatches.forEach((r) => allCitations.push(r))
      badRefs.forEach((r) => invalidCitations.push(r))

      const st = [...new Set(tokens(s.replace(/\[\d+\]/g, '')).map(canon))]
      const sup = (set) => (set && st.length) ? st.filter((t) => set.has(t)).length / st.length : 0

      let sc = 0
      let sentSource = 'knowledge_base'
      let isVisualSent = false

      if (validRefs.length > 0) {
        citedSents++
        validRefs.forEach((r) => usedRefs.add(r))
        sc = Math.max(...validRefs.map((r) => sup(ev[r - 1])))
        if (badRefs.length > 0) sc *= 0.5 // penalize sentences with hallucinated sources
        sentSource = 'knowledge_base'
      } else if (badRefs.length > 0) {
        // Cited only non-existent references: hallucination
        citedSents++
        sc = 0.0
        sentSource = 'invalid'
      } else {
        // Uncited statement
        if (hasQueryImage) {
          // In the presence of an uploaded query image, uncited statements are direct visual observations
          sentSource = 'uploaded_image'
          isVisualSent = true
          sc = 0
        } else {
          // Uncited statement in text-only RAG: measure maximum overlap with any retrieved document, penalized
          sc = 0.4 * (ev.length ? Math.max(0, ...ev.map(sup)) : 0)
          sentSource = 'uncited'
        }
      }

      totalSupport += sc
      per.push({ s, refs: validRefs, badRefs, support: sc, source: sentSource, isVisual: isVisualSent })
    }

    const n = sents.length
    const citedDocIds = [...new Set([...usedRefs].map((r) => top[r - 1]?.doc?.id || top[r - 1]?.id).filter(Boolean))]
    const mods = new Set([...usedRefs].map((r) => top[r - 1]?.doc?.modality).filter(Boolean))

    const hasKBCitations = allCitations.length > 0
    const isImageOnly = hasQueryImage && !hasKBCitations
    const isMixed = hasQueryImage && hasKBCitations

    let citationCoverage
    let faithfulness
    let citationValidity
    let utilization
    let hallucinationRisk
    let sourceType
    let sourcesUsed = []
    let imageGroundingStatus = null

    if (hasQueryImage) {
      imageGroundingStatus = 'Source: Uploaded image — supplied to the vision model (independently verified grounding score unavailable)'
    }

    if (isImageOnly) {
      // Direct visual answer: grounded in uploaded query image without KB evidence
      // KB metrics report null (N/A) rather than a misleading 0% penalty
      citationCoverage = null
      faithfulness = null
      citationValidity = null
      utilization = 0.0
      hallucinationRisk = null
      sourceType = 'uploaded_image'
      sourcesUsed = ['Uploaded Image']
    } else if (isMixed) {
      // Mixed source answer: uses both uploaded image observations and KB citations
      const kbSents = per.filter((p) => !p.isVisual)
      const validCitesCount = allCitations.length - invalidCitations.length
      citationCoverage = citedSents / n
      citationValidity = allCitations.length > 0 ? validCitesCount / allCitations.length : 1
      const kbSupportSum = kbSents.reduce((sum, p) => sum + p.support, 0)
      faithfulness = kbSents.length > 0 ? kbSupportSum / kbSents.length : 0
      utilization = top.length ? usedRefs.size / top.length : 0
      hallucinationRisk = Math.max(0, 1 - faithfulness)
      sourceType = 'mixed'
      sourcesUsed = ['Uploaded Image', `Knowledge Base (${citedDocIds.length} source${citedDocIds.length === 1 ? '' : 's'})`]
    } else {
      // Standard knowledge-base only (text-only RAG)
      citationCoverage = citedSents / n
      faithfulness = totalSupport / n
      utilization = top.length ? usedRefs.size / top.length : 0
      citationValidity = allCitations.length > 0 ? (allCitations.length - invalidCitations.length) / allCitations.length : 1
      hallucinationRisk = Math.max(0, 1 - faithfulness)
      sourceType = 'knowledge_base'
      sourcesUsed = citedDocIds.length > 0 ? [`Knowledge Base (${citedDocIds.length} source${citedDocIds.length === 1 ? '' : 's'})`] : []
    }

    return {
      citationCoverage,
      faithfulness,
      utilization,
      citationValidity,
      invalidCitations: [...new Set(invalidCitations)],
      citedDocIds,
      evidenceCount: top.length,
      modalities: [...mods],
      sentences: per,
      hallucinationRisk,
      sourceType,
      sourcesUsed,
      imageGroundingStatus,
      isImageOnly,
      isMixed
    }
  }

  function categorizeEvidence(top = [], options = {}) {
    const qImg = options.queryImage
    const isVisual = !!options.isVisualQuery
    const g = options.grounding
    const relevantTop = options.relevantTop || top.filter((h) => h.isRelevant)

    const isImageOnlyAnswer = g
      ? (g.isImageOnly || (g.citedDocIds.length === 0 && (isVisual || !!qImg)))
      : ((isVisual || !!qImg) && relevantTop.length === 0)

    const citedSet = new Set((g && g.citedDocIds) || [])
    const relevantIds = new Set(relevantTop.map((h) => h.doc?.id || h.id))

    const activeEvidence = []
    const unusedCandidates = []

    if (isImageOnlyAnswer) {
      // Direct visual observation answer: 0 KB evidence sources used
      top.forEach((h, i) => {
        unusedCandidates.push({ h, i, badgeType: 'unused', badgeLabel: 'Unused in answer' })
      })
    } else {
      top.forEach((h, i) => {
        const id = h.doc?.id || h.id
        const isCited = citedSet.has(id)
        const isRelevant = relevantIds.has(id) || h.isRelevant === true

        if (isCited) {
          activeEvidence.push({ h, i, isCited: true, badgeType: 'cited', badgeLabel: 'Cited in answer' })
        } else if (isRelevant) {
          activeEvidence.push({ h, i, isCited: false, badgeType: 'relevant', badgeLabel: 'Relevant' })
        } else {
          unusedCandidates.push({ h, i, badgeType: 'unused', badgeLabel: 'Unused in answer' })
        }
      })
    }

    return {
      isImageOnlyAnswer,
      hasPrimaryQueryImage: !!(qImg && qImg.dataURL),
      activeEvidence,
      unusedCandidates,
      totalCandidates: top.length,
      kbStatusMessage: isImageOnlyAnswer
        ? 'No relevant knowledge-base evidence was used'
        : (activeEvidence.length === 0 ? 'No relevant knowledge-base evidence found' : null)
    }
  }

  // ---------- IR metrics ----------
  function irMetrics(rankedIds, rel, k = 5) {
    const relEntries = Object.entries(rel || {}).filter(([_, g]) => g > 0)
    const relIds = relEntries.map(([id]) => id)
    const relMap = Object.fromEntries(relEntries)
    const topk = (rankedIds || []).slice(0, k)

    const hits = topk.filter((id) => (relMap[id] || 0) > 0).length
    const recall = relIds.length > 0 ? hits / relIds.length : 0
    const precision = k > 0 ? hits / k : 0

    // MRR@k: reciprocal rank within top-k cutoff
    const firstRelIdx = topk.findIndex((id) => (relMap[id] || 0) > 0)
    const mrr = firstRelIdx >= 0 ? 1 / (firstRelIdx + 1) : 0

    // nDCG@k
    const dcg = topk.reduce((s, id, i) => s + ((2 ** (relMap[id] || 0)) - 1) / Math.log2(i + 2), 0)
    const idealGains = Object.values(relMap).sort((a, b) => b - a).slice(0, k)
    const idcg = idealGains.reduce((s, g, i) => s + ((2 ** g) - 1) / Math.log2(i + 2), 0)
    const ndcg = idcg > 0 ? dcg / idcg : 0

    // Hit@k: 1 if at least one relevant document in top-k
    const hit = hits > 0 ? 1 : 0
    const hit2 = topk.some((id) => relMap[id] === 2) ? 1 : 0

    // Modal Coverage: fraction of modalities represented in gold relevance that are retrieved in top-k
    const modsRel = new Set(relIds.map((id) => Index.byId[id]?.modality).filter(Boolean))
    const modsGot = new Set(topk.filter((id) => (relMap[id] || 0) > 0).map((id) => Index.byId[id]?.modality).filter(Boolean))
    const modalCoverage = modsRel.size > 0 ? modsGot.size / modsRel.size : 0

    return { recall, precision, mrr, ndcg, hit, hit2, modalCoverage }
  }

  // ---------- PCA (power iteration) ----------
  function pca2(vectors) {
    if (!vectors || !vectors.length || !vectors[0].length) {
      return { project: () => [0, 0], points: [] }
    }
    const n = vectors.length, d = vectors[0].length
    const mean = new Array(d).fill(0); vectors.forEach((v) => v.forEach((x, i) => (mean[i] += x / n)))
    const X = vectors.map((v) => v.map((x, i) => x - mean[i]))
    const comps = []
    for (let c = 0; c < 2; c++) {
      let w = norm(new Array(d).fill(0).map((_, i) => Math.sin(i * 7.3 + c * 3.1)))
      for (let it = 0; it < 80; it++) {
        const s = new Array(d).fill(0)
        for (const x of X) { const p = dot(x, w); for (let i = 0; i < d; i++) s[i] += p * x[i] }
        for (const pc of comps) { const p = dot(s, pc); for (let i = 0; i < d; i++) s[i] -= p * pc[i] }
        w = norm(s)
      }
      comps.push(w)
    }
    return { project: (v) => comps.map((pc) => dot(v.map((x, i) => x - mean[i]), pc)), points: X.map((x) => comps.map((pc) => dot(x, pc))) }
  }

  // ---------- image analysis for uploads / query-by-image ----------
  function colorConcepts(img) {
    const cv = document.createElement('canvas'); const W = 64; cv.width = W; cv.height = W
    const g = cv.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0, W, W)
    const px = g.getImageData(0, 0, W, W).data; const bins = { red: 0, orange: 0, gold: 0, green: 0, blue: 0, white: 0, grey: 0, black: 0, brown: 0 }
    let bright = 0
    for (let i = 0; i < px.length; i += 4) {
      const r = px[i] / 255, gg = px[i + 1] / 255, b = px[i + 2] / 255; const mx = Math.max(r, gg, b), mn = Math.min(r, gg, b); const l = (mx + mn) / 2; bright += l
      const sat = mx - mn
      if (l < 0.12) { bins.black++; continue } if (sat < 0.12) { l > 0.75 ? bins.white++ : bins.grey++; continue }
      let h = 0; if (mx === r) h = ((gg - b) / sat) % 6; else if (mx === gg) h = (b - r) / sat + 2; else h = (r - gg) / sat + 4; h *= 60; if (h < 0) h += 360
      if (h < 15 || h >= 340) bins.red++; else if (h < 38) (l < 0.4 ? bins.brown++ : bins.orange++); else if (h < 62) bins.gold++; else if (h < 170) bins.green++; else if (h < 260) bins.blue++; else bins.red++
    }
    const tot = W * W; const out = {}
    Object.entries(bins).forEach(([k, v]) => { if (v / tot > 0.08) out[k] = +Math.min(1, (v / tot) * 2).toFixed(2) })
    if (bins.black / tot > 0.45) { out.space = 0.7; out.dark = 0.6 }
    if (bright / tot > 0.6) out.bright = 0.6
    return out
  }

  async function imageToDataURL(src, max = 512) {
    const img = await new Promise((res, rej) => { const im = new Image(); im.crossOrigin = 'anonymous'; im.onload = () => res(im); im.onerror = rej; im.src = src })
    const s = Math.min(1, max / Math.max(img.width, img.height)); const cv = document.createElement('canvas'); cv.width = img.width * s; cv.height = img.height * s
    cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height); return cv.toDataURL('image/jpeg', 0.82)
  }

  async function visualVecFromConcepts(concepts) {
    const keys = Object.keys(concepts || {}); if (!keys.length) return null
    const vs = await Emb.embed(keys.map((c) => `a photo showing ${c}`))
    let v = new Array(vs[0].length).fill(0); keys.forEach((k, i) => (v = add(v, vs[i], concepts[k]))); return norm(v)
  }

  const MRAG = {
    Emb, Index, BM25, retrieve, routeIntent, isVisualDescriptionQuery, isEvidenceRelevant, categorizeEvidence,
    extractiveAnswer, grounding, irMetrics, pca2,
    evidenceText, serialize, tokens, colorConcepts, imageToDataURL, visualVecFromConcepts,
    fmtT, localEmbed, dot, norm, add, minmax, rankList
  }

  if (typeof window !== 'undefined') window.MRAG = MRAG
  if (typeof globalThis !== 'undefined') globalThis.MRAG = MRAG
  if (typeof module !== 'undefined' && module.exports) module.exports = MRAG
})()

