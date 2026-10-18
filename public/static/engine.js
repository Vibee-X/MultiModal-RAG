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
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }
  const norm = (a) => { const n = Math.sqrt(dot(a, a)) || 1; return a.map((x) => x / n) }
  const add = (a, b, w = 1) => a.map((x, i) => x + w * b[i])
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
      try { this.cache = JSON.parse(localStorage.getItem('mmrag_emb_v2') || '{}') } catch { this.cache = {} }
    },
    save() { try { localStorage.setItem('mmrag_emb_v2', JSON.stringify(this.cache)) } catch { } },
    async api(texts) {
      const need = texts.filter((t) => !this.cache[t])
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
  function routeIntent(q) {
    const s = q.toLowerCase()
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

  // ---------- Index ----------
  const Index = {
    docs: [], byId: {}, bm25: null, vec: {}, vis: {}, conceptVec: {}, built: false, buildMs: 0,
    async build(corpus) {
      const t0 = performance.now()
      this.docs = corpus.map((d) => ({ ...d, __text: serialize(d) }))
      this.byId = Object.fromEntries(this.docs.map((d) => [d.id, d]))
      this.bm25 = new BM25(this.docs)
      // dense vectors over serialized docs
      const vs = await Emb.embed(this.docs.map((d) => d.__text))
      this.docs.forEach((d, i) => (this.vec[d.id] = vs[i]))
      // joint visual-semantic space: image = weighted sum of concept prototype embeddings
      const concepts = [...new Set(this.docs.filter((d) => d.modality === 'image').flatMap((d) => Object.keys(d.concepts || {})))]
      const cvs = await Emb.embed(concepts.map((c) => `a photo showing ${c.replace(/(solar)(panels)/, '$1 $2').replace('gasgiant', 'gas giant').replace('starformation', 'star formation').replace('dwarfplanet', 'dwarf planet').replace('deepspace', 'deep space').replace('cleanroom', 'clean room')}`))
      concepts.forEach((c, i) => (this.conceptVec[c] = cvs[i]))
      for (const d of this.docs) if (d.modality === 'image') {
        let v = new Array(cvs[0]?.length || LDIM).fill(0)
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
     cfg.k, cfg.mmr (bool), cfg.lambda, cfg.alpha (bm25 weight in hybrid), cfg.modalities (Set)
     -------------------------------------------------------------------------- */
  async function retrieve(query, cfg, opts = {}) {
    const T = {}; let t = performance.now()
    const mods = cfg.representation === 'textonly' ? ['text'] : (cfg.modalities || ['text', 'image', 'table', 'audio'])
    const pool = Index.docs.filter((d) => mods.includes(d.modality))
    const ids = pool.map((d) => d.id)
    const useB = cfg.retriever !== 'dense', useD = cfg.retriever !== 'bm25'
    const useV = cfg.representation === 'joint' && mods.includes('image')

    // encode query
    const qText = query.text || ''
    let qv = opts.qv || (qText ? (await Emb.embed([qText]))[0] : null)
    if (query.imageVec) qv = qv ? norm(add(qv, query.imageVec, 1.2)) : query.imageVec
    T.encode = performance.now() - t; t = performance.now()

    // channel scores
    const ch = {}
    if (useB) ch.bm25 = Index.bm25.score(qText + ' ' + (query.imageText || ''))
    if (useD && qv) { ch.dense = {}; for (const id of ids) ch.dense[id] = dot(qv, Index.vec[id]) }
    if (useV && qv) { ch.visual = {}; for (const id of ids) if (Index.vis[id]) ch.visual[id] = dot(qv, Index.vis[id]) }
    T.retrieve = performance.now() - t; t = performance.now()

    const intent = routeIntent(qText)
    if (query.imageVec) { // query-by-image: shift the router prior towards visual evidence
      intent.weights.image += 0.35; const z = Object.values(intent.weights).reduce((a, b) => a + b, 0)
      for (const m in intent.weights) intent.weights[m] /= z
      intent.top = Object.entries(intent.weights).sort((a, b) => b[1] - a[1])[0][0]
    }
    const fused = {}; const prov = {}
    const note = (id, k, v) => ((prov[id] = prov[id] || {})[k] = v)

    if (cfg.fusion === 'early') {
      // single unified index; images carry caption + visual features in ONE vector; raw scores compete globally
      const lists = {}
      if (ch.bm25) lists.bm25 = minmax(rankList(ch.bm25, ids))
      if (ch.dense) {
        const early = {}
        for (const id of ids) early[id] = Index.vis[id] && useV ? dot(qv, norm(add(Index.vec[id], Index.vis[id]))) : ch.dense[id]
        lists.dense = minmax(rankList(early, ids))
      }
      const a = cfg.retriever === 'hybrid' ? (cfg.alpha ?? 0.35) : 1
      for (const [name, L] of Object.entries(lists)) {
        const w = name === 'bm25' ? a : (cfg.retriever === 'hybrid' ? 1 - a : 1)
        L.forEach((x, r) => { fused[x.id] = (fused[x.id] || 0) + w * x.n; note(x.id, name, r + 1) })
      }
    } else {
      // per-modality, per-channel ranked lists
      const lists = []
      for (const m of mods) {
        const mids = pool.filter((d) => d.modality === m).map((d) => d.id)
        if (!mids.length) continue
        for (const name of Object.keys(ch)) {
          if (name === 'visual' && m !== 'image') continue
          const L = rankList(ch[name], mids).filter((x) => name !== 'bm25' || x.s > 0)
          if (L.length) lists.push({ m, name, L: minmax(L) })
        }
      }
      const a = cfg.alpha ?? 0.35
      const baseW = { bm25: cfg.retriever === 'hybrid' ? a : 1, dense: cfg.retriever === 'hybrid' ? 1 - a : 1 }
      // channel weights are normalised per modality: in the joint space the image dense budget is split
      // between caption-dense and visual so images don't get an unfair extra vote
      const wOf = (m, name) => name === 'bm25' ? baseW.bm25 : (m === 'image' && ch.visual ? 0.5 * baseW.dense : baseW.dense)
      const PER = 0.5 // per-modality lists (guarantee each modality a voice)
      const route = (id) => cfg.fusion === 'routed' ? 0.8 + 1.2 * intent.weights[Index.byId[id].modality] : 1
      for (const { m, name, L } of lists) {
        const w = name === 'visual' ? 0.5 * baseW.dense : wOf(m, name)
        L.forEach((x, r) => {
          note(x.id, name, r + 1)
          if (cfg.fusion === 'late') fused[x.id] = (fused[x.id] || 0) + w * x.n * (x.s > 0 ? 1 : 0.2)
          else fused[x.id] = (fused[x.id] || 0) + route(x.id) * PER * w / (60 + r + 1)
        })
      }
      // global (cross-modal) lists keep inter-modality ordering informative
      if (cfg.fusion === 'late' && ch.dense) {
        const g = minmax(rankList(ch.dense, ids)); g.forEach((x) => (fused[x.id] = (fused[x.id] || 0) + 0.8 * x.n))
      } else if (cfg.fusion !== 'late') {
        if (ch.dense) {
          // joint space: an image competes globally with the best of its caption and visual representation
          const g = {}; for (const id of ids) g[id] = ch.visual?.[id] != null ? Math.max(ch.dense[id], ch.visual[id] + 0.02) : ch.dense[id]
          rankList(g, ids).forEach((x, r) => (fused[x.id] = (fused[x.id] || 0) + route(x.id) * baseW.dense / (60 + r + 1)))
        }
        if (ch.bm25) rankList(ch.bm25, ids).filter((x) => x.s > 0).forEach((x, r) => (fused[x.id] = (fused[x.id] || 0) + route(x.id) * baseW.bm25 / (60 + r + 1)))
      }
    }
    let ranked = Object.entries(fused).map(([id, s]) => ({ id, s })).sort((a, b) => b.s - a.s)
    T.fuse = performance.now() - t; t = performance.now()

    // MMR diversity rerank
    const k = cfg.k || 5
    if (cfg.mmr) {
      // modality-aware MMR: cross-modal corroboration is not redundancy, same-modality near-duplicates are
      const lam = cfg.lambda ?? 0.7; const cand = ranked.slice(0, Math.max(15, k * 3)); const sel = []
      const mx = cand[0]?.s || 1, mn = cand[cand.length - 1]?.s || 0
      while (sel.length < k && cand.length) {
        let best = -Infinity, bi = 0
        cand.forEach((c, i) => {
          const red = sel.length ? Math.max(...sel.map((s) => { const same = Index.byId[c.id].modality === Index.byId[s.id].modality; return Math.max(0, dot(Index.vec[c.id], Index.vec[s.id])) * (same ? 1 : 0.25) })) : 0
          const v = lam * ((c.s - mn) / (mx - mn || 1)) - (1 - lam) * red
          if (v > best) { best = v; bi = i }
        })
        sel.push(cand.splice(bi, 1)[0])
      }
      ranked = [...sel, ...cand, ...ranked.slice(Math.max(15, k * 3))]
    }
    T.rerank = performance.now() - t
    const top = ranked.slice(0, k).map((x, i) => ({ rank: i + 1, id: x.id, score: x.s, doc: Index.byId[x.id], prov: prov[x.id] || {}, dense: ch.dense?.[x.id], bm25: ch.bm25?.[x.id], visual: ch.visual?.[x.id] }))
    return { top, ranked, intent, timings: T, qv }
  }

  // ---------- Extractive grounded generator (offline fallback) ----------
  const NUM_HINTS = { moon: ['moons'], diameter: ['diameter'], size: ['diameter', 'mirror'], large: ['diameter', 'mirror'], big: ['diameter', 'mirror'], mirror: ['mirror'], distance: ['distance'], far: ['distance'], day: ['day'], mass: ['mass'], heavy: ['mass'], launch: ['launch'], old: ['launch'] }
  function tableAnswer(q, d, cite) {
    const qt = tokens(q); const ql = q.toLowerCase(); const out = []
    const colIdx = (names) => d.columns.findIndex((c) => names.some((n) => c.toLowerCase().includes(n)))
    // entity rows mentioned in query
    const ents = d.rows.filter((r) => { const k = tokens(String(r[0])); return k.length && k.some((x) => qt.includes(x)) })
    let hintCols = []
    for (const t of qt) for (const [h, cols] of Object.entries(NUM_HINTS)) if (t.startsWith(h)) cols.forEach((c) => { const i = colIdx([c]); if (i > 0 && !hintCols.includes(i)) hintCols.push(i) })
    const sup = /\b(most|largest|biggest|highest|greatest|farthest|longest|heaviest)\b/.test(ql) ? 1 : /\b(least|fewest|smallest|lowest|closest|shortest|lightest)\b/.test(ql) ? -1 : 0
    if (sup && hintCols.length) {
      const ci = hintCols[0]; const rows = d.rows.filter((r) => typeof r[ci] === 'number')
      const best = rows.reduce((a, b) => (sup * (b[ci] - a[ci]) > 0 ? b : a))
      const sorted = [...rows].sort((a, b) => sup * (b[ci] - a[ci]))
      out.push(`${best[0]} has the ${sup > 0 ? 'highest' : 'lowest'} ${d.columns[ci].toLowerCase()} in the ${d.title.toLowerCase()} at ${best[ci]}, followed by ${sorted[1][0]} (${sorted[1][ci]}) ${cite}.`)
    }
    const statusCol = colIdx(['status'])
    if (statusCol > 0 && /\bactive\b/.test(ql)) {
      const act = d.rows.filter((r) => String(r[statusCol]).toLowerCase() === 'active')
      out.push(`According to the ${d.title.toLowerCase()}, the missions still active are ${act.map((r) => r[0]).join(' and ')} ${cite}.`)
    }
    const res = out.map((s) => ({ s, w: 2.4 }))
    if (ents.length && !out.length && hintCols.length) {
      for (const r of ents.slice(0, 2)) res.push({ s: `${r[0]}: ${hintCols.map((i) => `${d.columns[i].toLowerCase()} ${r[i]}`).join(', ')} ${cite}.`, w: 1.9 })
    } else if (ents.length && !out.length) {
      for (const r of ents.slice(0, 2)) res.push({ s: `${r[0]}: ${d.columns.slice(1).map((c, i) => `${c.toLowerCase()} ${r[i + 1]}`).join(', ')} ${cite}.`, w: 1.0 })
    }
    return res
  }
  function splitSentences(s) { return s.split(/(?<=[.!?]["”’)]?)\s+(?=[A-Z"“(\[])/).map((x) => x.trim()).filter((x) => x.length > 12) }

  function extractiveAnswer(q, top) {
    const qt = new Set(tokens(q).map(canon)); const qvLocal = localEmbed(q)
    const units = []
    top.forEach((h, i) => {
      const d = h.doc; const c = `[${i + 1}]`; const prior = 1 / (1 + i * 0.25)
      if (d.modality === 'table') tableAnswer(q, d, c).forEach((x) => units.push({ s: x.s, score: x.w * prior, ref: i + 1, d }))
      else if (d.modality === 'image') units.push({ s: `The image "${d.title}" shows ${d.caption.charAt(0).toLowerCase() + d.caption.slice(1).replace(/\.$/, '')} ${c}.`, raw: d.caption + ' ' + Object.keys(d.concepts || {}).join(' '), d, ref: i + 1, prior })
      else if (d.modality === 'audio') d.segments.forEach((sg) => units.push({ s: `In the recording "${d.title}" at ${fmtT(sg.t)}, ${sg.speaker} says: “${sg.text}” ${c}.`, raw: sg.text + ' ' + d.title, d, ref: i + 1, prior }))
      else splitSentences(d.text).forEach((sn) => units.push({ s: `${sn.replace(/[.!?]$/, '')} ${c}.`, raw: sn + ' ' + d.title, d, ref: i + 1, prior }))
    })
    for (const u of units) if (u.score == null) {
      const ut = new Set(tokens(u.raw).map(canon)); let ov = 0; qt.forEach((t) => ut.has(t) && ov++)
      u.ov = ov; u.score = (ov / Math.max(1, qt.size)) * 1.4 + dot(qvLocal, localEmbed(u.raw)) + 0.35 * u.prior
    }
    units.sort((a, b) => b.score - a.score)
    const chosen = []; const seen = new Set()
    for (const u of units) {
      if (chosen.length >= 3) break
      if (chosen.some((c) => dot(localEmbed(c.s), localEmbed(u.s)) > 0.8)) continue
      if (seen.has(u.ref) && chosen.length >= 2) continue
      if (chosen.length && (u.score < chosen[0].score * 0.6 || u.ov === 0)) continue
      chosen.push(u); seen.add(u.ref)
    }
    if (!chosen.length) return 'The retrieved evidence does not contain enough information to answer this question.'
    return chosen.map((c) => c.s).join(' ')
  }

  // ---------- Grounding / attribution metrics ----------
  function grounding(answer, top) {
    const sents = splitSentences(answer.replace(/\n+/g, ' ')).filter((s) => tokens(s.replace(/\[\d+\]/g, '')).length > 2)
    const ev = top.map((h) => new Set(tokens(evidenceText(h.doc) + ' ' + h.doc.title).map(canon)))
    let cited = 0, support = 0; const used = new Set(); const per = []
    for (const s of sents) {
      const refs = [...s.matchAll(/\[(\d+)\]/g)].map((m) => +m[1]).filter((r) => r >= 1 && r <= top.length)
      const st = [...new Set(tokens(s.replace(/\[\d+\]/g, '')).map(canon))]
      const sup = (set) => st.filter((t) => set.has(t)).length / Math.max(1, st.length)
      let sc
      if (refs.length) { cited++; refs.forEach((r) => used.add(r)); sc = Math.max(...refs.map((r) => sup(ev[r - 1]))) }
      else sc = 0.5 * Math.max(0, ...ev.map(sup))
      support += sc; per.push({ s, refs, support: sc })
    }
    const n = Math.max(1, sents.length)
    const mods = new Set([...used].map((r) => top[r - 1].doc.modality))
    return { citationCoverage: cited / n, faithfulness: support / n, utilization: used.size / Math.max(1, top.length), modalities: [...mods], sentences: per, hallucinationRisk: 1 - support / n }
  }

  // ---------- IR metrics ----------
  function irMetrics(rankedIds, rel, k) {
    const relIds = Object.keys(rel); const topk = rankedIds.slice(0, k)
    const hits = topk.filter((id) => rel[id]).length
    const recall = hits / relIds.length, precision = hits / k
    const firstRel = rankedIds.findIndex((id) => rel[id])
    const mrr = firstRel >= 0 ? 1 / (firstRel + 1) : 0
    const dcg = topk.reduce((s, id, i) => s + ((2 ** (rel[id] || 0)) - 1) / Math.log2(i + 2), 0)
    const ideal = Object.values(rel).sort((a, b) => b - a).slice(0, k).reduce((s, g, i) => s + ((2 ** g) - 1) / Math.log2(i + 2), 0)
    const hit2 = topk.some((id) => rel[id] === 2) ? 1 : 0
    const modsRel = new Set(relIds.map((id) => Index.byId[id]?.modality)); const modsGot = new Set(topk.filter((id) => rel[id]).map((id) => Index.byId[id]?.modality))
    return { recall, precision, mrr, ndcg: ideal ? dcg / ideal : 0, hit: hit2, modalCoverage: modsGot.size / modsRel.size }
  }

  // ---------- PCA (power iteration) ----------
  function pca2(vectors) {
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
    const keys = Object.keys(concepts); if (!keys.length) return null
    const vs = await Emb.embed(keys.map((c) => `a photo showing ${c}`))
    let v = new Array(vs[0].length).fill(0); keys.forEach((k, i) => (v = add(v, vs[i], concepts[k]))); return norm(v)
  }

  window.MRAG = { Emb, Index, retrieve, routeIntent, extractiveAnswer, grounding, irMetrics, pca2, evidenceText, serialize, tokens, colorConcepts, imageToDataURL, visualVecFromConcepts, fmtT, localEmbed, dot, norm, add }
})()
