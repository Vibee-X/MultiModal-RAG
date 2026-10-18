import { Hono } from 'hono'
import { cors } from 'hono/cors'
import { PAGE } from './page'

type Bindings = { OPENAI_API_KEY?: string; OPENAI_BASE_URL?: string; LLM_MODEL?: string; EMBED_MODEL?: string }
const app = new Hono<{ Bindings: Bindings }>()
app.use('/api/*', cors())

const base = (c: any) => (c.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, '')
const headers = (c: any) => ({ Authorization: `Bearer ${c.env.OPENAI_API_KEY}`, 'Content-Type': 'application/json' })

let llmStatus: { ok: boolean; reason?: string; at: number } | null = null

async function chat(c: any, messages: any[], model?: string) {
  const r = await fetch(`${base(c)}/chat/completions`, {
    method: 'POST', headers: headers(c),
    body: JSON.stringify({ model: model || c.env.LLM_MODEL || 'gpt-5-mini', messages })
  })
  const j: any = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j?.error?.message || `LLM HTTP ${r.status}`)
  if (j?.x_genspark?.code) throw new Error(`LLM unavailable (${j.x_genspark.code})`)
  return { text: j?.choices?.[0]?.message?.content || '', usage: j?.usage }
}

app.get('/api/health', async (c) => {
  const hasKey = !!c.env.OPENAI_API_KEY
  if (!hasKey) return c.json({ embeddings: false, llm: false, reason: 'No API key configured' })
  let embeddings = false
  try {
    const r = await fetch(`${base(c)}/embeddings`, { method: 'POST', headers: headers(c), body: JSON.stringify({ model: 'text-embedding-3-small', input: 'ping', dimensions: 8 }) })
    embeddings = r.ok
  } catch { }
  if (!llmStatus || Date.now() - llmStatus.at > 5 * 60_000) {
    try { await chat(c, [{ role: 'user', content: 'Reply with OK' }], 'gpt-5-nano'); llmStatus = { ok: true, at: Date.now() } }
    catch (e: any) { llmStatus = { ok: false, reason: e.message, at: Date.now() } }
  }
  return c.json({ embeddings, llm: llmStatus.ok, reason: llmStatus.reason })
})

app.post('/api/embed', async (c) => {
  if (!c.env.OPENAI_API_KEY) return c.json({ error: 'no key' }, 503)
  const { texts, dimensions = 256 } = await c.req.json<{ texts: string[]; dimensions?: number }>()
  if (!Array.isArray(texts) || !texts.length || texts.length > 256) return c.json({ error: 'texts must be 1..256 strings' }, 400)
  const t0 = Date.now()
  const r = await fetch(`${base(c)}/embeddings`, {
    method: 'POST', headers: headers(c),
    body: JSON.stringify({ model: c.env.EMBED_MODEL || 'text-embedding-3-small', input: texts.map((t) => String(t).slice(0, 6000)), dimensions })
  })
  const j: any = await r.json().catch(() => ({}))
  if (!r.ok || !j.data) return c.json({ error: j?.error?.message || 'embedding failed' }, 502)
  return c.json({ model: j.model, ms: Date.now() - t0, vectors: j.data.sort((a: any, b: any) => a.index - b.index).map((d: any) => d.embedding) })
})

app.post('/api/generate', async (c) => {
  if (!c.env.OPENAI_API_KEY) return c.json({ error: 'no key', fallback: true }, 503)
  const { query, contexts, images = [], model } = await c.req.json<any>()
  const ctx = (contexts || []).map((x: any, i: number) => `[${i + 1}] (${x.modality.toUpperCase()}) ${x.title}\n${x.content}`).join('\n\n')
  const sys = `You are a grounded multimodal RAG answerer. Answer ONLY from the numbered evidence (text passages, image descriptions/attached images, tables, audio transcripts). Cite every claim with bracketed numbers like [1] or [2][3]. If evidence is insufficient, say so explicitly. Be concise (2-5 sentences). When using a table, state the exact values. When quoting audio, include the speaker.`
  const content: any[] = [{ type: 'text', text: `Question: ${query}\n\nEvidence:\n${ctx}` }]
  for (const im of images.slice(0, 2)) if (typeof im?.data === 'string' && im.data.startsWith('data:image/')) {
    content.push({ type: 'text', text: `Attached image for evidence [${im.ref}]:` })
    content.push({ type: 'image_url', image_url: { url: im.data } })
  }
  const t0 = Date.now()
  try {
    const out = await chat(c, [{ role: 'system', content: sys }, { role: 'user', content }], model)
    return c.json({ answer: out.text, ms: Date.now() - t0, usage: out.usage, model: model || c.env.LLM_MODEL || 'gpt-5-mini' })
  } catch (e: any) {
    llmStatus = { ok: false, reason: e.message, at: Date.now() }
    return c.json({ error: e.message, fallback: true }, 502)
  }
})

// Vision captioning of a user-supplied image (query-by-image or new KB document)
app.post('/api/caption', async (c) => {
  if (!c.env.OPENAI_API_KEY) return c.json({ error: 'no key', fallback: true }, 503)
  const { image } = await c.req.json<{ image: string }>()
  if (typeof image !== 'string' || !image.startsWith('data:image/')) return c.json({ error: 'image must be a data URL' }, 400)
  try {
    const out = await chat(c, [{ role: 'user', content: [
      { type: 'text', text: 'Return strict JSON: {"caption": one descriptive sentence, "concepts": {"keyword": weight 0..1, ... 8-12 lowercase single-word visual concepts}}. No prose.' },
      { type: 'image_url', image_url: { url: image } }] }], 'gpt-5-mini')
    const m = out.text.match(/\{[\s\S]*\}/)
    return c.json(JSON.parse(m ? m[0] : out.text))
  } catch (e: any) { return c.json({ error: e.message, fallback: true }, 502) }
})

app.get('/', (c) => c.html(PAGE))
export default app
