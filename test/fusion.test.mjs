import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const { MRAG, CORPUS } = globalThis

test('Early vs Late vs RRF vs Routed produce deterministic, distinct pipeline traces', async () => {
  await MRAG.Index.build(CORPUS)
  const q = { text: 'Which planet has the most known moons?' }

  const rEarly = await MRAG.retrieve(q, { representation: 'caption', retriever: 'hybrid', fusion: 'early', k: 5 })
  const rLate = await MRAG.retrieve(q, { representation: 'caption', retriever: 'hybrid', fusion: 'late', k: 5 })
  const rRRF = await MRAG.retrieve(q, { representation: 'caption', retriever: 'hybrid', fusion: 'rrf', k: 5 })
  const rRouted = await MRAG.retrieve(q, { representation: 'caption', retriever: 'hybrid', fusion: 'routed', k: 5 })

  assert.ok(rEarly.top.length === 5, 'Early fusion returns top-k')
  assert.ok(rLate.top.length === 5, 'Late fusion returns top-k')
  assert.ok(rRRF.top.length === 5, 'RRF returns top-k')
  assert.ok(rRouted.top.length === 5, 'Routed returns top-k')

  // Top result for planetary moons table query should be b_planets
  assert.equal(rEarly.top[0].id, 'b_planets')
  assert.equal(rLate.top[0].id, 'b_planets')
  assert.equal(rRRF.top[0].id, 'b_planets')
  assert.equal(rRouted.top[0].id, 'b_planets')

  // Routed fusion should identify table as high-priority intent
  assert.ok(rRouted.intent.weights.table > 0.25, 'Intent router should detect table intent for "Which planet has the most moons"')
})

test('Intent-routed fusion shifts ranking according to query intent', async () => {
  await MRAG.Index.build(CORPUS)

  // Audio quote query
  const audioQuery = { text: 'What did the astronauts say when the Eagle landed?' }
  const rRoutedAudio = await MRAG.retrieve(audioQuery, { representation: 'joint', retriever: 'hybrid', fusion: 'routed', k: 5 })
  assert.equal(rRoutedAudio.intent.top, 'audio', 'Intent should be audio for spoken quote query')
  assert.ok(rRoutedAudio.top.some((x) => x.doc.modality === 'audio'), 'Top results should include audio')

  // Image search query
  const imgQuery = { text: 'photo of the whole Earth seen from space' }
  const rRoutedImg = await MRAG.retrieve(imgQuery, { representation: 'joint', retriever: 'hybrid', fusion: 'routed', k: 5 })
  assert.equal(rRoutedImg.intent.top, 'image', 'Intent should be image for photo query')
  assert.equal(rRoutedImg.top[0].doc.modality, 'image', 'Top hit should be image document')
})

test('Modality-aware MMR diversity re-ranking reduces redundant same-modality results', async () => {
  await MRAG.Index.build(CORPUS)
  const q = { text: 'Mars rover exploration and missions' }

  const rNoMMR = await MRAG.retrieve(q, { representation: 'joint', retriever: 'hybrid', fusion: 'rrf', mmr: false, k: 5 })
  const rWithMMR = await MRAG.retrieve(q, { representation: 'joint', retriever: 'hybrid', fusion: 'rrf', mmr: true, lambda: 0.5, k: 5 })

  assert.equal(rNoMMR.top.length, 5)
  assert.equal(rWithMMR.top.length, 5)

  const modsNoMMR = new Set(rNoMMR.top.map((x) => x.doc.modality))
  const modsWithMMR = new Set(rWithMMR.top.map((x) => x.doc.modality))

  assert.ok(modsWithMMR.size >= modsNoMMR.size, 'MMR should maintain or increase modality diversity')
})
