import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const { MRAG, CORPUS } = globalThis

test('BM25 lexical retrieval matches relevant keywords', async () => {
  const docs = [
    { id: 'd1', __text: 'The curiosity rover explored Mount Sharp on Mars' },
    { id: 'd2', __text: 'The James Webb telescope observed deep space infrared galaxies' },
    { id: 'd3', __text: 'Apollo 11 astronauts landed on the moon surface' }
  ]
  const bm25 = new MRAG.BM25(docs)
  const scores1 = bm25.score('curiosity rover Mars')
  assert.ok(scores1.d1 > scores1.d2, 'd1 should score higher than d2 for curiosity rover Mars')
  assert.ok(scores1.d1 > scores1.d3, 'd1 should score higher than d3 for curiosity rover Mars')

  const scores2 = bm25.score('Webb telescope infrared')
  assert.ok(scores2.d2 > scores2.d1, 'd2 should score higher for Webb telescope')
})

test('BM25 handles empty queries and non-matching queries gracefully', async () => {
  const docs = [
    { id: 'd1', __text: 'Sun solar flare eruption' },
    { id: 'd2', __text: 'Saturn rings ice particles' }
  ]
  const bm25 = new MRAG.BM25(docs)
  const emptyScores = bm25.score('')
  assert.equal(emptyScores.d1, 0)
  assert.equal(emptyScores.d2, 0)

  const stopwordScores = bm25.score('the of and')
  assert.equal(stopwordScores.d1, 0)
  assert.equal(stopwordScores.d2, 0)
})

test('Dense semantic similarity correctly scores normalized vectors', async () => {
  const v1 = MRAG.localEmbed('James Webb space telescope primary mirror gold')
  const v2 = MRAG.localEmbed('Hubble and Webb telescope mirror comparison')
  const v3 = MRAG.localEmbed('Apollo 11 astronaut moon landing')

  const sim12 = MRAG.dot(v1, v2)
  const sim13 = MRAG.dot(v1, v3)

  assert.ok(sim12 > sim13, 'Webb mirror should be more similar to telescope mirror than moon landing')
})

test('Hybrid retrieval alpha parameter correctly balances lexical and semantic weights', async () => {
  await MRAG.Index.build(CORPUS)

  // Pure BM25 (alpha = 1.0)
  const rBM25 = await MRAG.retrieve({ text: 'curiosity sky crane' }, {
    retriever: 'hybrid', alpha: 1.0, fusion: 'late', representation: 'caption', k: 5
  })

  // Pure Dense (alpha = 0.0)
  const rDense = await MRAG.retrieve({ text: 'curiosity sky crane' }, {
    retriever: 'hybrid', alpha: 0.0, fusion: 'late', representation: 'caption', k: 5
  })

  // Balanced Hybrid (alpha = 0.5)
  const rHybrid = await MRAG.retrieve({ text: 'curiosity sky crane' }, {
    retriever: 'hybrid', alpha: 0.5, fusion: 'late', representation: 'caption', k: 5
  })

  assert.ok(rBM25.top.length > 0, 'BM25 should return results')
  assert.ok(rDense.top.length > 0, 'Dense should return results')
  assert.ok(rHybrid.top.length > 0, 'Hybrid should return results')
  assert.equal(rHybrid.top[0].id, 't_curiosity', 'Top hit for sky crane should be t_curiosity')
})

test('Dense embedding dot product prevents dimension mismatch and NaN poisoning', () => {
  const v256 = new Array(256).fill(0.1)
  const v384 = new Array(384).fill(0.1)

  // Mismatched vector lengths must safely yield 0, never NaN
  const sim = MRAG.dot(v256, v384)
  assert.equal(sim, 0, 'dot product of mismatched lengths (256 vs 384) must return 0, not NaN')
  assert.ok(!Number.isNaN(sim), 'Must not produce NaN')

  // Normal matching lengths produce valid positive dot product
  const simMatching = MRAG.dot(v256, v256)
  assert.ok(simMatching > 0, 'Matching lengths produce valid dot product')
})

test('Index.build resets vector stores cleanly on rebuild without retaining stale vectors', async () => {
  const miniCorpus1 = [{ id: 'doc_1', modality: 'text', title: 'First', text: 'First document text.' }]
  await MRAG.Index.build(miniCorpus1)
  assert.ok(MRAG.Index.vec.doc_1, 'doc_1 should be indexed')
  assert.equal(MRAG.Index.dim, 384, 'Local embedder dimension should be 384')

  const miniCorpus2 = [{ id: 'doc_2', modality: 'text', title: 'Second', text: 'Second document text.' }]
  await MRAG.Index.build(miniCorpus2)
  assert.ok(MRAG.Index.vec.doc_2, 'doc_2 should be indexed')
  assert.equal(MRAG.Index.vec.doc_1, undefined, 'doc_1 must be wiped upon rebuild with new corpus')

  // Restore corpus for downstream tests
  await MRAG.Index.build(CORPUS)
})

test('Vector add and norm prevent NaN poisoning on dimension mismatches and empty inputs', () => {
  const v256 = new Array(256).fill(0.2)
  const v384 = new Array(384).fill(0.3)

  // Mismatched vector addition must not introduce NaN
  const sum = MRAG.add(v256, v384)
  assert.ok(sum.every((x) => Number.isFinite(x)), 'Every element in sum must be a finite number, no NaN')

  // Empty vector norm must safely return []
  const emptyNorm = MRAG.norm([])
  assert.deepEqual(emptyNorm, [], 'Norm of empty vector must return empty array')

  // routeIntent handles undefined / null gracefully
  const iNull = MRAG.routeIntent(null)
  assert.ok(iNull && iNull.weights && iNull.top, 'routeIntent(null) must return valid intent object')
  const iUndef = MRAG.routeIntent(undefined)
  assert.ok(iUndef && iUndef.weights && iUndef.top, 'routeIntent(undefined) must return valid intent object')
})


