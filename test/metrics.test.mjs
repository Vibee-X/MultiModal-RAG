import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const MRAG = globalThis.MRAG

test('irMetrics calculates perfect nDCG, Recall, and MRR on ideal ranking', () => {
  const rel = { d1: 2, d2: 1 }
  const ranked = ['d1', 'd2', 'd3', 'd4', 'd5']
  const m = MRAG.irMetrics(ranked, rel, 5)

  assert.equal(m.recall, 1.0, 'Recall should be 1.0 when all relevant items are in top-k')
  assert.equal(m.precision, 2 / 5, 'Precision should be 2/5')
  assert.equal(m.mrr, 1.0, 'MRR should be 1.0 when first item is relevant')
  assert.equal(m.hit, 1, 'Hit should be 1')
  assert.equal(m.hit2, 1, 'Hit2 (grade-2) should be 1')
  assert.equal(m.ndcg, 1.0, 'nDCG should be 1.0 for ideal ranking')
})

test('irMetrics hand-calculated values for sub-optimal ranking', () => {
  // Gold relevance: d1 = 2, d2 = 1.
  // Ranked list: [d3, d1, d4, d2, d5]
  // Positions (1-based): d3: rank 1 (rel 0), d1: rank 2 (rel 2), d4: rank 3 (rel 0), d2: rank 4 (rel 1), d5: rank 5 (rel 0)
  const rel = { d1: 2, d2: 1 }
  const ranked = ['d3', 'd1', 'd4', 'd2', 'd5']
  const m = MRAG.irMetrics(ranked, rel, 5)

  assert.equal(m.recall, 1.0, 'Both relevant docs in top-5')
  assert.equal(m.mrr, 1 / 2, 'First relevant item is at rank 2 -> MRR = 0.5')
  assert.equal(m.hit, 1)

  // DCG calculation:
  // rank 1 (d3): 0
  // rank 2 (d1): (2^2 - 1) / log2(2 + 1) = 3 / log2(3) = 3 / 1.5849625 = 1.892789
  // rank 3 (d4): 0
  // rank 4 (d2): (2^1 - 1) / log2(4 + 1) = 1 / log2(5) = 1 / 2.321928 = 0.430676
  // DCG = 1.892789 + 0.430676 = 2.323465
  //
  // IDCG (ideal: d1 at rank 1, d2 at rank 2):
  // rank 1: (2^2 - 1) / log2(1 + 1) = 3 / 1 = 3.0
  // rank 2: (2^1 - 1) / log2(2 + 1) = 1 / log2(3) = 1 / 1.5849625 = 0.6309297
  // IDCG = 3.6309297
  // nDCG = 2.323465 / 3.6309297 = ~0.6399
  const expectedNDCG = (3 / Math.log2(3) + 1 / Math.log2(5)) / (3 / Math.log2(2) + 1 / Math.log2(3))
  assert.ok(Math.abs(m.ndcg - expectedNDCG) < 1e-6, `nDCG should be ${expectedNDCG}`)
})

test('irMetrics handles zero hits and empty relevance safely', () => {
  const rel = { d1: 2 }
  const ranked = ['d2', 'd3', 'd4', 'd5', 'd6']
  const m = MRAG.irMetrics(ranked, rel, 5)

  assert.equal(m.recall, 0)
  assert.equal(m.precision, 0)
  assert.equal(m.mrr, 0)
  assert.equal(m.ndcg, 0)
  assert.equal(m.hit, 0)

  // Empty relevance map
  const mEmpty = MRAG.irMetrics(ranked, {}, 5)
  assert.equal(mEmpty.recall, 0)
  assert.equal(mEmpty.ndcg, 0)
  assert.equal(mEmpty.mrr, 0)
})

test('MRR@k is 0 when the first hit is beyond k', () => {
  const rel = { d1: 2 }
  // d1 is at index 7 (rank 8), but k = 5
  const ranked = ['d2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd1']
  const m = MRAG.irMetrics(ranked, rel, 5)
  assert.equal(m.mrr, 0, 'MRR@5 must be 0 when no relevant document appears in top-5')
})
