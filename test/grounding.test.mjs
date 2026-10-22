import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const MRAG = globalThis.MRAG

test('grounding calculates 100% citation coverage and validity on well-cited answer', () => {
  const top = [
    { doc: { title: 'Apollo 11', modality: 'text', text: 'On July 20, 1969 the lunar module Eagle landed in the Sea of Tranquility with Neil Armstrong and Buzz Aldrin.' } },
    { doc: { title: 'Buzz Aldrin photo', modality: 'image', caption: 'Buzz Aldrin standing on the lunar surface in a spacesuit with golden visor.' } }
  ]

  const answer = 'Apollo 11 landed in the Sea of Tranquility with Neil Armstrong and Buzz Aldrin [1]. Buzz Aldrin stood on the lunar surface in a spacesuit [2].'
  const g = MRAG.grounding(answer, top)

  assert.equal(g.citationCoverage, 1.0, 'All sentences are cited')
  assert.equal(g.citationValidity, 1.0, 'All citations [1] and [2] are within 1..2')
  assert.equal(g.invalidCitations.length, 0, 'No invalid citations')
  assert.ok(g.faithfulness > 0.5, 'Lexical support should be high for matching text')
  assert.equal(g.utilization, 1.0, 'Both items [1] and [2] were cited')
})

test('grounding detects non-existent / hallucinated citations (e.g. [9] when top has 2 items)', () => {
  const top = [
    { doc: { title: 'Curiosity Rover', modality: 'text', text: 'Curiosity landed on Mars in Gale Crater using a rocket powered sky crane.' } },
    { doc: { title: 'Perseverance', modality: 'text', text: 'Perseverance landed in Jezero Crater.' } }
  ]

  // Answer cites [9] which does not exist in top (top length is 2)
  const answer = 'The Curiosity rover landed on Mars using a sky crane [9].'
  const g = MRAG.grounding(answer, top)

  assert.ok(g.invalidCitations.includes(9), 'Should detect citation [9] as invalid')
  assert.equal(g.citationValidity, 0.0, 'Citation validity is 0 because the only citation was invalid')
  assert.equal(g.utilization, 0.0, 'No genuine retrieved documents were cited')
  assert.equal(g.sentences[0].badRefs[0], 9)
})

test('grounding handles uncited text with partial credit penalty', () => {
  const top = [
    { doc: { title: 'Hubble Space Telescope', modality: 'text', text: 'Hubble was launched in 1990 and features a 2.4-meter primary mirror.' } }
  ]

  const answer = 'Hubble was launched in 1990 and observed stars.'
  const g = MRAG.grounding(answer, top)

  assert.equal(g.citationCoverage, 0.0, 'No bracketed citations in text')
  assert.ok(g.faithfulness > 0, 'Should give penalized credit for overlapping tokens')
  assert.ok(g.faithfulness < 0.45, 'Uncited credit must be heavily penalized')
})

test('grounding validates citations against actually supplied evidence when fewer docs than requested k are available', () => {
  // Scenario: user configured k = 5, but retrieval pool only yielded 2 documents
  const configuredK = 5
  const suppliedEvidence = [
    { id: 'doc_alpha', doc: { id: 'doc_alpha', title: 'Voyager 1', modality: 'text', text: 'Voyager 1 entered interstellar space in August 2012.' } },
    { id: 'doc_beta', doc: { id: 'doc_beta', title: 'Voyager 2', modality: 'text', text: 'Voyager 2 entered interstellar space in November 2018.' } }
  ]
  assert.ok(suppliedEvidence.length < configuredK, 'Supplied evidence (2) is less than configured k (5)')

  // Generated answer cites [1], [2], and [3] (where [3] is out of bounds for the 2 supplied docs)
  const answer = 'Voyager 1 entered interstellar space in 2012 [1]. Voyager 2 entered interstellar space in 2018 [2]. Pioneer 10 also reached deep space [3].'
  const g = MRAG.grounding(answer, suppliedEvidence)

  assert.equal(g.evidenceCount, 2, 'Supplied evidence count is 2')
  assert.deepEqual(g.invalidCitations, [3], 'Citation [3] must be flagged as invalid because only 2 docs were supplied')
  assert.equal(g.citationValidity, 2 / 3, 'Citation validity should be exactly 2 valid / 3 total')
  assert.deepEqual(g.citedDocIds.sort(), ['doc_alpha', 'doc_beta'], 'Cited document IDs must match the valid evidence items')
  assert.equal(g.utilization, 1.0, 'Both supplied items [1] and [2] were cited (2/2)')
})

test('grounding correctly splits sentences and binds citations when citations appear after periods or as multi-brackets', () => {
  const top = [
    { doc: { id: 'd1', title: 'Saturn', modality: 'text', text: 'Saturn has 146 known moons and majestic ice rings.' } },
    { doc: { id: 'd2', title: 'Jupiter', modality: 'text', text: 'Jupiter has 95 known moons and a Great Red Spot.' } }
  ]

  // Scenario: Period placed before citation brackets: "Saturn has 146 moons. [1] Jupiter has 95 moons. [2]"
  const answer = 'Saturn has 146 moons. [1] Jupiter has 95 moons. [2]'
  const g = MRAG.grounding(answer, top)

  assert.equal(g.sentences.length, 2, 'Should cleanly parse exactly 2 sentences')
  assert.deepEqual(g.sentences[0].refs, [1], 'First sentence must be bound to citation [1]')
  assert.deepEqual(g.sentences[1].refs, [2], 'Second sentence must be bound to citation [2]')
  assert.equal(g.citationCoverage, 1.0, 'Both sentences are cited')
  assert.equal(g.citationValidity, 1.0, 'All citations are valid')
  assert.ok(g.faithfulness > 0.4, 'Faithfulness should be high')

  // Multi-citation scenario: "Saturn and Jupiter are gas giants. [1][2]"
  const answerMulti = 'Saturn and Jupiter are gas giant planets. [1][2]'
  const gMulti = MRAG.grounding(answerMulti, top)
  assert.equal(gMulti.sentences.length, 1)
  assert.deepEqual(gMulti.sentences[0].refs, [1, 2], 'Both [1] and [2] should be bound to the single claim')
})


