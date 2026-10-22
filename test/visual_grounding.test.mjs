import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const MRAG = globalThis.MRAG

// ─────────────────────────────────────────────────────────────────────────────
// REGRESSION SUITE: Image Grounding, Retrieval Relevance & Evaluation Metrics
// ─────────────────────────────────────────────────────────────────────────────

test('1. Visual-description question classifier accurately identifies visual-only vs knowledge-seeking queries', () => {
  // Direct visual description requests with uploaded image -> TRUE
  assert.equal(MRAG.isVisualDescriptionQuery("What's in this image?", true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('Describe this picture.', true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('What objects can you see?', true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('What colour is the vehicle?', true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('What is happening in this scene?', true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('What is this?', true), true)
  assert.equal(MRAG.isVisualDescriptionQuery('', true), true, 'Empty query with uploaded image is visual')

  // Knowledge-seeking queries with uploaded image -> FALSE (must trigger multimodal retrieval)
  assert.equal(MRAG.isVisualDescriptionQuery('What vehicle is this, and what are its specifications?', true), false)
  assert.equal(MRAG.isVisualDescriptionQuery('What kind of animal is shown, and where does it live?', true), false)
  assert.equal(MRAG.isVisualDescriptionQuery('Compare this machine with the one described in my documents.', true), false)
  assert.equal(MRAG.isVisualDescriptionQuery('Find documents related to this image.', true), false)

  // Text-only questions without uploaded image -> FALSE
  assert.equal(MRAG.isVisualDescriptionQuery("What's in this image?", false), false)
  assert.equal(MRAG.isVisualDescriptionQuery('Which planet has the most known moons?', false), false)
})

test('2. Irrelevant retrieval results are flagged as not relevant for visual queries', () => {
  const query = {
    text: "What's in this image?",
    imageText: 'red off-road suv parked on sandy beach'
  }

  // Unrelated NASA astronomy documents
  const nasaEarth = {
    id: 'i_earth',
    doc: { id: 'i_earth', title: 'The Blue Marble (Apollo 17)', modality: 'image', caption: 'Classic photograph of Earth taken from Apollo 17 showing continents and oceans.' },
    dense: 0.12,
    bm25: 0
  }
  const nasaJupiter = {
    id: 'i_jupiter',
    doc: { id: 'i_jupiter', title: 'Jupiter Great Red Spot', modality: 'image', caption: 'High-resolution Juno view of the Great Red Spot storm.' },
    dense: 0.15,
    bm25: 0
  }

  // For a visual description query, unrelated NASA results must NOT be flagged as relevant
  assert.equal(MRAG.isEvidenceRelevant(nasaEarth, query, true), false, 'Earth Blue Marble is irrelevant to SUV query')
  assert.equal(MRAG.isEvidenceRelevant(nasaJupiter, query, true), false, 'Jupiter storm is irrelevant to SUV query')

  // Genuine matching document
  const vehicleDoc = {
    id: 'd_suv',
    doc: { id: 'd_suv', title: 'Off-Road SUV Specifications', modality: 'text', text: 'Off-road SUV vehicles are engineered with four-wheel drive for driving on sandy beach terrain.' },
    dense: 0.62,
    bm25: 2.5
  }
  assert.equal(MRAG.isEvidenceRelevant(vehicleDoc, query, true), true, 'Relevant vehicle document matches beach SUV query')
})

test('3. Relevant retrieved evidence is retained for knowledge-seeking queries', () => {
  const query = { text: 'Which planet has the most known moons?' }
  const planetsTable = {
    id: 'b_planets',
    doc: { id: 'b_planets', title: 'Planetary Fact Sheet', modality: 'table', columns: ['Body', 'Known moons'], rows: [['Saturn', 146]] },
    dense: 0.75,
    bm25: 4.2
  }
  const isRel = MRAG.isEvidenceRelevant(planetsTable, query, false)
  assert.equal(isRel, true, 'Planetary table must be flagged as relevant for moons query')
})

test('4. Image-only answers report N/A for KB citation metrics rather than false 0% penalties', () => {
  const top = [
    { doc: { id: 'nasa_1', title: 'The Blue Marble', modality: 'image', caption: 'Earth from space' } },
    { doc: { id: 'nasa_2', title: 'Great Red Spot', modality: 'image', caption: 'Jupiter storm' } }
  ]

  const suvAnswer = 'The uploaded image shows a red off-road SUV parked on a sandy beach under a blue sky.'

  // Under the new visual-first grounding system:
  const g = MRAG.grounding(suvAnswer, top, { hasQueryImage: true, isVisualQuery: true })

  assert.equal(g.isImageOnly, true, 'Should be classified as image-only answer')
  assert.equal(g.sourceType, 'uploaded_image', 'Source type must be uploaded_image')
  assert.deepEqual(g.sourcesUsed, ['Uploaded Image'])
  assert.equal(g.citationCoverage, null, 'Citation coverage must be null (N/A), not 0%')
  assert.equal(g.faithfulness, null, 'Faithfulness must be null (N/A), not 0% or 4.1%')
  assert.equal(g.citationValidity, null, 'Citation validity must be null (N/A) since no citations were expected')
  assert.equal(g.utilization, 0.0, 'Utilization is 0 since no KB evidence was used')
  assert.ok(g.imageGroundingStatus.includes('Source: Uploaded image — supplied to the vision model'))
  assert.ok(g.imageGroundingStatus.includes('independently verified grounding score unavailable'))

  // Verify that without options (legacy behavior), faithfulness would have been penalized to near zero
  const gLegacy = MRAG.grounding(suvAnswer, top)
  assert.equal(gLegacy.citationCoverage, 0.0, 'Legacy treated image answer as uncited text')
  assert.ok(gLegacy.faithfulness < 0.2, 'Legacy penalized lexical support of image answer')
})

test('5. Mixed image-plus-document answers correctly report source provenance and separate visual from KB claims', () => {
  const top = [
    { doc: { id: 'doc_spec', title: 'SUV Technical Manual', modality: 'text', text: 'This vehicle is equipped with a 4.0-liter engine and heavy duty suspension.' } }
  ]

  // Answer combines direct visual observation and cited KB technical facts
  const mixedAnswer = 'The uploaded image shows a red off-road vehicle on a beach. This vehicle is equipped with a 4.0-liter engine and heavy duty suspension [1].'

  const g = MRAG.grounding(mixedAnswer, top, { hasQueryImage: true })

  assert.equal(g.isMixed, true, 'Should be classified as mixed answer')
  assert.equal(g.isImageOnly, false)
  assert.equal(g.sourceType, 'mixed')
  assert.deepEqual(g.sourcesUsed, ['Uploaded Image', 'Knowledge Base (1 source)'])

  // Sentence 1 is visual observation
  assert.equal(g.sentences[0].isVisual, true)
  assert.equal(g.sentences[0].source, 'uploaded_image')
  assert.deepEqual(g.sentences[0].refs, [])

  // Sentence 2 is KB-grounded claim
  assert.equal(g.sentences[1].isVisual, false)
  assert.equal(g.sentences[1].source, 'knowledge_base')
  assert.deepEqual(g.sentences[1].refs, [1])

  // Hand-calculated metrics:
  // 1 of 2 sentences has citations -> citationCoverage = 0.5
  assert.equal(g.citationCoverage, 0.5)
  // Citation [1] is valid -> citationValidity = 1.0
  assert.equal(g.citationValidity, 1.0)
  // Sentence 2 has perfect token overlap with doc_spec -> faithfulness = 1.0
  assert.equal(g.faithfulness, 1.0)
  // 1 of 1 retrieved doc used -> utilization = 1.0
  assert.equal(g.utilization, 1.0)
  assert.deepEqual(g.citedDocIds, ['doc_spec'])
})

test('6. Citations to non-existent sources in image answers are still flagged as hallucinations', () => {
  const top = [
    { doc: { id: 'd1', title: 'Mars Rover', modality: 'text', text: 'Curiosity on Mars.' } }
  ]

  // Image answer contains an out-of-bounds citation [9]
  const hallucinatedAnswer = 'The image shows an SUV [9].'
  const g = MRAG.grounding(hallucinatedAnswer, top, { hasQueryImage: true })

  assert.deepEqual(g.invalidCitations, [9], 'Out-of-range citation [9] must be flagged')
  assert.equal(g.citationValidity, 0.0, 'Citation validity must be 0 for invalid citation')
  assert.equal(g.isImageOnly, false, 'An answer with hallucinated citations is not a clean image-only answer')
})

test('7. Text-only questions maintain exact backward-compatible evaluation behavior', () => {
  const top = [
    { doc: { id: 'd1', title: 'Apollo 11', modality: 'text', text: 'Armstrong and Aldrin landed on the Moon.' } }
  ]

  // Cited text-only answer
  const citedAns = 'Armstrong and Aldrin landed on the Moon [1].'
  const gCited = MRAG.grounding(citedAns, top) // No options passed
  assert.equal(gCited.citationCoverage, 1.0)
  assert.equal(gCited.citationValidity, 1.0)
  assert.equal(gCited.sourceType, 'knowledge_base')
  assert.deepEqual(gCited.sourcesUsed, ['Knowledge Base (1 source)'])
  assert.equal(gCited.imageGroundingStatus, null)

  // Uncited text-only answer (should be penalized for missing citation)
  const uncitedAns = 'Armstrong and Aldrin landed on the Moon.'
  const gUncited = MRAG.grounding(uncitedAns, top)
  assert.equal(gUncited.citationCoverage, 0.0)
  assert.equal(gUncited.citationValidity, 1.0)
  assert.ok(gUncited.faithfulness < 0.45, 'Uncited text should receive penalized partial credit')
})

test('8. Extractive generator provides truthful fallback for visual query when no matching KB evidence exists', () => {
  // Empty evidence array
  const emptyAns = MRAG.extractiveAnswer('What is in this image?', [])
  assert.equal(emptyAns, 'The retrieved evidence does not contain enough information to answer this question.')

  // Unrelated evidence
  const unrelatedEvidence = [
    { doc: { title: 'Saturn Rings', modality: 'text', text: 'Saturn rings consist of ice particles.' } }
  ]
  const ansUnrelated = MRAG.extractiveAnswer('What is in this image?', unrelatedEvidence)
  assert.equal(ansUnrelated, 'The retrieved evidence does not contain enough information to answer this question.')
})

test('9. Full workflow: red SUV on beach query filters out NASA evidence and calculates N/A metrics without 0% penalization', () => {
  const query = {
    text: "What's in this image?",
    imageText: 'red off-road suv parked on sandy beach'
  }
  const isVisual = MRAG.isVisualDescriptionQuery(query.text, true)
  assert.equal(isVisual, true)

  // Retriever returns top 5 from NASA corpus
  const retrievedTop = [
    { id: 'i_earth', score: 0.08, dense: 0.15, bm25: 0, doc: { id: 'i_earth', title: 'The Blue Marble (Apollo 17)', modality: 'image', caption: 'Earth from Apollo 17' } },
    { id: 'i_jupiter', score: 0.07, dense: 0.12, bm25: 0, doc: { id: 'i_jupiter', title: 'Great Red Spot', modality: 'image', caption: 'Jupiter storm' } }
  ]

  // Filter relevant evidence
  retrievedTop.forEach((h) => {
    h.isRelevant = MRAG.isEvidenceRelevant(h, query, isVisual)
  })
  const relevantTop = retrievedTop.filter((h) => h.isRelevant)

  // Verified: zero NASA docs are considered relevant
  assert.equal(relevantTop.length, 0, 'No NASA documents should pass relevance check for beach SUV')

  // Model generates pure visual description from queryImage
  const modelAnswer = 'The uploaded image depicts a red off-road SUV parked on a sandy beach by the ocean under a clear sky.'

  // Grounding calculation
  const g = MRAG.grounding(modelAnswer, retrievedTop, { hasQueryImage: true, isVisualQuery: isVisual, relevantTop })

  assert.equal(g.isImageOnly, true)
  assert.equal(g.citationCoverage, null, 'Must report N/A (null) for citation coverage')
  assert.equal(g.faithfulness, null, 'Must report N/A (null) for faithfulness')
  assert.equal(g.citationValidity, null, 'Must report N/A (null) for citation validity')
  assert.equal(g.utilization, 0.0)
  assert.deepEqual(g.sourcesUsed, ['Uploaded Image'])
})

test('10. Multi-sentence mixed answer hand-calculated fractions for coverage and faithfulness', () => {
  const top = [
    { doc: { id: 'd1', title: 'Specs', modality: 'text', text: 'This model has a 4.0-liter V6 engine.' } },
    { doc: { id: 'd2', title: 'Tires', modality: 'text', text: 'Equipped with 33-inch all-terrain tires.' } }
  ]

  // 3 sentences: 1 visual observation + 2 cited KB claims
  const mixedAnswer = 'The image shows a red vehicle parked on the sand. This model has a 4.0-liter V6 engine [1]. It is equipped with 33-inch all-terrain tires [2].'

  const g = MRAG.grounding(mixedAnswer, top, { hasQueryImage: true })

  assert.equal(g.isMixed, true)
  assert.equal(g.sentences.length, 3)
  assert.equal(g.sentences[0].isVisual, true)
  assert.equal(g.sentences[1].isVisual, false)
  assert.equal(g.sentences[2].isVisual, false)

  // 2 of 3 sentences cited -> citationCoverage = 2/3 = ~0.6667
  assert.ok(Math.abs(g.citationCoverage - 2 / 3) < 1e-4)
  // Both citations valid -> validity = 1.0
  assert.equal(g.citationValidity, 1.0)
  // Both sentences 2 & 3 have 100% token overlap -> mean faithfulness = 1.0
  assert.equal(g.faithfulness, 1.0)
  // 2 of 2 docs cited -> utilization = 1.0
  assert.equal(g.utilization, 1.0)
})

test('11. Partial invalid citations in mixed-source answer are penalized accurately', () => {
  const top = [
    { doc: { id: 'd1', title: 'Specs', modality: 'text', text: 'This model has four-wheel drive.' } }
  ]

  // 3 sentences: 1 visual + 1 valid cite [1] + 1 invalid cite [8] (only 1 doc in top)
  const mixedBadCite = 'The photo shows a vehicle on sand. It features four-wheel drive [1]. This vehicle was manufactured in ancient Atlantis [8].'

  const g = MRAG.grounding(mixedBadCite, top, { hasQueryImage: true })

  assert.equal(g.sentences.length, 3)
  assert.deepEqual(g.invalidCitations, [8])
  // 2 citations total, 1 valid -> validity = 0.5
  assert.equal(g.citationValidity, 0.5)
  // 2 of 3 sentences contain citations -> citationCoverage = 2/3
  assert.ok(Math.abs(g.citationCoverage - 2 / 3) < 1e-4)
  // Sentence 3 has bad ref [8] -> support = 0.0. Sentence 2 has support 0.75. Mean KB faithfulness = 0.375
  assert.ok(g.faithfulness < 0.5 && g.faithfulness > 0.3)
})

test('12. Benchmark queries without uploaded image maintain non-null, deterministic metric calculations', () => {
  const top = [
    { doc: { id: 'b_planets', title: 'Planets', modality: 'table', columns: ['Body', 'Known moons'], rows: [['Saturn', 146]] } }
  ]
  const ans = 'Saturn has 146 known moons [1].'
  const g = MRAG.grounding(ans, top) // Standard text benchmark call

  assert.equal(typeof g.citationCoverage, 'number')
  assert.equal(typeof g.faithfulness, 'number')
  assert.equal(typeof g.citationValidity, 'number')
  assert.equal(g.citationCoverage, 1.0)
  assert.equal(g.citationValidity, 1.0)
  assert.ok(g.faithfulness > 0.5)
})

test('13. SUV image + "What\'s in this image?" -> none of the NASA corpus images or docs are marked relevant', () => {
  const query = {
    text: "What's in this image?",
    imageText: 'red off-road suv parked on sandy beach'
  }
  const isVisual = MRAG.isVisualDescriptionQuery(query.text, true)
  assert.equal(isVisual, true)

  const corpus = globalThis.CORPUS || []
  assert.ok(corpus.length > 0, 'Corpus should contain documents')

  // Check all images in corpus (Apollo Earth, Mars selfie, Jupiter red spot, Saturn rings, etc.)
  const imageDocs = corpus.filter((d) => d.modality === 'image')
  assert.ok(imageDocs.length >= 8, 'Corpus has at least 8 image documents')

  for (const doc of imageDocs) {
    const candidate = { id: doc.id, doc, dense: 0.18, bm25: 0.0, score: 0.05 }
    const isRel = MRAG.isEvidenceRelevant(candidate, query, isVisual)
    assert.equal(isRel, false, `NASA image ${doc.id} (${doc.title}) must NOT be marked relevant for SUV beach query`)
  }
})

test('14. Uploaded image + external knowledge question -> genuinely relevant documents remain available', () => {
  const query = {
    text: 'When and where did Curiosity rover land on Mars?',
    imageText: 'rover on red rocky surface'
  }
  const isVisual = MRAG.isVisualDescriptionQuery(query.text, true)
  assert.equal(isVisual, false, 'Question asking when/where is knowledge-seeking, not pure visual description')

  const corpus = globalThis.CORPUS || []
  const curiosityDoc = corpus.find((d) => d.id === 't_curiosity')
  const curiosityTable = corpus.find((d) => d.id === 'b_mars')
  assert.ok(curiosityDoc && curiosityTable)

  const hDoc = { id: curiosityDoc.id, doc: curiosityDoc, dense: 0.72, bm25: 3.5, score: 0.15 }
  const hTable = { id: curiosityTable.id, doc: curiosityTable, dense: 0.65, bm25: 2.8, score: 0.12 }

  assert.equal(MRAG.isEvidenceRelevant(hDoc, query, isVisual), true, 'Curiosity text doc must be relevant')
  assert.equal(MRAG.isEvidenceRelevant(hTable, query, isVisual), true, 'Curiosity table must be relevant')
})

test('15. categorizeEvidence partitions image-only query into zero active evidence and all unused candidates in diagnostic view', () => {
  const query = { text: "What's in this image?", imageText: 'red off-road suv parked on sandy beach' }
  const queryImage = { dataURL: 'data:image/jpeg;base64,123', name: 'suv.jpg' }
  const top = [
    { id: 'i_earth', doc: { id: 'i_earth', title: 'The Blue Marble (Apollo 17)', modality: 'image' }, score: 0.08, dense: 0.15 },
    { id: 'i_mars', doc: { id: 'i_mars', title: 'Curiosity selfie at Mont Mercou', modality: 'image' }, score: 0.07, dense: 0.12 }
  ]
  const isVisual = MRAG.isVisualDescriptionQuery(query.text, true)
  top.forEach((h) => { h.isRelevant = MRAG.isEvidenceRelevant(h, query, isVisual) })
  const relevantTop = top.filter((h) => h.isRelevant)

  // Grounding for pure visual answer
  const answer = 'The image shows a red off-road SUV on a sandy beach.'
  const g = MRAG.grounding(answer, top, { hasQueryImage: true, isVisualQuery: isVisual, relevantTop })

  assert.equal(g.isImageOnly, true)
  assert.equal(g.citedDocIds.length, 0)
  assert.equal(g.faithfulness, null)
  assert.equal(g.citationCoverage, null)
  assert.equal(g.citationValidity, null)
  assert.equal(g.utilization, 0.0)

  // Test evidence categorization
  const cat = MRAG.categorizeEvidence(top, { queryImage, isVisualQuery: isVisual, relevantTop, grounding: g })

  assert.equal(cat.isImageOnlyAnswer, true)
  assert.equal(cat.hasPrimaryQueryImage, true)
  assert.equal(cat.activeEvidence.length, 0, 'No KB evidence cards in active list for image-only answer')
  assert.equal(cat.unusedCandidates.length, 2, 'All retrieved candidates moved to diagnostic view')
  assert.equal(cat.kbStatusMessage, 'No relevant knowledge-base evidence was used')

  // Verify none of the candidates in diagnostic view are labeled "Relevant"
  for (const cand of cat.unusedCandidates) {
    assert.equal(cand.badgeType, 'unused')
    assert.equal(cand.badgeLabel, 'Unused in answer')
    assert.notEqual(cand.badgeLabel, 'Relevant')
  }
})

test('16. categorizeEvidence for mixed-source answer marks cited documents as Cited in answer and uncited candidates as Unused in answer', () => {
  const queryImage = { dataURL: 'data:image/jpeg;base64,123', name: 'suv.jpg' }
  const top = [
    { id: 'd_suv', doc: { id: 'd_suv', title: 'SUV Specs', modality: 'text', text: 'Vehicle equipped with 4WD.' }, score: 0.25 },
    { id: 'i_earth', doc: { id: 'i_earth', title: 'The Blue Marble', modality: 'image', caption: 'Earth from space.' }, score: 0.05 }
  ]
  top[0].isRelevant = true
  top[1].isRelevant = false

  const mixedAnswer = 'The photo shows a red vehicle. This vehicle is equipped with 4WD [1].'
  const g = MRAG.grounding(mixedAnswer, top, { hasQueryImage: true })

  assert.equal(g.isMixed, true)
  assert.deepEqual(g.citedDocIds, ['d_suv'])

  const cat = MRAG.categorizeEvidence(top, { queryImage, isVisualQuery: false, relevantTop: [top[0]], grounding: g })

  assert.equal(cat.isImageOnlyAnswer, false)
  assert.equal(cat.activeEvidence.length, 1)
  assert.equal(cat.activeEvidence[0].h.id, 'd_suv')
  assert.equal(cat.activeEvidence[0].badgeType, 'cited')
  assert.equal(cat.activeEvidence[0].badgeLabel, 'Cited in answer')

  assert.equal(cat.unusedCandidates.length, 1)
  assert.equal(cat.unusedCandidates[0].h.id, 'i_earth')
  assert.equal(cat.unusedCandidates[0].badgeType, 'unused')
  assert.equal(cat.unusedCandidates[0].badgeLabel, 'Unused in answer')
})

test('17. Unused retrieved candidates remain inspectable in diagnostic view without green Relevant labels', () => {
  const top = [
    { id: 'c1', doc: { id: 'c1', title: 'Candidate 1', modality: 'text', text: 'Text 1' }, score: 0.1 },
    { id: 'c2', doc: { id: 'c2', title: 'Candidate 2', modality: 'image', caption: 'Caption 2' }, score: 0.05 }
  ]
  const cat = MRAG.categorizeEvidence(top, {
    queryImage: { dataURL: 'data:img', name: 'test.jpg' },
    isVisualQuery: true,
    relevantTop: [],
    grounding: { isImageOnly: true, citedDocIds: [] }
  })

  // Candidates are inspectable
  assert.equal(cat.unusedCandidates.length, 2)
  assert.equal(cat.unusedCandidates[0].h.doc.id, 'c1')
  assert.equal(cat.unusedCandidates[1].h.doc.id, 'c2')

  // Check no "Relevant" badge exists in any candidate
  cat.unusedCandidates.forEach((cand) => {
    assert.equal(cand.badgeType, 'unused')
    assert.equal(cand.badgeLabel, 'Unused in answer')
    assert.ok(!cand.badgeLabel.toLowerCase().includes('relevant'))
  })
})


