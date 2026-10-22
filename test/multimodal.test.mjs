import test from 'node:test'
import assert from 'node:assert/strict'
import '../public/static/corpus.js'
import '../public/static/engine.js'

const { MRAG, CORPUS } = globalThis

test('Modality filtering restricts retrieval strictly to selected modalities', async () => {
  await MRAG.Index.build(CORPUS)

  const rOnlyAudio = await MRAG.retrieve({ text: 'Eagle landed' }, {
    retriever: 'hybrid', fusion: 'late', representation: 'caption', modalities: ['audio'], k: 5
  })
  assert.ok(rOnlyAudio.top.length > 0)
  rOnlyAudio.top.forEach((h) => {
    assert.equal(h.doc.modality, 'audio', 'Only audio documents should be returned when modality is filtered to audio')
  })

  const rOnlyImage = await MRAG.retrieve({ text: 'Jupiter storm' }, {
    retriever: 'hybrid', fusion: 'late', representation: 'caption', modalities: ['image'], k: 5
  })
  assert.ok(rOnlyImage.top.length > 0)
  rOnlyImage.top.forEach((h) => {
    assert.equal(h.doc.modality, 'image', 'Only image documents should be returned when modality is filtered to image')
  })
})

test('Table question answering handles superlatives, active filters, and 1-row edge cases', () => {
  const planetTable = {
    title: 'Planetary Fact Sheet',
    modality: 'table',
    columns: ['Body', 'Diameter (km)', 'Known moons'],
    rows: [
      ['Earth', 12756, 1],
      ['Jupiter', 142984, 95],
      ['Saturn', 120536, 146]
    ]
  }

  // Superlative query: "most known moons"
  const top1 = [{ doc: planetTable }]
  const ans1 = MRAG.extractiveAnswer('Which planet has the most known moons?', top1)
  assert.ok(ans1.includes('Saturn'), 'Saturn has 146 moons, should be top')
  assert.ok(ans1.includes('[1]'), 'Answer must carry citation [1]')

  // Active status query
  const marsTable = {
    title: 'Mars Missions',
    modality: 'table',
    columns: ['Mission', 'Status'],
    rows: [
      ['Viking 1', 'Ended 1982'],
      ['Curiosity', 'Active'],
      ['Perseverance', 'Active']
    ]
  }
  const ans2 = MRAG.extractiveAnswer('Which Mars missions are active?', [{ doc: marsTable }])
  assert.ok(ans2.includes('Curiosity'), 'Should include Curiosity')
  assert.ok(ans2.includes('Perseverance'), 'Should include Perseverance')
  assert.ok(!ans2.includes('Viking 1'), 'Ended mission Viking 1 should not be listed as active')

  // Edge case: single-row table does not crash on runner-up sorting
  const singleRowTable = {
    title: 'Solo Observatory',
    modality: 'table',
    columns: ['Observatory', 'Diameter (m)'],
    rows: [['SingleTelescope', 10.0]]
  }
  assert.doesNotThrow(() => {
    MRAG.extractiveAnswer('Which has the largest diameter?', [{ doc: singleRowTable }])
  }, 'Single-row table must not throw error on tableAnswer')
})

test('Audio transcript quoting includes speaker and timestamp', () => {
  const audioDoc = {
    title: 'Apollo 11 Landing',
    modality: 'audio',
    segments: [
      { t: 9, speaker: 'Armstrong', text: 'Houston, Tranquility Base here. The Eagle has landed.' }
    ]
  }

  const ans = MRAG.extractiveAnswer('What did Armstrong say when Eagle landed?', [{ doc: audioDoc }])
  assert.ok(ans.includes('Armstrong says: “Houston, Tranquility Base here. The Eagle has landed.”'), 'Should extract quote and speaker')
  assert.ok(ans.includes('[1]'), 'Should cite evidence [1]')
})

test('Extractive generator returns fallback message when evidence is empty', () => {
  const ans = MRAG.extractiveAnswer('Is there life on Europa?', [])
  assert.equal(ans, 'The retrieved evidence does not contain enough information to answer this question.')
})

test('Extractive generator returns fallback message when retrieved evidence has zero relevance to query', () => {
  const unrelatedDoc = {
    title: 'Apollo 11 Landing',
    modality: 'audio',
    segments: [
      { t: 30, speaker: 'Armstrong', text: 'That is one small step for man, one giant leap for mankind.' }
    ]
  }

  // Completely unrelated query to space audio
  const ans = MRAG.extractiveAnswer('What is the capital of France and its monetary system?', [{ doc: unrelatedDoc }])
  assert.equal(ans, 'The retrieved evidence does not contain enough information to answer this question.')
})

