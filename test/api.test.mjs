import test from 'node:test'
import assert from 'node:assert/strict'
import app from '../dist/_worker.js'

// ────────────────── Helpers ──────────────────
const TINY_JPEG = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEB'
const TINY_PNG  = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVQI12NgAAIABQAB'

function makeEnv(overrides = {}) {
  return {
    LLM_API_KEY: 'test-gemini-key',
    LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/',
    LLM_MODEL: 'gemini-3.8-flash',
    ...overrides
  }
}

function mockFetch(handler) {
  const origFetch = globalThis.fetch
  globalThis.fetch = handler
  return () => { globalThis.fetch = origFetch }
}

function generateRequest(body) {
  return new Request('http://localhost/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  })
}

// ────────────────── Existing tests (preserved) ──────────────────

test('GET /api/health reports embedding and generation availability independently', async () => {
  // 1. Both unconfigured
  const resBothMissing = await app.fetch(new Request('http://localhost/api/health', { method: 'GET' }), {})
  assert.equal(resBothMissing.status, 200)
  const jBothMissing = await resBothMissing.json()
  assert.equal(jBothMissing.embeddings, false)
  assert.equal(jBothMissing.llm, false)
  assert.ok(jBothMissing.reason.includes('OPENAI_API_KEY'))
  assert.ok(jBothMissing.reason.includes('LLM_API_KEY'))

  // 2. Embeddings configured, LLM unconfigured
  const origFetch = globalThis.fetch
  let embedPingCalled = false
  globalThis.fetch = async (url, opts) => {
    if (String(url).includes('/embeddings')) {
      embedPingCalled = true
      assert.equal(opts?.headers?.Authorization, 'Bearer test-embed-key')
      return new Response(JSON.stringify({ data: [{ embedding: [0.1] }] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    }
    return new Response(JSON.stringify({}), { status: 404 })
  }

  try {
    const resEmbedOnly = await app.fetch(new Request('http://localhost/api/health', { method: 'GET' }), {
      OPENAI_API_KEY: 'test-embed-key',
      OPENAI_BASE_URL: 'https://embed.proxy.test/v1',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/'
    })
    assert.equal(resEmbedOnly.status, 200)
    const jEmbedOnly = await resEmbedOnly.json()
    assert.equal(jEmbedOnly.embeddings, true)
    assert.equal(jEmbedOnly.llm, false)
    assert.equal(embedPingCalled, true)
    assert.ok(jEmbedOnly.reason.includes('LLM_API_KEY'))
  } finally {
    globalThis.fetch = origFetch
  }

  // 3. LLM configured with Gemini, Embeddings unconfigured
  let llmPingCalled = false
  globalThis.fetch = async (url, opts) => {
    if (String(url).includes('/chat/completions')) {
      llmPingCalled = true
      assert.equal(opts?.headers?.Authorization, 'Bearer test-gemini-key')
      assert.equal(url, 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions')
      return new Response(JSON.stringify({ choices: [{ message: { content: 'OK' } }] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    }
    return new Response(JSON.stringify({}), { status: 404 })
  }

  try {
    const resLlmOnly = await app.fetch(new Request('http://localhost/api/health', { method: 'GET' }), {
      LLM_API_KEY: 'test-gemini-key',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/',
      LLM_MODEL: 'gemini-3.8-flash'
    })
    assert.equal(resLlmOnly.status, 200)
    const jLlmOnly = await resLlmOnly.json()
    assert.equal(jLlmOnly.embeddings, false)
    assert.equal(jLlmOnly.llm, true)
    assert.equal(llmPingCalled, true)
    assert.equal(jLlmOnly.llmProvider, 'gemini')
    assert.equal(jLlmOnly.model, 'gemini-3.8-flash')
  } finally {
    globalThis.fetch = origFetch
  }

  // 4. Both configured and healthy simultaneously
  globalThis.fetch = async (url) => {
    if (String(url).includes('/embeddings')) {
      return new Response(JSON.stringify({ data: [{ embedding: [0.1] }] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    }
    if (String(url).includes('/chat/completions')) {
      return new Response(JSON.stringify({ choices: [{ message: { content: 'OK' } }] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    }
    return new Response(JSON.stringify({}), { status: 404 })
  }

  try {
    const resBoth = await app.fetch(new Request('http://localhost/api/health', { method: 'GET' }), {
      OPENAI_API_KEY: 'test-embed-key',
      LLM_API_KEY: 'test-gemini-key',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/'
    })
    assert.equal(resBoth.status, 200)
    const jBoth = await resBoth.json()
    assert.equal(jBoth.embeddings, true)
    assert.equal(jBoth.llm, true)
    assert.equal(jBoth.llmProvider, 'gemini')
    assert.equal(jBoth.reason, undefined)
  } finally {
    globalThis.fetch = origFetch
  }
})

test('POST /api/embed preserves original embedding provider and credentials', async () => {
  let capturedUrl = ''
  let capturedAuth = ''
  const origFetch = globalThis.fetch
  globalThis.fetch = async (url, opts) => {
    capturedUrl = String(url)
    capturedAuth = opts?.headers?.Authorization
    return new Response(JSON.stringify({
      data: [{ index: 0, embedding: [0.11, 0.22] }],
      model: 'text-embedding-3-small'
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  }

  try {
    const res = await app.fetch(new Request('http://localhost/api/embed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texts: ['Europa surface ice'], dimensions: 256 })
    }), {
      OPENAI_API_KEY: 'orig-genspark-key',
      OPENAI_BASE_URL: 'https://www.genspark.ai/api/llm_proxy/v1/',
      LLM_API_KEY: 'gemini-key-not-for-embed',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/'
    })

    assert.equal(res.status, 200)
    const json = await res.json()
    assert.equal(capturedUrl, 'https://www.genspark.ai/api/llm_proxy/v1/embeddings')
    assert.equal(capturedAuth, 'Bearer orig-genspark-key')
    assert.deepEqual(json.vectors[0], [0.11, 0.22])
  } finally {
    globalThis.fetch = origFetch
  }
})

test('POST /api/generate routes to separate Gemini provider and normalizes trailing slashes', async () => {
  let capturedUrl = ''
  let capturedAuth = ''
  let capturedBody = null
  const origFetch = globalThis.fetch
  globalThis.fetch = async (url, opts) => {
    capturedUrl = String(url)
    capturedAuth = opts?.headers?.Authorization
    capturedBody = JSON.parse(opts?.body || '{}')
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Saturn has 146 moons [1].' } }],
      usage: { prompt_tokens: 42, completion_tokens: 8 }
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  }

  try {
    const res = await app.fetch(new Request('http://localhost/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: 'Which planet has the most moons?',
        contexts: [{ modality: 'table', title: 'Planets', content: 'Saturn: 146 moons' }],
        model: 'gemini-3.8-flash'
      })
    }), {
      OPENAI_API_KEY: 'orig-genspark-key',
      OPENAI_BASE_URL: 'https://www.genspark.ai/api/llm_proxy/v1',
      LLM_API_KEY: 'gemini-secret-key',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai///',
      LLM_MODEL: 'gemini-3.8-flash'
    })

    assert.equal(res.status, 200)
    const json = await res.json()
    assert.equal(capturedUrl, 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions')
    assert.equal(capturedAuth, 'Bearer gemini-secret-key')
    assert.equal(capturedBody.model, 'gemini-3.8-flash')
    assert.equal(json.provider, 'gemini')
    assert.ok(json.answer.includes('Saturn has 146 moons [1]'))
  } finally {
    globalThis.fetch = origFetch
  }
})

test('POST /api/generate safely reconciles incompatible model selection (e.g. gpt-5-mini sent to Gemini)', async () => {
  let capturedModel = ''
  const origFetch = globalThis.fetch
  globalThis.fetch = async (url, opts) => {
    const b = JSON.parse(opts?.body || '{}')
    capturedModel = b.model
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Reconciled response [1].' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  }

  try {
    const res = await app.fetch(new Request('http://localhost/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: 'Moon landing details',
        contexts: [{ modality: 'text', title: 'Apollo', content: 'Apollo 11 landed.' }],
        // Client accidentally sent gpt-5-mini from legacy configuration
        model: 'gpt-5-mini'
      })
    }), {
      LLM_API_KEY: 'gemini-key',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/',
      LLM_MODEL: 'gemini-3.8-flash'
    })

    assert.equal(res.status, 200)
    // Server must reconcile to configured Gemini model to avoid upstream rejection
    assert.equal(capturedModel, 'gemini-3.8-flash')
  } finally {
    globalThis.fetch = origFetch
  }
})

test('POST /api/generate handles missing credentials and upstream failures safely with fallback: true', async () => {
  // 1. Missing LLM key
  const resNoKey = await app.fetch(new Request('http://localhost/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: 'Test', contexts: [] })
  }), {})
  assert.equal(resNoKey.status, 503)
  const jNoKey = await resNoKey.json()
  assert.equal(jNoKey.fallback, true)

  // 2. Upstream provider failure (e.g. 500 error)
  const origFetch = globalThis.fetch
  globalThis.fetch = async () => new Response(JSON.stringify({ error: { message: 'Quota exceeded or server error' } }), {
    status: 500,
    headers: { 'Content-Type': 'application/json' }
  })

  try {
    const resUpstreamErr = await app.fetch(new Request('http://localhost/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Test', contexts: [] })
    }), {
      LLM_API_KEY: 'gemini-key',
      LLM_BASE_URL: 'https://generativelanguage.googleapis.com/v1beta/openai/'
    })
    assert.equal(resUpstreamErr.status, 502)
    const jErr = await resUpstreamErr.json()
    assert.equal(jErr.fallback, true)
    assert.ok(jErr.error.includes('Quota exceeded'))
  } finally {
    globalThis.fetch = origFetch
  }
})

test('POST /api/embed validates input schema and dimensions', async () => {
  // Missing API key -> 503
  const resNoKey = await app.fetch(new Request('http://localhost/api/embed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts: ['hello'] })
  }), {})
  assert.equal(resNoKey.status, 503)

  // Invalid texts (not an array) -> 400
  const resBadTexts = await app.fetch(new Request('http://localhost/api/embed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts: 'not-an-array' })
  }), { OPENAI_API_KEY: 'test-key' })
  assert.equal(resBadTexts.status, 400)

  // Invalid dimensions (out of bounds) -> 400
  const resBadDim = await app.fetch(new Request('http://localhost/api/embed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts: ['hello'], dimensions: 99999 })
  }), { OPENAI_API_KEY: 'test-key' })
  assert.equal(resBadDim.status, 400)
})

test('POST /api/generate validates query and context limits', async () => {
  // Empty query -> 400 with fallback: true
  const resEmptyQuery = await app.fetch(new Request('http://localhost/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: '   ', contexts: [] })
  }), { LLM_API_KEY: 'test-key' })
  assert.equal(resEmptyQuery.status, 400)
  const j1 = await resEmptyQuery.json()
  assert.equal(j1.fallback, true)

  // Query too long -> 400
  const resLongQuery = await app.fetch(new Request('http://localhost/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: 'a'.repeat(3000), contexts: [] })
  }), { LLM_API_KEY: 'test-key' })
  assert.equal(resLongQuery.status, 400)
})

test('POST /api/caption validates image format', async () => {
  // Not a data URL -> 400
  const resBadImg = await app.fetch(new Request('http://localhost/api/caption', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: 'https://example.com/not-a-data-url.jpg' })
  }), { LLM_API_KEY: 'test-key' })
  assert.equal(resBadImg.status, 400)
})

// ────────────────── NEW REGRESSION TESTS: Query Image Forwarding ──────────────────

test('POST /api/generate includes queryImage in multimodal Gemini request when provided', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'I see a red off-road SUV on a sandy beach under a blue sky.' } }],
      usage: { prompt_tokens: 100, completion_tokens: 20 }
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'What is in this image?',
      contexts: [{ modality: 'text', title: 'Unrelated doc', content: 'Mars rover data.' }],
      queryImage: TINY_JPEG,
      model: 'gemini-3.8-flash'
    }), makeEnv())

    assert.equal(res.status, 200)
    const json = await res.json()
    assert.ok(json.answer.includes('red off-road SUV'))

    // Verify the multimodal message structure
    assert.ok(capturedMessages, 'Messages must be captured')
    assert.equal(capturedMessages.length, 2, 'Should have system + user messages')

    // User message content must be an array (multimodal)
    const userContent = capturedMessages[1].content
    assert.ok(Array.isArray(userContent), 'User content must be an array for multimodal requests')

    // First item: text prompt
    assert.equal(userContent[0].type, 'text')
    assert.ok(userContent[0].text.includes('What is in this image?'))

    // Second item: the query image as image_url
    const queryImageItem = userContent.find(item =>
      item.type === 'image_url' && item.image_url?.url === TINY_JPEG
    )
    assert.ok(queryImageItem, 'Query image must be present in the multimodal content as image_url')
    assert.equal(queryImageItem.image_url.url, TINY_JPEG)
  } finally {
    restore()
  }
})

test('POST /api/generate preserves query image MIME type (JPEG, PNG)', async () => {
  for (const [label, dataUrl, expectedMime] of [
    ['JPEG', TINY_JPEG, 'data:image/jpeg'],
    ['PNG', TINY_PNG, 'data:image/png']
  ]) {
    let capturedMessages = null
    const restore = mockFetch(async (url, opts) => {
      capturedMessages = JSON.parse(opts?.body || '{}').messages
      return new Response(JSON.stringify({
        choices: [{ message: { content: `I see an image (${label}).` } }]
      }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    })

    try {
      const res = await app.fetch(generateRequest({
        query: 'Describe this image',
        contexts: [],
        queryImage: dataUrl
      }), makeEnv())

      assert.equal(res.status, 200, `${label} request should succeed`)
      const userContent = capturedMessages[1].content
      const imgItem = userContent.find(item => item.type === 'image_url')
      assert.ok(imgItem, `${label} image must be in content`)
      assert.ok(imgItem.image_url.url.startsWith(expectedMime), `${label} MIME type must be preserved`)
    } finally {
      restore()
    }
  }
})

test('POST /api/generate uses vision-aware system prompt when queryImage is present', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'The uploaded image shows a vehicle.' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    await app.fetch(generateRequest({
      query: 'What is this?',
      contexts: [],
      queryImage: TINY_JPEG
    }), makeEnv())

    const sysPrompt = capturedMessages[0].content
    assert.ok(sysPrompt.includes('uploaded image'), 'System prompt should mention uploaded image')
    assert.ok(sysPrompt.includes('direct visual'), 'System prompt should prioritize visual analysis')
    assert.ok(!sysPrompt.includes('strictly and ONLY using the verified evidence'), 'System prompt should not restrict to evidence-only when image present')
  } finally {
    restore()
  }
})

test('POST /api/generate uses evidence-only system prompt for text-only queries (no queryImage)', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'The answer is 42 [1].' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'What is the meaning of life?',
      contexts: [{ modality: 'text', title: 'Guide', content: 'The answer is 42.' }]
    }), makeEnv())

    assert.equal(res.status, 200)
    const sysPrompt = capturedMessages[0].content
    assert.ok(sysPrompt.includes('strictly and ONLY using the verified evidence'), 'Text-only should enforce evidence grounding')
    assert.ok(!sysPrompt.includes('uploaded image'), 'Text-only prompt should not mention uploaded image')

    // Content should be a text-only array
    const userContent = capturedMessages[1].content
    assert.ok(Array.isArray(userContent))
    assert.equal(userContent.length, 1, 'Text-only query should have only one content item')
    assert.equal(userContent[0].type, 'text')
  } finally {
    restore()
  }
})

test('POST /api/generate keeps query image separate from retrieved evidence images', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Red SUV on the beach.' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  const retrievedImage = 'data:image/jpeg;base64,RETRIEVED_KB_IMAGE_DATA'

  try {
    await app.fetch(generateRequest({
      query: 'What is in this image?',
      contexts: [
        { modality: 'image', title: 'Blue Marble', content: 'Earth from space' },
        { modality: 'image', title: 'Great Red Spot', content: 'Jupiter storm' }
      ],
      images: [
        { ref: 1, data: retrievedImage },
      ],
      queryImage: TINY_JPEG
    }), makeEnv())

    const userContent = capturedMessages[1].content
    const imageItems = userContent.filter(item => item.type === 'image_url')

    // The query image should be first (index 1 in the array, right after the text prompt)
    assert.ok(imageItems.length >= 1, 'Should have at least the query image')
    assert.equal(imageItems[0].image_url.url, TINY_JPEG, 'First image must be the query image, not a KB image')

    // If evidence images are also present, they should come after
    if (imageItems.length > 1) {
      assert.equal(imageItems[1].image_url.url, retrievedImage, 'KB images should come after query image')
    }

    // There should be a label distinguishing KB images from the query
    const kbLabel = userContent.find(item =>
      item.type === 'text' && item.text && item.text.includes('Retrieved evidence image')
    )
    if (imageItems.length > 1) {
      assert.ok(kbLabel, 'Retrieved evidence images must be labeled to distinguish from query image')
    }
  } finally {
    restore()
  }
})

test('POST /api/generate with SUV image and irrelevant NASA retrieval results does not describe Earth/Jupiter', async () => {
  const restore = mockFetch(async (url, opts) => {
    const body = JSON.parse(opts?.body || '{}')
    const sysPrompt = body.messages[0].content
    const userContent = body.messages[1].content

    // Verify that the system prompt instructs the model to prioritize the uploaded image
    const hasVisionPrompt = sysPrompt.includes('uploaded image')
    // Verify the query image is in the content
    const hasQueryImage = userContent.some(item =>
      item.type === 'image_url' && item.image_url?.url === TINY_JPEG
    )

    // Simulate a correct Gemini response that describes the actual image, not the KB
    const answer = hasVisionPrompt && hasQueryImage
      ? 'The uploaded image shows a red off-road SUV parked on a sandy beach under a blue sky.'
      : 'This shows NASA Blue Marble image of Earth [1].'

    return new Response(JSON.stringify({
      choices: [{ message: { content: answer } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'What is in this image?',
      contexts: [
        { modality: 'image', title: 'Blue Marble', content: 'NASA photograph of Earth from space showing continents and oceans.' },
        { modality: 'image', title: 'Great Red Spot', content: 'Jupiter Great Red Spot, a massive anticyclonic storm.' },
        { modality: 'text', title: 'Apollo 11', content: 'Apollo 11 landed on the Moon in 1969.' }
      ],
      queryImage: TINY_JPEG,
      model: 'gemini-3.8-flash'
    }), makeEnv())

    assert.equal(res.status, 200)
    const json = await res.json()

    // The answer must describe the uploaded image, not NASA content
    const answer = json.answer.toLowerCase()
    assert.ok(
      answer.includes('suv') || answer.includes('vehicle') || answer.includes('beach') || answer.includes('sandy'),
      `Answer should describe the uploaded SUV/beach image, got: "${json.answer}"`
    )
    assert.ok(
      !answer.includes('blue marble') && !answer.includes('earth from space') && !answer.includes('great red spot'),
      `Answer must NOT describe NASA images, got: "${json.answer}"`
    )
  } finally {
    restore()
  }
})

test('POST /api/generate rejects oversized queryImage (>5MB)', async () => {
  const restore = mockFetch(async () => {
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Should not reach here.' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    let capturedMessages = null
    const restore2 = mockFetch(async (url, opts) => {
      capturedMessages = JSON.parse(opts?.body || '{}').messages
      return new Response(JSON.stringify({
        choices: [{ message: { content: 'Text-only response [1].' } }]
      }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    })

    try {
      // Create a queryImage >5MB
      const oversizedImage = 'data:image/jpeg;base64,' + 'A'.repeat(6 * 1024 * 1024)
      const res = await app.fetch(generateRequest({
        query: 'What is this?',
        contexts: [{ modality: 'text', title: 'Test', content: 'Test content.' }],
        queryImage: oversizedImage
      }), makeEnv())

      assert.equal(res.status, 200)
      // The query should still work but the oversized image should NOT be in the content
      const userContent = capturedMessages[1].content
      const imageItems = userContent.filter(item => item.type === 'image_url')
      assert.equal(imageItems.length, 0, 'Oversized image must not be included in request')

      // System prompt should fall back to evidence-only mode (no image)
      const sysPrompt = capturedMessages[0].content
      assert.ok(sysPrompt.includes('strictly and ONLY using the verified evidence'),
        'Should fall back to text-only prompt when image is rejected')
    } finally {
      restore2()
    }
  } finally {
    restore()
  }
})

test('POST /api/generate rejects invalid queryImage (not a data URL)', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Text response.' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'Describe this',
      contexts: [],
      queryImage: 'https://example.com/image.jpg' // Not a data URL
    }), makeEnv())

    assert.equal(res.status, 200)
    // Invalid image should be silently ignored; no image_url in content
    const userContent = capturedMessages[1].content
    const imageItems = userContent.filter(item => item.type === 'image_url')
    assert.equal(imageItems.length, 0, 'Non-data-URL queryImage must not be forwarded')
  } finally {
    restore()
  }
})

test('POST /api/generate returns fallback:true on provider failure, not extractive results', async () => {
  const restore = mockFetch(async () => {
    return new Response(JSON.stringify({ error: { message: 'Internal Server Error' } }), {
      status: 500,
      headers: { 'Content-Type': 'application/json' }
    })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'What is in this image?',
      contexts: [{ modality: 'image', title: 'Blue Marble', content: 'Earth from space.' }],
      queryImage: TINY_JPEG
    }), makeEnv())

    assert.equal(res.status, 502)
    const json = await res.json()
    assert.equal(json.fallback, true, 'Provider failure should indicate fallback')
    assert.ok(json.error, 'Error message should be present')
    assert.ok(!json.answer, 'No answer should be returned on provider failure')
  } finally {
    restore()
  }
})

test('POST /api/generate citation provenance: query image answer should not cite unrelated KB evidence', async () => {
  const restore = mockFetch(async (url, opts) => {
    const body = JSON.parse(opts?.body || '{}')
    const sysPrompt = body.messages[0].content

    // If the system prompt is correctly set for image queries, the model
    // should NOT force citations to unrelated evidence
    if (sysPrompt.includes('uploaded image')) {
      return new Response(JSON.stringify({
        choices: [{ message: { content: 'The image shows a red SUV on a sandy beach under a clear sky. No additional information from the knowledge base is relevant to this image.' } }]
      }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }
    // If prompt is wrong (evidence-only), it would wrongly describe NASA
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'This shows the Blue Marble Earth [1] and Great Red Spot [2].' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'What do you see?',
      contexts: [
        { modality: 'image', title: 'Blue Marble', content: 'Earth seen from space.' },
        { modality: 'image', title: 'Great Red Spot', content: 'Giant storm on Jupiter.' }
      ],
      queryImage: TINY_JPEG
    }), makeEnv())

    assert.equal(res.status, 200)
    const json = await res.json()
    // Should not cite [1] or [2] when evidence is unrelated
    assert.ok(!json.answer.includes('[1]') && !json.answer.includes('[2]'),
      `Answer about uploaded image should not cite unrelated NASA evidence. Got: "${json.answer}"`)
  } finally {
    restore()
  }
})

test('POST /api/generate works with image query but empty text — query still goes through', async () => {
  // Per the app, query must be non-empty, so the frontend sends the caption as text
  // Test that a minimal query like the caption text still works with the image
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'I see an uploaded image.' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    const res = await app.fetch(generateRequest({
      query: 'Uploaded image with dominant red, blue features',
      contexts: [],
      queryImage: TINY_JPEG
    }), makeEnv())

    assert.equal(res.status, 200)
    const userContent = capturedMessages[1].content
    const hasImage = userContent.some(item => item.type === 'image_url')
    assert.ok(hasImage, 'Image should be forwarded even with a minimal text query')
  } finally {
    restore()
  }
})

test('POST /api/generate without queryImage field sends text-only content (backward compatibility)', async () => {
  let capturedMessages = null
  const restore = mockFetch(async (url, opts) => {
    capturedMessages = JSON.parse(opts?.body || '{}').messages
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Text answer [1].' } }]
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })

  try {
    // No queryImage field at all — backward compatibility
    const res = await app.fetch(generateRequest({
      query: 'How far is the Moon?',
      contexts: [{ modality: 'text', title: 'Distances', content: 'The Moon is 384,400 km from Earth.' }]
    }), makeEnv())

    assert.equal(res.status, 200)
    const userContent = capturedMessages[1].content
    assert.ok(Array.isArray(userContent))
    const imageItems = userContent.filter(item => item.type === 'image_url')
    assert.equal(imageItems.length, 0, 'No images should be in a text-only request')
  } finally {
    restore()
  }
})
