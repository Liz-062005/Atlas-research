import assert from 'node:assert/strict'
import test from 'node:test'
import { citationHref } from './citations.js'

test('web citation resolves directly to its retrieved source URL', () => {
  const sources = [{ id: 'S1', url: 'https://arxiv.org/abs/2401.12345' }]
  assert.equal(citationHref('S1', sources), 'https://arxiv.org/abs/2401.12345')
})

test('document and unknown citations retain source-panel navigation', () => {
  const sources = [{ id: 'D1', url: null }]
  assert.equal(citationHref('D1', sources), '#source-D1')
  assert.equal(citationHref('S2', sources), '#source-S2')
})
