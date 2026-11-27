import assert from 'node:assert/strict'
import test from 'node:test'
import { documentEvidencePresentation } from './evidenceStatus.js'

test('frontend labels supported, partial, and insufficient document evidence', () => {
  assert.deepEqual(documentEvidencePresentation('supported'), { label: 'Supported by uploaded documents', abstentionMessage: '' })
  assert.deepEqual(documentEvidencePresentation('partially_supported'), { label: 'Partially supported by uploaded documents', abstentionMessage: '' })
  assert.deepEqual(documentEvidencePresentation('insufficient_evidence'), {
    label: 'Insufficient evidence',
    abstentionMessage: 'Insufficient evidence in the uploaded documents to answer this question.',
  })
  assert.equal(documentEvidencePresentation('unknown'), null)
})
