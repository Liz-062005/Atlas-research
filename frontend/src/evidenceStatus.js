export function documentEvidencePresentation(status) {
  switch (status) {
    case 'supported': return { label: 'Supported by uploaded documents', abstentionMessage: '' }
    case 'partially_supported': return { label: 'Partially supported by uploaded documents', abstentionMessage: '' }
    case 'insufficient_evidence': return { label: 'Insufficient evidence', abstentionMessage: 'Insufficient evidence in the uploaded documents to answer this question.' }
    default: return null
  }
}
