export function citationHref(sourceId, sources = []) {
  const source = sources.find((item) => item.id === sourceId)
  return source?.url || `#source-${sourceId}`
}
