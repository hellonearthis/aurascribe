import type { AudioChunk, Lyrics, TranscribedChunk, TranscribeOptions } from './types'

export async function checkLocalWhisper(signal?: AbortSignal): Promise<boolean> {
  try {
    const response = await fetch('/api/local/health', { cache: 'no-store', signal })
    if (!response.ok) return false
    const data = await response.json() as { readonly ok?: boolean }
    return data.ok === true
  } catch {
    return false
  }
}

const buildHeaders = (chunk: AudioChunk, options?: TranscribeOptions): Readonly<Record<string, string>> => ({
  'content-type': chunk.mimeType || 'audio/mpeg',
  'x-aurascribe-offset': String(chunk.offsetSeconds || 0),
  ...(options?.title ? { 'x-aurascribe-title': encodeURIComponent(options.title) } : {}),
  ...(options?.speakers?.length ? { 'x-aurascribe-speakers': encodeURIComponent(options.speakers.join(',')) } : {}),
  ...(options?.languageCodes?.length ? { 'x-aurascribe-language': encodeURIComponent(options.languageCodes.join(',')) } : {}),
})

async function postLocal<T>(endpoint: string, chunk: AudioChunk, options?: TranscribeOptions): Promise<T> {
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: buildHeaders(chunk, options),
    body: chunk.blob,
    signal: options?.signal,
    cache: 'no-store',
  })
  const payload = await response.json().catch(() => ({})) as T & { readonly error?: string }
  if (!response.ok) {
    throw new Error(payload.error || 'Local Whisper transcription failed.')
  }
  return payload
}

export function transcribeAudioChunkLocal(
  chunk: AudioChunk,
  options?: TranscribeOptions,
): Promise<TranscribedChunk> {
  return postLocal<TranscribedChunk>('/api/local/transcribe', chunk, options)
}

export function transcribeLyricsLocal(
  chunk: AudioChunk,
  options?: TranscribeOptions,
): Promise<Lyrics> {
  return postLocal<Lyrics>('/api/local/lyrics', chunk, options)
}
