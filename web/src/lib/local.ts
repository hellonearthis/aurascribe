import type { Progress } from '../jobs'
import type { AudioChunk, Lyrics, TranscribedChunk, TranscribeOptions } from './types'

type Report = (progress: Progress) => void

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

const formatDuration = (seconds: number): string => {
  const whole = Math.max(0, Math.round(seconds))
  const h = Math.floor(whole / 3600)
  const m = Math.floor((whole % 3600) / 60)
  const s = whole % 60
  if (h > 0) return `${h}h ${m}m`
  if (m > 0) return `${m}m ${String(s).padStart(2, '0')}s`
  return `${s}s`
}

const formatProgressMessage = (
  completed: number,
  total: number,
  stage: string | undefined,
  startedAtMs: number,
): string => {
  const elapsedSec = (Date.now() - startedAtMs) / 1000
  if (!total || stage === 'preparing') {
    return `Preparing and chunking audio locally… (${formatDuration(elapsedSec)} elapsed)`
  }
  const etaPart = completed > 0 && completed < total
    ? ` · ~${formatDuration((elapsedSec / completed) * (total - completed))} left`
    : ''
  return `${completed} of ${total} parts complete · ${formatDuration(elapsedSec)} elapsed${etaPart}`
}

const buildHeaders = (chunk: AudioChunk, options?: TranscribeOptions): Readonly<Record<string, string>> => ({
  'content-type': chunk.mimeType || 'audio/mpeg',
  'x-aurascribe-offset': String(chunk.offsetSeconds || 0),
  'x-aurascribe-stream': '1',
  ...(options?.title ? { 'x-aurascribe-title': encodeURIComponent(options.title) } : {}),
  ...(options?.speakers?.length ? { 'x-aurascribe-speakers': encodeURIComponent(options.speakers.join(',')) } : {}),
  ...(options?.languageCodes?.length ? { 'x-aurascribe-language': encodeURIComponent(options.languageCodes.join(',')) } : {}),
})

type StreamEvent<T> =
  | { readonly type: 'progress'; readonly completed: number; readonly total: number; readonly stage?: string }
  | { readonly type: 'result'; readonly data: T }
  | { readonly type: 'error'; readonly error: string }

async function postLocal<T>(
  endpoint: string,
  chunk: AudioChunk,
  options?: TranscribeOptions,
  report?: Report,
): Promise<T> {
  const startedAtMs = Date.now()
  report?.({ message: 'Uploading audio to local Whisper…' })
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: buildHeaders(chunk, options),
    body: chunk.blob,
    signal: options?.signal,
    cache: 'no-store',
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => ({})) as { readonly error?: string }
    throw new Error(payload.error || 'Local Whisper transcription failed.')
  }
  const contentType = response.headers.get('content-type') ?? ''
  if (!contentType.includes('application/x-ndjson') || !response.body) {
    return response.json() as Promise<T>
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  const state = { remainder: '', result: undefined as T | undefined }
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    const text = state.remainder + decoder.decode(value, { stream: true })
    const lines = text.split('\n')
    state.remainder = lines.pop() ?? ''
    for (const line of lines) {
      if (!line.trim()) continue
      const event = JSON.parse(line) as StreamEvent<T>
      if (event.type === 'progress') {
        report?.({
          message: formatProgressMessage(event.completed, event.total, event.stage, startedAtMs),
          completed: event.total > 0 ? event.completed : undefined,
          total: event.total > 0 ? event.total : undefined,
        })
      } else if (event.type === 'error') {
        throw new Error(event.error || 'Local Whisper transcription failed.')
      } else if (event.type === 'result') {
        state.result = event.data
      }
    }
  }
  if (state.result === undefined) {
    throw new Error('Local Whisper stream ended before returning a result.')
  }
  return state.result
}

export function transcribeAudioChunkLocal(
  chunk: AudioChunk,
  options?: TranscribeOptions,
  report?: Report,
): Promise<TranscribedChunk> {
  return postLocal<TranscribedChunk>('/api/local/transcribe', chunk, options, report)
}

export function transcribeLyricsLocal(
  chunk: AudioChunk,
  options?: TranscribeOptions,
  report?: Report,
): Promise<Lyrics> {
  return postLocal<Lyrics>('/api/local/lyrics', chunk, options, report)
}
