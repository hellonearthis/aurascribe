import { spawn } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

const MAX_UPLOAD_BYTES = 1024 * 1024 * 1024

interface RawTurn {
  readonly speaker?: string
  readonly text?: string
  readonly start?: string
  readonly end?: string
}

interface RawPart {
  readonly turns?: readonly RawTurn[]
}

interface RawTranscriptJson {
  readonly model?: string
  readonly turns?: readonly RawTurn[]
  readonly parts?: readonly RawPart[]
}

const extensionFromMime = (mime: string): string => {
  const base = mime.split(';')[0].trim().toLowerCase()
  const map: Readonly<Record<string, string>> = {
    'audio/mpeg': '.mp3',
    'audio/mp3': '.mp3',
    'audio/wav': '.wav',
    'audio/x-wav': '.wav',
    'audio/mp4': '.m4a',
    'audio/m4a': '.m4a',
    'audio/x-m4a': '.m4a',
    'audio/aac': '.aac',
    'audio/flac': '.flac',
    'audio/ogg': '.ogg',
    'audio/opus': '.ogg',
    'audio/webm': '.webm',
    'video/webm': '.webm',
    'video/mp4': '.mp4',
  }
  return map[base] ?? '.audio'
}

const parseSrtTimeMs = (stamp: string): number => {
  const match = stamp.trim().match(/^(\d+):(\d{2}):(\d{2}),(\d{3})$/)
  if (!match) return 0
  return (
    Number(match[1]) * 3_600_000 +
    Number(match[2]) * 60_000 +
    Number(match[3]) * 1_000 +
    Number(match[4])
  )
}

const srtToLyrics = (srt: string, title: string, offsetSeconds: number) => {
  const offsetMs = Math.round(offsetSeconds * 1000)
  const blocks = srt.trim().split(/\r?\n\r?\n+/).filter(Boolean)
  const aligned = blocks.flatMap(block => {
    const lines = block.split(/\r?\n/)
    const timing = lines[1] ?? ''
    const [startRaw = '', endRaw = ''] = timing.split('-->')
    const text = lines.slice(2).join(' ').trim()
    if (!text || !startRaw.trim() || !endRaw.trim()) return []
    const start_ms = parseSrtTimeMs(startRaw) + offsetMs
    const end_ms = Math.max(start_ms + 100, parseSrtTimeMs(endRaw) + offsetMs)
    return [{ text, start_ms, end_ms, section: 'Lyrics' }]
  })
  return {
    title,
    bpm: 'Unknown',
    key: 'Unknown',
    mood: 'Unknown',
    sections: [{ label: 'Lyrics', lines: aligned.map(line => line.text) }],
    words: aligned.map(({ text, start_ms, end_ms }) => ({ text, start_ms, end_ms })),
    aligned,
  }
}

const rawJsonToChunk = (raw: RawTranscriptJson, offsetSeconds: number) => {
  const sourceTurns = raw.turns ?? (raw.parts ?? []).flatMap(part => part.turns ?? [])
  const turns = sourceTurns
    .filter(turn => (turn.text ?? '').trim().length > 0)
    .map(turn => ({
      speaker: turn.speaker || 'Speaker 1',
      text: (turn.text ?? '').trim(),
      ...(turn.start ? { start: turn.start } : {}),
      ...(turn.end ? { end: turn.end } : {}),
    }))
  return {
    model: raw.model || 'whisper:large-v3-turbo',
    offsetSeconds,
    turns,
    words: [],
    names: {},
  }
}

const readHeader = (req: IncomingMessage, name: string): string => {
  const value = req.headers[name.toLowerCase()]
  const text = Array.isArray(value) ? value[0] : value
  return text ? decodeURIComponent(text) : ''
}

const readBody = (req: IncomingMessage, maxBytes: number): Promise<Buffer> =>
  new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    const state = { total: 0, failed: false }
    req.on('data', (chunk: Buffer) => {
      if (state.failed) return
      const next = state.total + chunk.length
      if (next > maxBytes) {
        state.failed = true
        chunks.length = 0
        reject(new Error('File exceeds the local 1 GiB limit.'))
        return
      }
      state.total = next
      chunks.push(chunk)
    })
    req.on('end', () => {
      if (!state.failed) resolve(Buffer.concat(chunks))
    })
    req.on('error', err => {
      if (!state.failed) reject(err)
    })
  })

const PROGRESS_PREFIX = 'AURASCRIBE_PROGRESS '

const runAurascribe = (
  args: readonly string[],
  signal?: { readonly aborted: boolean; onAbort: (fn: () => void) => void },
  onProgress?: (event: { readonly completed: number; readonly total: number; readonly stage?: string }) => void,
): Promise<string> =>
  new Promise((resolve, reject) => {
    const { GEMINI_API_KEY: _g, GOOGLE_API_KEY: _gg, ...cleanEnv } = process.env
    const child = spawn('aurascribe', [...args], {
      env: cleanEnv,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    const stdout: Buffer[] = []
    const stderrLines: string[] = []
    const lineState = { remainder: '' }
    if (signal) {
      signal.onAbort(() => {
        if (!child.killed) child.kill()
      })
    }
    child.stdout.on('data', (chunk: Buffer) => stdout.push(chunk))
    child.stderr.on('data', (chunk: Buffer) => {
      const text = lineState.remainder + chunk.toString('utf8')
      const lines = text.split(/\r?\n/)
      lineState.remainder = lines.pop() ?? ''
      for (const line of lines) {
        if (line.startsWith(PROGRESS_PREFIX)) {
          try {
            const parsed = JSON.parse(line.slice(PROGRESS_PREFIX.length))
            onProgress?.(parsed)
          } catch {
            stderrLines.push(line)
          }
        } else if (line.trim()) {
          stderrLines.push(line)
        }
      }
    })
    child.on('error', reject)
    child.on('close', code => {
      if (signal?.aborted) {
        reject(new Error('Canceled.'))
      } else if (code === 0) {
        resolve(Buffer.concat(stdout).toString('utf8'))
      } else {
        const message = stderrLines.join('\n').trim() || `aurascribe exited with code ${code}`
        reject(new Error(message))
      }
    })
  })

const writeNdjson = (res: ServerResponse, payload: unknown) => {
  if (!res.writableEnded && !res.destroyed) {
    res.write(`${JSON.stringify(payload)}\n`)
  }
}

const sendJson = (res: ServerResponse, status: number, body: unknown) => {
  res.statusCode = status
  res.setHeader('content-type', 'application/json')
  res.setHeader('cache-control', 'no-store')
  res.end(JSON.stringify(body))
}

const localWhisperPlugin = (): Plugin => ({
  name: 'aurascribe-local-whisper',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use(async (req, res, next) => {
      const url = (req.url ?? '').split('?')[0]
      if (req.method === 'GET' && (url === '/ffmpeg.js' || url === '/wasm/core.js')) {
        const asset = resolve(server.config.publicDir, url.slice(1))
        try {
          const content = readFileSync(asset)
          res.statusCode = 200
          res.setHeader('content-type', 'text/javascript; charset=utf-8')
          res.setHeader('cache-control', 'no-store')
          res.end(content)
        } catch {
          next()
        }
        return
      }
      if (url === '/api/local/health' && req.method === 'GET') {
        sendJson(res, 200, { ok: true, backend: 'whisper' })
        return
      }
      if (req.method !== 'POST' || (url !== '/api/local/transcribe' && url !== '/api/local/lyrics')) {
        next()
        return
      }

      const workDir = mkdtempSync(join(tmpdir(), 'aurascribe-web-'))
      req.setTimeout(0)
      res.setTimeout(0)
      const stream = req.headers['x-aurascribe-stream'] === '1'
      const abortState = { aborted: false, listeners: [] as Array<() => void> }
      const abortSignal = {
        get aborted() { return abortState.aborted },
        onAbort(fn: () => void) {
          if (abortState.aborted) fn()
          else abortState.listeners.push(fn)
        },
      }
      res.on('close', () => {
        if (!res.writableEnded) {
          abortState.aborted = true
          abortState.listeners.forEach(fn => fn())
        }
      })
      try {
        const mime = req.headers['content-type'] ?? 'audio/mpeg'
        const body = await readBody(req, MAX_UPLOAD_BYTES)
        if (!body.length) {
          sendJson(res, 400, { error: 'Empty audio upload.' })
          return
        }
        const filePath = join(workDir, `input${extensionFromMime(mime)}`)
        writeFileSync(filePath, body)
        const offsetSeconds = Number(readHeader(req, 'x-aurascribe-offset') || '0') || 0
        const title = readHeader(req, 'x-aurascribe-title') || 'Recording'

        if (stream) {
          res.statusCode = 200
          res.setHeader('content-type', 'application/x-ndjson; charset=utf-8')
          res.setHeader('cache-control', 'no-store')
          res.flushHeaders()
        }

        const onProgress = stream
          ? (event: { readonly completed: number; readonly total: number; readonly stage?: string }) =>
              writeNdjson(res, { type: 'progress', ...event })
          : undefined

        if (url === '/api/local/transcribe') {
          const speakers = readHeader(req, 'x-aurascribe-speakers')
          const language = readHeader(req, 'x-aurascribe-language')
          const args = [
            'transcribe',
            '--backend', 'whisper',
            '--format', 'json',
            '--timestamps',
            '--out', '-',
            ...(speakers ? ['--speakers', speakers] : []),
            ...(language ? ['--language', language] : []),
            '--',
            filePath,
          ]
          const output = await runAurascribe(args, abortSignal, onProgress)
          const raw = JSON.parse(output) as RawTranscriptJson
          const result = rawJsonToChunk(raw, offsetSeconds)
          if (stream) {
            writeNdjson(res, { type: 'result', data: result })
            res.end()
          } else {
            sendJson(res, 200, result)
          }
          return
        }

        const args = [
          'lyrics',
          '--backend', 'whisper',
          '--format', 'srt',
          '--out', '-',
          '--',
          filePath,
        ]
        const srt = await runAurascribe(args, abortSignal, onProgress)
        const result = srtToLyrics(srt, title, offsetSeconds)
        if (stream) {
          writeNdjson(res, { type: 'result', data: result })
          res.end()
        } else {
          sendJson(res, 200, result)
        }
      } catch (err) {
        if (abortState.aborted) return
        const detail = err instanceof Error ? err.message : 'Local Whisper request failed.'
        if (stream && res.headersSent) {
          writeNdjson(res, { type: 'error', error: detail })
          res.end()
        } else {
          sendJson(res, 500, { error: detail })
        }
      } finally {
        rmSync(workDir, { recursive: true, force: true })
      }
    })
  },
})

export default defineConfig({
  plugins: [react(), localWhisperPlugin()],
  optimizeDeps: { exclude: ['@ffmpeg/ffmpeg', '@ffmpeg/core'] },
  worker: { format: 'es' },
})
