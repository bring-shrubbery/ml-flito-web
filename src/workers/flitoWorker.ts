/// <reference lib="WebWorker" />

import * as ort from 'onnxruntime-web/webgpu'

import { MODEL_MANIFEST_NAME } from '../lib/flitoConstants'
import {
  buildGaussianPly,
  capGaussianRows,
  compactGaussianRows,
  gaussianLayout,
  opacityToLogit,
} from '../lib/flitoPly'
import type {
  LoadModelRequestPayload,
  LoadModelResult,
  RemoveBackgroundRequestPayload,
  RemoveBackgroundResult,
  RunInferenceRequestPayload,
  WorkerInferenceResult,
  WorkerMessage,
  WorkerReply,
  WorkerRequest,
  WorkerStage,
} from './messages'

// FLiTo is a pipeline of networks, exported as many small ONNX parts (scripts/export_flito_onnx.py).
// This worker downloads them once into Cache Storage, then for each image runs them one after
// another, creating and releasing one session at a time so memory stays bounded:
//
//   dino_*   image            -> conditioning tokens
//   dit_*    noise + tokens   -> LiTo latent tokens (one mean-flow step)
//   voxel    latent           -> sparse-structure latent
//   occ      latent           -> 64^3 occupancy
//   gs_*     latent + voxels  -> 3D Gaussians (windowed attention orchestrated below)
//
// scripts/run_flito_onnx.py is the same orchestration in Python.

const workerScope = self as DedicatedWorkerGlobalScope

const MODEL_CACHE_NAME = 'flito-web-models-v1'
/** Voxel queries per embed / cross-attention / head run (fixed so shaders compile once). */
const QUERY_CHUNK = 2048
/** Upper bound on windows * tokens^2 in one self-attention run. */
const WINDOW_BUDGET = 1 << 23
/** Padded window sizes; a window holds at most 8^3 voxels. */
const WINDOW_LENGTHS = [32, 64, 128, 256, 512]
const MAX_WINDOWS = 256

// Everything heavy runs on WebGPU; the WASM side only hosts the runtime and a few shape ops.
// Single-threaded on purpose: with ONNX Runtime Web 1.31 a threaded start-up never finished
// creating a session on a cross-origin-isolated page.
ort.env.wasm.numThreads = 1
ort.env.wasm.simd = true
const ortBaseUrl = new URL(`${import.meta.env.BASE_URL}ort/`, self.location.origin).href
ort.env.wasm.wasmPaths = {
  mjs: new URL('ort-wasm-simd-threaded.asyncify.mjs', ortBaseUrl).href,
  wasm: new URL('ort-wasm-simd-threaded.asyncify.wasm', ortBaseUrl).href,
}

interface PartEntry {
  file: string
  bytes: number
  sha256?: string
  inputs: string[]
  outputs: string[]
}

interface Manifest {
  format: number
  model: string
  total_bytes: number
  meta: {
    image_size: number
    num_latent: number
    dim_latent: number
    grid_size: number
    dim_query: number
    gaussians_per_voxel: number
    gaussian_dims: number
    sh_degree: number
    window_voxels: number
    window_shift_voxels: number
  }
  stages: {
    dino: PartEntry[]
    dit: PartEntry[]
    voxel: PartEntry[]
    gs: { embed: PartEntry; cross: PartEntry[]; self: PartEntry[][]; head: PartEntry }
  }
}

interface LoadedModel {
  baseUrl: string
  manifest: Manifest
  backend: 'webgpu' | 'wasm'
}

let loaded: Promise<LoadedModel> | null = null
let loadedBaseUrl: string | null = null

function postMessageSafe(message: WorkerMessage, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    workerScope.postMessage(message, transfer)
    return
  }
  workerScope.postMessage(message)
}

function postStatus(stage: WorkerStage, message: string, requestId?: string, progress?: number): void {
  postMessageSafe({ type: 'status', stage, message, requestId, progress })
}

function postError(requestId: string, error: unknown): void {
  const text = error instanceof Error ? error.message : String(error)
  const reply: WorkerReply = { type: 'reply', requestId, ok: false, error: text, superseded: error instanceof SupersededError }
  postMessageSafe(reply)
}

// ---------------------------------------------------------------------------
// One job at a time
// ---------------------------------------------------------------------------
//
// ONNX Runtime's WebGPU build suspends its WebAssembly stack while it waits for the GPU. A second
// call entering the runtime during that wait corrupts it ("memory access out of bounds", failed
// buffer downloads). So requests run strictly one after another, and a generation that a newer
// image or generation has made pointless stops at its next step instead of holding up the queue.

class SupersededError extends Error {
  constructor() {
    super('Replaced by a newer request.')
    this.name = 'SupersededError'
  }
}

let jobQueue: Promise<void> = Promise.resolve()
let nextJobSeq = 0
/** Sequence number of the job that is running. */
let activeJobSeq = 0
/** Sequence number of the newest image/generation job received. */
let newestWorkSeq = 0

/** Throws when the running job has been replaced by a newer one. Call between GPU runs. */
function throwIfSuperseded(): void {
  if (activeJobSeq < newestWorkSeq) throw new SupersededError()
}

/** Run a part, naming it in any error so a failure can be traced to a file. */
async function runSession(
  session: ort.InferenceSession,
  part: PartEntry,
  feeds: Record<string, ort.Tensor>,
): Promise<ort.InferenceSession.OnnxValueMapType> {
  throwIfSuperseded()
  try {
    return await session.run(feeds)
  } catch (error) {
    throw new Error(`${part.file} failed: ${error instanceof Error ? error.message : String(error)}`)
  }
}

function formatMegabytes(bytes: number): string {
  return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`
}

// ---------------------------------------------------------------------------
// Model files
// ---------------------------------------------------------------------------

function allParts(manifest: Manifest): PartEntry[] {
  const { dino, dit, voxel, gs } = manifest.stages
  return [...dino, ...dit, ...voxel, gs.embed, ...gs.cross, ...gs.self.flat(), gs.head]
}

function partUrl(baseUrl: string, part: PartEntry): string {
  const url = new URL(part.file, baseUrl)
  // The hash keys the cache entry to this exact export and busts stale CDN copies.
  if (part.sha256) url.searchParams.set('v', part.sha256)
  return url.href
}

async function openModelCache(): Promise<Cache | null> {
  try {
    return await caches.open(MODEL_CACHE_NAME)
  } catch {
    return null
  }
}

async function readCached(cache: Cache | null, url: string, expectedBytes: number): Promise<ArrayBuffer | null> {
  if (!cache) return null
  try {
    const hit = await cache.match(url)
    if (!hit) return null
    const buffer = await hit.arrayBuffer()
    if (buffer.byteLength === expectedBytes) return buffer
    await cache.delete(url)
  } catch {
    // Fall through to the network.
  }
  return null
}

async function download(url: string, expectedBytes: number, onBytes: (delta: number) => void): Promise<ArrayBuffer> {
  const response = await fetch(url)
  if (!response.ok || !response.body) {
    throw new Error(`Could not download ${url} (HTTP ${response.status}).`)
  }
  const reader = response.body.getReader()
  const buffer = new Uint8Array(expectedBytes)
  let received = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (received + value.byteLength > expectedBytes) {
      throw new Error(`${url} is larger than the manifest says. Re-export or re-upload the model files.`)
    }
    buffer.set(value, received)
    received += value.byteLength
    onBytes(value.byteLength)
  }
  if (received !== expectedBytes) {
    throw new Error(`${url} is ${received} bytes, expected ${expectedBytes}. Re-export or re-upload the model files.`)
  }
  return buffer.buffer
}

/** Whether a part is already in Cache Storage, judged by its stored size (no body read). */
async function isCached(cache: Cache | null, url: string, expectedBytes: number): Promise<boolean> {
  if (!cache) return false
  try {
    const hit = await cache.match(url)
    return Number(hit?.headers.get('Content-Length')) === expectedBytes
  } catch {
    return false
  }
}

/** Bytes of one part: from Cache Storage when possible, otherwise the network (and then cached). */
async function partBytes(
  model: Pick<LoadedModel, 'baseUrl'>,
  part: PartEntry,
  cache: Cache | null,
  onBytes: (delta: number) => void = () => undefined,
): Promise<ArrayBuffer> {
  const url = partUrl(model.baseUrl, part)
  const cached = await readCached(cache, url, part.bytes)
  if (cached) {
    onBytes(part.bytes)
    return cached
  }
  const buffer = await download(url, part.bytes, onBytes)
  if (cache) {
    try {
      await cache.put(url, new Response(buffer, { headers: { 'Content-Length': String(buffer.byteLength) } }))
    } catch {
      // Storage quota exceeded or unavailable: keep going, the part is re-downloaded when needed.
    }
  }
  return buffer
}

async function detectBackend(): Promise<'webgpu' | 'wasm'> {
  const gpu = (self.navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown | null> } }).gpu
  if (!gpu) return 'wasm'
  try {
    return (await gpu.requestAdapter()) ? 'webgpu' : 'wasm'
  } catch {
    return 'wasm'
  }
}

async function loadModel(baseUrl: string, requestId?: string): Promise<LoadedModel> {
  postStatus('loading-model', 'Reading model manifest…', requestId, 0)
  const manifestUrl = new URL(MODEL_MANIFEST_NAME, baseUrl).href
  const response = await fetch(manifestUrl, { cache: 'no-cache' })
  if (!response.ok) {
    throw new Error(
      `Could not load ${manifestUrl} (HTTP ${response.status}). Export the model with scripts/export_flito_onnx.py or set VITE_FLITO_MODEL_BASE_URL.`,
    )
  }
  const manifest = (await response.json()) as Manifest
  if (manifest.format !== 1 || !manifest.stages?.dit?.length || !manifest.stages?.gs?.head) {
    throw new Error(`${manifestUrl} is not a complete FLiTo web export.`)
  }

  const backend = await detectBackend()
  const parts = allParts(manifest)
  const total = parts.reduce((sum, part) => sum + part.bytes, 0)
  const cache = await openModelCache()
  let done = 0
  let lastPost = 0
  const report = (delta: number) => {
    done += delta
    const now = performance.now()
    if (now - lastPost < 100 && done < total) return
    lastPost = now
    postStatus(
      'loading-model',
      `Downloading model ${formatMegabytes(done)} / ${formatMegabytes(total)}`,
      requestId,
      total > 0 ? done / total : 0,
    )
  }
  // One at a time: the buffers are only needed long enough to land in Cache Storage.
  for (const part of parts) {
    if (await isCached(cache, partUrl(baseUrl, part), part.bytes)) report(part.bytes)
    else await partBytes({ baseUrl }, part, cache, report)
  }
  return { baseUrl, manifest, backend }
}

function getModel(baseUrl: string, requestId?: string): Promise<LoadedModel> {
  const resolved = new URL(baseUrl, self.location.href).href
  if (loaded && loadedBaseUrl === resolved) return loaded
  const promise = loadModel(resolved, requestId)
  loaded = promise
  loadedBaseUrl = resolved
  // Drop a failed load so the user can retry.
  promise.catch(() => {
    if (loaded === promise) {
      loaded = null
      loadedBaseUrl = null
    }
  })
  return promise
}

// ---------------------------------------------------------------------------
// Running parts
// ---------------------------------------------------------------------------

async function createSession(model: LoadedModel, part: PartEntry, cache: Cache | null): Promise<ort.InferenceSession> {
  throwIfSuperseded()
  const bytes = new Uint8Array(await partBytes(model, part, cache))
  try {
    return await ort.InferenceSession.create(bytes, {
      executionProviders: model.backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
      graphOptimizationLevel: 'all',
    })
  } catch (error) {
    throw new Error(`Could not start ${part.file}: ${error instanceof Error ? error.message : String(error)}`)
  }
}

function floatData(tensor: ort.Tensor, name: string): Float32Array {
  if (!(tensor.data instanceof Float32Array)) {
    throw new Error(`Expected '${name}' to be a float32 tensor.`)
  }
  return tensor.data
}

/** Run parts in order. Each reads its inputs from `values` and writes its outputs back. */
async function runChain(
  model: LoadedModel,
  parts: PartEntry[],
  values: Map<string, ort.Tensor>,
  cache: Cache | null,
  onPart: (index: number, count: number) => void,
): Promise<void> {
  for (let index = 0; index < parts.length; index += 1) {
    const part = parts[index]
    onPart(index, parts.length)
    const session = await createSession(model, part, cache)
    try {
      const feeds: Record<string, ort.Tensor> = {}
      for (const name of part.inputs) {
        const tensor = values.get(name)
        if (!tensor) throw new Error(`${part.file} needs '${name}', which no earlier part produced.`)
        feeds[name] = tensor
      }
      const outputs = await runSession(session, part, feeds)
      for (const name of part.outputs) {
        const tensor = outputs[name]
        if (!tensor) throw new Error(`${part.file} did not produce '${name}'.`)
        values.set(name, tensor)
      }
    } finally {
      await session.release()
    }
  }
}

/** Standard-normal noise from a seed (mulberry32 + Box–Muller), so a seed reproduces a result. */
function gaussianNoise(count: number, seed: number): Float32Array {
  let state = (Math.floor(seed) >>> 0) + 0x9e3779b9
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const out = new Float32Array(count)
  for (let i = 0; i < count; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()))
    const angle = 2 * Math.PI * uniform()
    out[i] = radius * Math.cos(angle)
    if (i + 1 < count) out[i + 1] = radius * Math.sin(angle)
  }
  return out
}

/** Occupancy logits (z, y, x) -> voxel indices (ix, iy, iz) of the occupied cells. */
function occupiedVoxels(logits: Float32Array, grid: number): Int32Array {
  let count = 0
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] >= 0) count += 1 // sigmoid(logit) >= 0.5
  }
  const ijk = new Int32Array(count * 3)
  let o = 0
  for (let ix = 0; ix < grid; ix += 1) {
    for (let iy = 0; iy < grid; iy += 1) {
      for (let iz = 0; iz < grid; iz += 1) {
        if (logits[(iz * grid + iy) * grid + ix] >= 0) {
          ijk[o] = ix
          ijk[o + 1] = iy
          ijk[o + 2] = iz
          o += 3
        }
      }
    }
  }
  return ijk
}

/**
 * Group voxels into the decoder's self-attention windows (`windowVoxels`^3 cells, offset by `shift`)
 * and pack them into padded batches. Each batch is a (windows x length) matrix of voxel indices,
 * -1 where padded.
 */
function windowBatches(
  ijk: Int32Array,
  windowVoxels: number,
  shift: number,
): { index: Int32Array; windows: number; length: number }[] {
  const count = ijk.length / 3
  const groups = new Map<number, number[]>()
  for (let i = 0; i < count; i += 1) {
    const cx = Math.floor((ijk[i * 3] + shift) / windowVoxels)
    const cy = Math.floor((ijk[i * 3 + 1] + shift) / windowVoxels)
    const cz = Math.floor((ijk[i * 3 + 2] + shift) / windowVoxels)
    const key = cx + 1024 * (cy + 1024 * cz)
    const members = groups.get(key)
    if (members) members.push(i)
    else groups.set(key, [i])
  }
  const windows = [...groups.values()].sort((a, b) => b.length - a.length)

  const batches: { index: Int32Array; windows: number; length: number }[] = []
  let position = 0
  while (position < windows.length) {
    const size = windows[position].length
    const bucket = WINDOW_LENGTHS.findIndex((length) => length >= size)
    if (bucket < 0) throw new Error(`Attention window with ${size} voxels exceeds the supported size.`)
    const length = WINDOW_LENGTHS[bucket]
    const floor = bucket === 0 ? 0 : WINDOW_LENGTHS[bucket - 1]
    const capacity = Math.min(MAX_WINDOWS, Math.floor(WINDOW_BUDGET / (length * length)))
    let end = position
    while (end < windows.length && end - position < capacity && windows[end].length > floor) end += 1
    // Round the batch up to a power of two so only a handful of tensor shapes ever occur.
    let padded = 1
    while (padded < end - position) padded *= 2
    const index = new Int32Array(padded * length).fill(-1)
    for (let row = 0; row < end - position; row += 1) {
      index.set(windows[position + row], row * length)
    }
    batches.push({ index, windows: padded, length })
    position = end
  }
  return batches
}

interface DecodeOptions {
  shDegree: number
  opacityThreshold: number
  maxGaussians: number
}

async function decodeGaussians(
  model: LoadedModel,
  latent: ort.Tensor,
  ijk: Int32Array,
  options: DecodeOptions,
  cache: Cache | null,
  onStep: (done: number, total: number, label: string) => void,
): Promise<{ chunks: Float32Array[]; layout: ReturnType<typeof gaussianLayout> }> {
  const { meta, stages } = model.manifest
  const stage = stages.gs
  const count = ijk.length / 3
  const dim = meta.dim_query
  const voxelWidth = 2 / meta.grid_size

  const coord = new Float32Array(count * 3)
  for (let i = 0; i < coord.length; i += 1) coord[i] = (ijk[i] + 0.5) * voxelWidth - 1
  const latentTokens = new ort.Tensor('float32', floatData(latent, 'latent'), [meta.num_latent, meta.dim_latent])

  const chunkStarts: number[] = []
  for (let start = 0; start < count; start += QUERY_CHUNK) chunkStarts.push(start)
  const paddedChunk = (source: Float32Array, start: number, width: number): Float32Array => {
    const out = new Float32Array(QUERY_CHUNK * width)
    out.set(source.subarray(start * width, Math.min(count, start + QUERY_CHUNK) * width))
    return out
  }

  const totalSteps = 2 + stage.cross.length * 2
  let step = 0
  let query = new Float32Array(count * dim)

  onStep(step, totalSteps, 'placing voxel queries')
  let session = await createSession(model, stage.embed, cache)
  try {
    for (const start of chunkStarts) {
      const out = await runSession(session, stage.embed, {
        coord: new ort.Tensor('float32', paddedChunk(coord, start, 3), [QUERY_CHUNK, 3]),
      })
      const rows = Math.min(count, start + QUERY_CHUNK) - start
      query.set(floatData(out.query, 'query').subarray(0, rows * dim), start * dim)
    }
  } finally {
    await session.release()
  }
  step += 1

  for (let block = 0; block < stage.cross.length; block += 1) {
    const label = `block ${block + 1}/${stage.cross.length}`
    onStep(step, totalSteps, label)
    session = await createSession(model, stage.cross[block], cache)
    try {
      for (const start of chunkStarts) {
        const out = await runSession(session, stage.cross[block], {
          query: new ort.Tensor('float32', paddedChunk(query, start, dim), [QUERY_CHUNK, dim]),
          latent: latentTokens,
        })
        const rows = Math.min(count, start + QUERY_CHUNK) - start
        query.set(floatData(out.query_out, 'query_out').subarray(0, rows * dim), start * dim)
      }
    } finally {
      await session.release()
    }
    step += 1

    onStep(step, totalSteps, label)
    for (let layer = 0; layer < stage.self[block].length; layer += 1) {
      const batches = windowBatches(ijk, meta.window_voxels, (layer % 2) * meta.window_shift_voxels)
      const next = new Float32Array(query)
      session = await createSession(model, stage.self[block][layer], cache)
      try {
        for (const batch of batches) {
          const tokens = batch.windows * batch.length
          const cells = new Float32Array(tokens * dim)
          const mask = new Float32Array(tokens)
          for (let t = 0; t < tokens; t += 1) {
            const voxel = batch.index[t]
            if (voxel < 0) continue
            mask[t] = 1
            cells.set(query.subarray(voxel * dim, (voxel + 1) * dim), t * dim)
          }
          const out = await runSession(session, stage.self[block][layer], {
            cells: new ort.Tensor('float32', cells, [batch.windows, batch.length, dim]),
            mask: new ort.Tensor('float32', mask, [batch.windows, batch.length]),
          })
          const result = floatData(out.cells_out, 'cells_out')
          for (let t = 0; t < tokens; t += 1) {
            const voxel = batch.index[t]
            if (voxel >= 0) next.set(result.subarray(t * dim, (t + 1) * dim), voxel * dim)
          }
        }
      } finally {
        await session.release()
      }
      query = next
    }
    step += 1
  }

  onStep(step, totalSteps, 'reading out Gaussians')
  const layout = gaussianLayout(meta.gaussian_dims, Math.min(options.shDegree, meta.sh_degree))
  const minLogit = opacityToLogit(options.opacityThreshold)
  let chunks: Float32Array[] = []
  session = await createSession(model, stage.head, cache)
  try {
    for (const start of chunkStarts) {
      const out = await runSession(session, stage.head, {
        query: new ort.Tensor('float32', paddedChunk(query, start, dim), [QUERY_CHUNK, dim]),
        coord: new ort.Tensor('float32', paddedChunk(coord, start, 3), [QUERY_CHUNK, 3]),
      })
      const rows = (Math.min(count, start + QUERY_CHUNK) - start) * meta.gaussians_per_voxel
      chunks.push(compactGaussianRows(floatData(out.gaussians, 'gaussians'), rows, layout, minLogit))
    }
  } finally {
    await session.release()
  }
  chunks = capGaussianRows(chunks, layout, options.maxGaussians)
  return { chunks, layout }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

async function handleLoadModel(requestId: string, payload: LoadModelRequestPayload): Promise<void> {
  const model = await getModel(payload.modelBaseUrl, requestId)
  const result: LoadModelResult = {
    modelBaseUrl: payload.modelBaseUrl,
    totalBytes: allParts(model.manifest).reduce((sum, part) => sum + part.bytes, 0),
    backend: model.backend,
  }
  postMessageSafe({ type: 'reply', requestId, ok: true, result })
}

// Rough share of the run time spent in each stage, for the progress bar.
const STAGE_SHARE = { dino: 0.08, dit: 0.67, voxel: 0.05, gs: 0.18, ply: 0.02 }

async function handleRunInference(requestId: string, payload: RunInferenceRequestPayload): Promise<void> {
  const model = await getModel(payload.modelBaseUrl, requestId)
  const { meta, stages } = model.manifest
  const size = meta.image_size
  const image = new Float32Array(payload.imageTensor)
  if (payload.imageSize !== size || image.length !== 4 * size * size) {
    throw new Error(`Unexpected image tensor (${payload.imageSize}px, ${image.length} values); the model expects ${size}px RGBA.`)
  }

  const cache = await openModelCache()
  const slow = model.backend === 'wasm' ? ' (no WebGPU: this will be very slow)' : ''
  const values = new Map<string, ort.Tensor>()
  values.set('rgba', new ort.Tensor('float32', image, [1, 4, size, size]))
  values.set(
    'noise',
    new ort.Tensor('float32', gaussianNoise(meta.num_latent * meta.dim_latent, payload.seed), [
      1,
      meta.num_latent,
      meta.dim_latent,
    ]),
  )

  let base = 0
  await runChain(model, stages.dino, values, cache, (index, count) => {
    postStatus('encoding-image', `Encoding image ${index + 1}/${count}${slow}`, requestId, base + (STAGE_SHARE.dino * index) / count)
  })
  for (const name of [...values.keys()]) if (name === 'rgba' || name.startsWith('dino_')) values.delete(name)

  base += STAGE_SHARE.dino
  await runChain(model, stages.dit, values, cache, (index, count) => {
    postStatus('generating-tokens', `Generating 3D tokens ${index + 1}/${count}${slow}`, requestId, base + (STAGE_SHARE.dit * index) / count)
  })
  for (const name of [...values.keys()]) if (name !== 'latent') values.delete(name)

  base += STAGE_SHARE.dit
  await runChain(model, stages.voxel, values, cache, (index, count) => {
    postStatus('decoding-shape', `Decoding shape ${index + 1}/${count}`, requestId, base + (STAGE_SHARE.voxel * index) / count)
  })
  const latent = values.get('latent')
  const occupancy = values.get('occ_logit')
  if (!latent || !occupancy) throw new Error('The model export is missing the latent or occupancy output.')
  const ijk = occupiedVoxels(floatData(occupancy, 'occ_logit'), meta.grid_size)
  values.clear()
  const voxelCount = ijk.length / 3
  if (voxelCount === 0) {
    throw new Error('The model predicted an empty shape for this image. Try another seed or a clearer cut-out.')
  }

  base += STAGE_SHARE.voxel
  const { chunks, layout } = await decodeGaussians(
    model,
    latent,
    ijk,
    { shDegree: payload.shDegree, opacityThreshold: payload.opacityThreshold, maxGaussians: payload.maxGaussians },
    cache,
    (done, total, label) => {
      postStatus('decoding-gaussians', `Decoding Gaussians (${label})`, requestId, base + (STAGE_SHARE.gs * done) / total)
    },
  )

  postStatus('building-ply', 'Building .ply for preview and download…', requestId, 1 - STAGE_SHARE.ply)
  const comments = (payload.plyComments ?? []).filter((line) => line.startsWith('comment ') && !line.includes('\n'))
  const ply = buildGaussianPly(chunks, layout, comments)
  if (ply.count === 0) {
    throw new Error('No Gaussians passed the opacity threshold. Lower it and generate again.')
  }

  const result: WorkerInferenceResult = {
    plyBuffer: ply.bytes.buffer,
    selectedGaussians: ply.count,
    totalGaussians: voxelCount * meta.gaussians_per_voxel,
    occupiedVoxels: voxelCount,
  }
  postMessageSafe({ type: 'reply', requestId, ok: true, result }, [result.plyBuffer as ArrayBuffer])
}

// ---------------------------------------------------------------------------
// Background removal (only for uploads without transparency)
// ---------------------------------------------------------------------------

const IMAGENET_MEAN = [0.485, 0.456, 0.406]
const IMAGENET_STD = [0.229, 0.224, 0.225]
let backgroundSession: Promise<ort.InferenceSession> | null = null
let backgroundSessionUrl: string | null = null

async function getBackgroundSession(modelUrl: string, requestId: string): Promise<ort.InferenceSession> {
  if (backgroundSession && backgroundSessionUrl === modelUrl) return backgroundSession
  const create = async () => {
    const cache = await openModelCache()
    let bytes: ArrayBuffer | null = null
    if (cache) {
      try {
        bytes = (await (await cache.match(modelUrl))?.arrayBuffer()) ?? null
      } catch {
        bytes = null
      }
    }
    if (!bytes) {
      const head = await fetch(modelUrl, { method: 'HEAD' }).catch(() => null)
      const total = Number(head?.headers.get('Content-Length') ?? 0)
      const response = await fetch(modelUrl)
      if (!response.ok || !response.body) {
        throw new Error(`Could not download the background-removal model (HTTP ${response.status}).`)
      }
      const reader = response.body.getReader()
      const pieces: Uint8Array[] = []
      let received = 0
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        pieces.push(value)
        received += value.byteLength
        postStatus(
          'removing-background',
          `Downloading background-removal model ${formatMegabytes(received)}${total ? ` / ${formatMegabytes(total)}` : ''}`,
          requestId,
          total ? received / total : undefined,
        )
      }
      const joined = new Uint8Array(received)
      let offset = 0
      for (const piece of pieces) {
        joined.set(piece, offset)
        offset += piece.byteLength
      }
      bytes = joined.buffer
      try {
        await cache?.put(modelUrl, new Response(bytes))
      } catch {
        // Not cached; it is downloaded again next time.
      }
    }
    postStatus('removing-background', 'Preparing background-removal model…', requestId)
    const backend = await detectBackend()
    return ort.InferenceSession.create(new Uint8Array(bytes), {
      executionProviders: backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
      graphOptimizationLevel: 'all',
    })
  }
  const promise = create()
  backgroundSession = promise
  backgroundSessionUrl = modelUrl
  promise.catch(() => {
    if (backgroundSession === promise) backgroundSession = null
  })
  return promise
}

async function handleRemoveBackground(requestId: string, payload: RemoveBackgroundRequestPayload): Promise<void> {
  const { size } = payload
  const pixels = new Uint8ClampedArray(payload.pixels)
  if (pixels.length !== size * size * 4) {
    throw new Error('Unexpected image size for background removal.')
  }
  const session = await getBackgroundSession(payload.modelUrl, requestId)
  postStatus('removing-background', 'Removing background…', requestId)
  // U²-Net preprocessing as in rembg: scale by the brightest value, then ImageNet-normalize.
  const plane = size * size
  let peak = 1
  for (let i = 0; i < pixels.length; i += 4) peak = Math.max(peak, pixels[i], pixels[i + 1], pixels[i + 2])
  const input = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      input[channel * plane + i] = (pixels[i * 4 + channel] / peak - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
    }
  }
  const outputs = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, size, size]) })
  // The first output is the fused saliency map (already a probability); stretch it to [0, 1].
  const saliency = floatData(outputs[session.outputNames[0]], 'mask')
  if (saliency.length !== plane) {
    throw new Error(`Background-removal model returned ${saliency.length} values, expected ${plane}.`)
  }
  let low = Infinity
  let high = -Infinity
  for (let i = 0; i < plane; i += 1) {
    if (saliency[i] < low) low = saliency[i]
    if (saliency[i] > high) high = saliency[i]
  }
  const range = Math.max(high - low, 1e-6)
  const mask = new Float32Array(plane)
  for (let i = 0; i < plane; i += 1) mask[i] = (saliency[i] - low) / range
  const result: RemoveBackgroundResult = { mask: mask.buffer, size }
  postMessageSafe({ type: 'reply', requestId, ok: true, result }, [result.mask as ArrayBuffer])
}

workerScope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { data } = event
  const seq = (nextJobSeq += 1)
  // A new image or generation replaces any generation still running or waiting.
  if (data.type === 'run-inference' || data.type === 'remove-background') newestWorkSeq = seq
  jobQueue = jobQueue.then(() => runJob(seq, data))
}

async function runJob(seq: number, data: WorkerRequest): Promise<void> {
  activeJobSeq = seq
  try {
    if (data.type === 'run-inference') throwIfSuperseded()

    if (data.type === 'load-model') {
      await handleLoadModel(data.requestId, data.payload)
      return
    }

    if (data.type === 'run-inference') {
      await handleRunInference(data.requestId, data.payload)
      return
    }

    if (data.type === 'remove-background') {
      await handleRemoveBackground(data.requestId, data.payload)
      return
    }

    throw new Error(`Unknown worker request type: ${(data as { type?: string }).type ?? 'undefined'}`)
  } catch (error) {
    postError(data.requestId, error)
  }
}
