/**
 * Helpers for turning the Gaussian decoder's output rows into a 3D Gaussian Splatting .ply.
 *
 * The decoder already emits rows in the column order of a 3DGS .ply:
 *   x y z | f_dc[3] | f_rest[3 * restFull, channel-major] | opacity (logit) | scale[3] (log) | rot[4]
 * so writing the file is a header plus the rows, optionally with fewer SH coefficients.
 */

/** Columns that are not `f_rest`: xyz, f_dc, opacity, scale, rotation. */
const BASE_DIMS = 3 + 3 + 1 + 3 + 4

export interface GaussianLayout {
  /** Floats per row in the model output. */
  dimsIn: number
  /** f_rest coefficients per colour channel in the model output. */
  restIn: number
  /** f_rest coefficients per colour channel kept in the file. */
  restOut: number
  /** Floats per row in the file. */
  dimsOut: number
  /** Column of the opacity logit in a model-output row. */
  opacityColumnIn: number
  /** Column of the opacity logit in a file row. */
  opacityColumnOut: number
}

export function gaussianLayout(dimsIn: number, shDegree: number): GaussianLayout {
  const restIn = (dimsIn - BASE_DIMS) / 3
  if (!Number.isInteger(restIn) || restIn < 0) {
    throw new Error(`Unexpected Gaussian row size ${dimsIn}.`)
  }
  const wanted = (Math.max(0, Math.floor(shDegree)) + 1) ** 2 - 1
  const restOut = Math.min(restIn, wanted)
  return {
    dimsIn,
    restIn,
    restOut,
    dimsOut: BASE_DIMS + 3 * restOut,
    opacityColumnIn: 6 + 3 * restIn,
    opacityColumnOut: 6 + 3 * restOut,
  }
}

export function opacityToLogit(opacity: number): number {
  if (!(opacity > 0)) return -Infinity
  if (opacity >= 1) return Infinity
  return Math.log(opacity / (1 - opacity))
}

/**
 * Copy the rows of `source` whose opacity logit is at least `minLogit` into a new array in the file
 * layout (SH coefficients beyond `layout.restOut` dropped).
 */
export function compactGaussianRows(
  source: Float32Array,
  rowCount: number,
  layout: GaussianLayout,
  minLogit: number,
): Float32Array {
  const { dimsIn, dimsOut, restIn, restOut, opacityColumnIn } = layout
  let kept = 0
  for (let row = 0; row < rowCount; row += 1) {
    if (source[row * dimsIn + opacityColumnIn] >= minLogit) kept += 1
  }
  const out = new Float32Array(kept * dimsOut)
  let o = 0
  for (let row = 0; row < rowCount; row += 1) {
    const base = row * dimsIn
    if (!(source[base + opacityColumnIn] >= minLogit)) continue
    for (let i = 0; i < 6; i += 1) out[o + i] = source[base + i]
    o += 6
    for (let channel = 0; channel < 3; channel += 1) {
      const from = base + 6 + channel * restIn
      for (let k = 0; k < restOut; k += 1) out[o + k] = source[from + k]
      o += restOut
    }
    for (let i = 0; i < 8; i += 1) out[o + i] = source[base + opacityColumnIn + i]
    o += 8
  }
  return out
}

/**
 * Keep at most `maxRows` rows across `chunks`, preferring the most opaque ones.
 * Returns the chunks unchanged when they already fit.
 */
export function capGaussianRows(chunks: Float32Array[], layout: GaussianLayout, maxRows: number): Float32Array[] {
  const { dimsOut, opacityColumnOut } = layout
  let total = 0
  for (const chunk of chunks) total += chunk.length / dimsOut
  if (!(maxRows > 0) || total <= maxRows) return chunks

  const logits = new Float32Array(total)
  let cursor = 0
  for (const chunk of chunks) {
    for (let row = 0; row < chunk.length / dimsOut; row += 1) {
      logits[cursor] = chunk[row * dimsOut + opacityColumnOut]
      cursor += 1
    }
  }
  logits.sort()
  const cutoff = logits[total - maxRows]

  let budget = maxRows
  const out: Float32Array[] = []
  for (const chunk of chunks) {
    const rows = chunk.length / dimsOut
    const kept = new Float32Array(Math.min(rows, budget) * dimsOut)
    let o = 0
    for (let row = 0; row < rows && budget > 0; row += 1) {
      const base = row * dimsOut
      if (chunk[base + opacityColumnOut] < cutoff) continue
      kept.set(chunk.subarray(base, base + dimsOut), o)
      o += dimsOut
      budget -= 1
    }
    out.push(o === kept.length ? kept : kept.slice(0, o))
  }
  return out
}

function buildHeader(vertexCount: number, restOut: number, comments: string[]): string {
  const lines = ['ply', 'format binary_little_endian 1.0', ...comments, `element vertex ${vertexCount}`]
  const names = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2']
  for (let i = 0; i < 3 * restOut; i += 1) names.push(`f_rest_${i}`)
  names.push('opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3')
  for (const name of names) lines.push(`property float ${name}`)
  lines.push('end_header', '')
  return lines.join('\n')
}

/**
 * Assemble a binary little-endian 3DGS .ply from row chunks in the file layout. `comments` are full
 * header lines (e.g. the viewer defaults from `sharpViewerMetaLines`).
 */
export function buildGaussianPly(
  chunks: Float32Array[],
  layout: GaussianLayout,
  comments: string[] = [],
): { bytes: Uint8Array; count: number } {
  let floats = 0
  for (const chunk of chunks) floats += chunk.length
  const count = floats / layout.dimsOut
  const header = new TextEncoder().encode(buildHeader(count, layout.restOut, comments))
  const bytes = new Uint8Array(header.byteLength + floats * 4)
  bytes.set(header, 0)
  let offset = header.byteLength
  for (const chunk of chunks) {
    // Typed arrays are little-endian on every platform browsers ship on.
    bytes.set(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength), offset)
    offset += chunk.byteLength
  }
  return { bytes, count }
}
