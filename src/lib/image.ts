import { FLITO_IMAGE_SIZE } from './flitoConstants'

export interface DecodedImageInfo {
  width: number
  height: number
  /** True when the image carries its own cut-out (some pixels are not fully opaque). */
  hasAlpha: boolean
}

/** Largest side kept when reading an upload; FLiTo only sees a 518px crop anyway. */
const MAX_SOURCE_SIDE = 2048
/** How much of the square crop the object should span (FLiTo demo default). */
const FILL_RATIO = 0.8
/** Pixels at least this opaque count as "object" when finding its bounding box. */
const ALPHA_THRESHOLD = 0.8

export async function decodeImageBitmap(file: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(file, {
      // `imageOrientation` is not fully typed in all TS DOM libs.
      imageOrientation: 'from-image' as never,
      // Keep straight alpha: premultiplying to 8 bits would destroy colour in soft edges.
      premultiplyAlpha: 'none',
    })
  } catch {
    return createImageBitmap(file)
  }
}

function drawToImageData(bitmap: ImageBitmap): ImageData {
  const scale = Math.min(1, MAX_SOURCE_SIDE / Math.max(bitmap.width, bitmap.height))
  const width = Math.max(1, Math.round(bitmap.width * scale))
  const height = Math.max(1, Math.round(bitmap.height * scale))
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) {
    throw new Error('Could not create a 2D canvas context for image preprocessing.')
  }
  context.clearRect(0, 0, width, height)
  context.imageSmoothingQuality = 'high'
  context.drawImage(bitmap, 0, 0, width, height)
  return context.getImageData(0, 0, width, height)
}

function imageHasAlpha(pixels: Uint8ClampedArray): boolean {
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i] !== 255) return true
  }
  return false
}

export async function readImageInfo(file: Blob): Promise<DecodedImageInfo> {
  const bitmap = await decodeImageBitmap(file)
  try {
    const data = drawToImageData(bitmap)
    return { width: bitmap.width, height: bitmap.height, hasAlpha: imageHasAlpha(data.data) }
  } finally {
    bitmap.close()
  }
}

interface CropRect {
  /** Top-left corner of the square crop in source pixels (may be negative: padded with transparency). */
  x: number
  y: number
  size: number
}

/**
 * Square crop around the object that keeps the image centre in the centre (the model assumes the
 * optical axis goes through the middle of its input). Mirrors `determine_crop_and_pad` of the FLiTo demo.
 */
function objectCrop(pixels: Uint8ClampedArray, width: number, height: number): CropRect {
  const threshold = ALPHA_THRESHOLD * 255
  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (pixels[(y * width + x) * 4 + 3] > threshold) {
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  if (maxX < 0) {
    throw new Error('The image has no opaque pixels. Use an object on a transparent background.')
  }
  const cx = width / 2
  const cy = height / 2
  const bbox =
    2 * Math.max(Math.abs(maxX - cx), Math.abs(minX - cx), Math.abs(maxY - cy), Math.abs(minY - cy))
  const size = Math.max(1, Math.floor(bbox / FILL_RATIO))
  const pad = (size - bbox) * 0.5
  return { x: Math.trunc(cx - bbox / 2 - pad), y: Math.trunc(cy - bbox / 2 - pad), size }
}

/**
 * Resample one axis of a planar float image with a box filter (area averaging) when shrinking and
 * linear interpolation when enlarging.
 */
function resampleAxis(
  source: Float32Array,
  sourceWidth: number,
  sourceHeight: number,
  target: number,
  horizontal: boolean,
): Float32Array {
  const length = horizontal ? sourceWidth : sourceHeight
  const other = horizontal ? sourceHeight : sourceWidth
  const outWidth = horizontal ? target : sourceWidth
  const out = new Float32Array(target * other)
  const scale = length / target
  for (let t = 0; t < target; t += 1) {
    // Source samples and weights contributing to target sample t.
    const indices: number[] = []
    const weights: number[] = []
    if (scale > 1) {
      const start = t * scale
      const end = (t + 1) * scale
      for (let s = Math.floor(start); s < Math.min(length, Math.ceil(end)); s += 1) {
        const weight = Math.min(end, s + 1) - Math.max(start, s)
        if (weight > 0) {
          indices.push(s)
          weights.push(weight / scale)
        }
      }
    } else {
      const position = Math.min(length - 1, Math.max(0, (t + 0.5) * scale - 0.5))
      const lower = Math.floor(position)
      const upper = Math.min(length - 1, lower + 1)
      indices.push(lower, upper)
      weights.push(1 - (position - lower), position - lower)
    }
    for (let o = 0; o < other; o += 1) {
      let sum = 0
      for (let k = 0; k < indices.length; k += 1) {
        sum += weights[k] * (horizontal ? source[o * sourceWidth + indices[k]] : source[indices[k] * sourceWidth + o])
      }
      if (horizontal) out[o * outWidth + t] = sum
      else out[t * outWidth + o] = sum
    }
  }
  return out
}

function resizePlane(source: Float32Array, size: number, target: number): Float32Array {
  if (size === target) return source
  const wide = resampleAxis(source, size, size, target, true)
  return resampleAxis(wide, target, size, target, false)
}

export interface FlitoImageInput {
  /** Float32 straight RGBA in [0, 1], channel-first: 4 x size x size. */
  tensor: Float32Array
  size: number
  /** The image the model sees, as a PNG data URL (transparent background). */
  previewUrl: string
}

/**
 * Turn RGBA pixels with a transparent background into FLiTo's conditioning image: crop the object
 * to fill 80% of a centred square, then resize to 518px. Colours are resized premultiplied (so
 * transparent pixels do not bleed in) and returned straight, as the model expects.
 */
export function rgbaToFlitoInput(image: ImageData, size: number = FLITO_IMAGE_SIZE): FlitoImageInput {
  const { data, width, height } = image
  const crop = objectCrop(data, width, height)
  const side = crop.size
  const planes = [0, 1, 2, 3].map(() => new Float32Array(side * side))
  for (let y = 0; y < side; y += 1) {
    const sy = y + crop.y
    if (sy < 0 || sy >= height) continue
    for (let x = 0; x < side; x += 1) {
      const sx = x + crop.x
      if (sx < 0 || sx >= width) continue
      const source = (sy * width + sx) * 4
      const alpha = data[source + 3] / 255
      const target = y * side + x
      planes[0][target] = (data[source] / 255) * alpha
      planes[1][target] = (data[source + 1] / 255) * alpha
      planes[2][target] = (data[source + 2] / 255) * alpha
      planes[3][target] = alpha
    }
  }

  const [red, green, blue, alpha] = planes.map((plane) => resizePlane(plane, side, size))
  const pixelCount = size * size
  const tensor = new Float32Array(4 * pixelCount)
  const preview = new ImageData(size, size)
  for (let i = 0; i < pixelCount; i += 1) {
    const a = Math.min(1, Math.max(0, alpha[i]))
    const visible = a >= 1 / 255
    const r = visible ? Math.min(1, Math.max(0, red[i] / a)) : 0
    const g = visible ? Math.min(1, Math.max(0, green[i] / a)) : 0
    const b = visible ? Math.min(1, Math.max(0, blue[i] / a)) : 0
    tensor[i] = r
    tensor[pixelCount + i] = g
    tensor[2 * pixelCount + i] = b
    tensor[3 * pixelCount + i] = a
    preview.data[i * 4] = Math.round(r * 255)
    preview.data[i * 4 + 1] = Math.round(g * 255)
    preview.data[i * 4 + 2] = Math.round(b * 255)
    preview.data[i * 4 + 3] = Math.round(a * 255)
  }

  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  canvas.getContext('2d')?.putImageData(preview, 0, 0)
  return { tensor, size, previewUrl: canvas.toDataURL('image/png') }
}

/** Decode an upload to RGBA pixels (EXIF-rotated, capped at 2048px on the long side). */
export async function imageFileToRgba(file: Blob): Promise<ImageData> {
  const bitmap = await decodeImageBitmap(file)
  try {
    return drawToImageData(bitmap)
  } finally {
    bitmap.close()
  }
}

export function rgbaHasAlpha(image: ImageData): boolean {
  return imageHasAlpha(image.data)
}

/** The image stretched to a square of `size` pixels, as RGBA bytes (input of the background model). */
export function rgbaToSquareBytes(image: ImageData, size: number): Uint8ClampedArray {
  const source = document.createElement('canvas')
  source.width = image.width
  source.height = image.height
  source.getContext('2d')?.putImageData(image, 0, 0)
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('Could not create a 2D canvas context for background removal.')
  context.imageSmoothingQuality = 'high'
  context.drawImage(source, 0, 0, size, size)
  return context.getImageData(0, 0, size, size).data
}

/** Write a square foreground mask (values in [0, 1]) into the alpha channel of `image`, in place. */
export function applyForegroundMask(image: ImageData, mask: Float32Array, maskSize: number): void {
  const { width, height, data } = image
  for (let y = 0; y < height; y += 1) {
    // Bilinear lookup into the mask, which covers the image stretched to a square.
    const my = Math.min(maskSize - 1, Math.max(0, ((y + 0.5) * maskSize) / height - 0.5))
    const y0 = Math.floor(my)
    const y1 = Math.min(maskSize - 1, y0 + 1)
    const fy = my - y0
    for (let x = 0; x < width; x += 1) {
      const mx = Math.min(maskSize - 1, Math.max(0, ((x + 0.5) * maskSize) / width - 0.5))
      const x0 = Math.floor(mx)
      const x1 = Math.min(maskSize - 1, x0 + 1)
      const fx = mx - x0
      const top = mask[y0 * maskSize + x0] * (1 - fx) + mask[y0 * maskSize + x1] * fx
      const bottom = mask[y1 * maskSize + x0] * (1 - fx) + mask[y1 * maskSize + x1] * fx
      data[(y * width + x) * 4 + 3] = Math.round(255 * Math.min(1, Math.max(0, top * (1 - fy) + bottom * fy)))
    }
  }
}
