export type WorkerStage =
  | 'idle'
  | 'loading-model'
  | 'removing-background'
  | 'encoding-image'
  | 'generating-tokens'
  | 'decoding-shape'
  | 'decoding-gaussians'
  | 'building-ply'

export interface WorkerStatusMessage {
  type: 'status'
  requestId?: string
  stage: WorkerStage
  message: string
  progress?: number
}

export interface LoadModelRequestPayload {
  /** Folder URL that holds flito_web.json and the .onnx parts. */
  modelBaseUrl: string
}

export interface LoadModelResult {
  modelBaseUrl: string
  totalBytes: number
  backend: 'webgpu' | 'wasm'
}

export interface RunInferenceRequestPayload {
  modelBaseUrl: string
  /** Float32 straight RGBA in [0, 1], channel-first: 4 x size x size. */
  imageTensor: ArrayBufferLike
  imageSize: number
  seed: number
  opacityThreshold: number
  maxGaussians: number
  shDegree: number
  /** Extra .ply header lines (viewer defaults), each starting with `comment `. */
  plyComments?: string[]
}

export interface RemoveBackgroundRequestPayload {
  modelUrl: string
  /** RGBA bytes of the image stretched to size x size. */
  pixels: ArrayBufferLike
  size: number
}

export interface RemoveBackgroundResult {
  /** Float32 foreground probability in [0, 1], size x size. */
  mask: ArrayBufferLike
  size: number
}

export interface WorkerInferenceResult {
  plyBuffer: ArrayBufferLike
  selectedGaussians: number
  totalGaussians: number
  occupiedVoxels: number
  outputName?: string
}

export type WorkerRequest =
  | {
      type: 'load-model'
      requestId: string
      payload: LoadModelRequestPayload
    }
  | {
      type: 'run-inference'
      requestId: string
      payload: RunInferenceRequestPayload
    }
  | {
      type: 'remove-background'
      requestId: string
      payload: RemoveBackgroundRequestPayload
    }

export type WorkerReply =
  | {
      type: 'reply'
      requestId: string
      ok: true
      result: LoadModelResult
    }
  | {
      type: 'reply'
      requestId: string
      ok: true
      result: WorkerInferenceResult
    }
  | {
      type: 'reply'
      requestId: string
      ok: true
      result: RemoveBackgroundResult
    }
  | {
      type: 'reply'
      requestId: string
      ok: false
      error: string
      /** True when the request was dropped because a newer image or generation replaced it. */
      superseded?: boolean
    }

export type WorkerMessage = WorkerStatusMessage | WorkerReply
