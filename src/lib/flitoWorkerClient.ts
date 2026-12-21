import type {
  LoadModelRequestPayload,
  LoadModelResult,
  RemoveBackgroundRequestPayload,
  RemoveBackgroundResult,
  RunInferenceRequestPayload,
  WorkerInferenceResult,
  WorkerMessage,
  WorkerReply,
  WorkerStatusMessage,
} from '../workers/messages'

interface PendingRequest {
  resolve: (value: unknown) => void
  reject: (error: Error) => void
}

/** Rejection for a request the worker dropped because a newer one replaced it. Not a failure. */
export class SupersededError extends Error {
  constructor() {
    super('Replaced by a newer request.')
    this.name = 'SupersededError'
  }
}

function createRequestId(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`
}

export class FlitoWorkerClient {
  private worker: Worker
  private pending = new Map<string, PendingRequest>()
  private statusHandler?: (message: WorkerStatusMessage) => void

  constructor(statusHandler?: (message: WorkerStatusMessage) => void) {
    this.statusHandler = statusHandler
    this.worker = this.spawn()
  }

  private spawn(): Worker {
    const worker = new Worker(new URL('../workers/flitoWorker.ts', import.meta.url), {
      type: 'module',
    })
    worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      this.handleMessage(event.data)
    }
    worker.onerror = (event) => {
      this.rejectAll(new Error(event.message || 'Worker error'))
    }
    return worker
  }

  setStatusHandler(statusHandler?: (message: WorkerStatusMessage) => void): void {
    this.statusHandler = statusHandler
  }

  dispose(): void {
    this.rejectAll(new Error('Worker disposed'))
    this.worker.terminate()
  }

  reset(): void {
    this.rejectAll(new Error('Worker reset'))
    this.worker.terminate()
    this.worker = this.spawn()
  }

  async loadModel(payload: LoadModelRequestPayload): Promise<LoadModelResult> {
    return this.request('load-model', payload)
  }

  async runInference(payload: RunInferenceRequestPayload): Promise<WorkerInferenceResult> {
    return this.request('run-inference', payload, [payload.imageTensor as ArrayBuffer])
  }

  async removeBackground(payload: RemoveBackgroundRequestPayload): Promise<RemoveBackgroundResult> {
    return this.request('remove-background', payload, [payload.pixels as ArrayBuffer])
  }

  private request<T>(
    type: 'load-model' | 'run-inference' | 'remove-background',
    payload: LoadModelRequestPayload | RunInferenceRequestPayload | RemoveBackgroundRequestPayload,
    transfer: Transferable[] = [],
  ): Promise<T> {
    const requestId = createRequestId()
    const promise = new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, { resolve: resolve as (value: unknown) => void, reject })
    })

    this.worker.postMessage({ type, requestId, payload }, transfer)
    return promise
  }

  private handleMessage(message: WorkerMessage): void {
    if (message.type === 'status') {
      this.statusHandler?.(message)
      return
    }

    this.handleReply(message)
  }

  private handleReply(message: WorkerReply): void {
    const pending = this.pending.get(message.requestId)
    if (!pending) {
      return
    }
    this.pending.delete(message.requestId)

    if (!message.ok) {
      pending.reject(message.superseded ? new SupersededError() : new Error(message.error))
      return
    }

    pending.resolve(message.result)
  }

  private rejectAll(error: Error): void {
    for (const pending of this.pending.values()) {
      pending.reject(error)
    }
    this.pending.clear()
  }
}
