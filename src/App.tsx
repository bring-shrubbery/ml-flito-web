import { startTransition, useCallback, useEffect, useRef, useState } from 'react'
import { DialRoot, useDialKitController } from 'dialkit'

import './App.css'
import { AholoSplatPreview } from './components/AholoSplatPreview'
import { SplatPreview, type CameraSnapshot } from './components/SplatPreview'
import { EMBED_SNIPPET } from './lib/embed'
import {
  BACKGROUND_MODEL_SIZE,
  BACKGROUND_MODEL_URL,
  DEFAULT_MAX_GAUSSIANS,
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_OPACITY_THRESHOLD,
  DEFAULT_SEED,
  DEFAULT_SH_DEGREE,
} from './lib/flitoConstants'
import { FlitoWorkerClient, SupersededError } from './lib/flitoWorkerClient'
import {
  applyForegroundMask,
  imageFileToRgba,
  rgbaHasAlpha,
  rgbaToFlitoInput,
  rgbaToSquareBytes,
  type FlitoImageInput,
} from './lib/image'
import {
  readSharpViewerMeta,
  sharpViewerMetaLines,
  writeSharpViewerMeta,
  type SharpViewerMeta,
} from '@ml-flito-web/ply-metadata'
import type { WorkerStatusMessage } from './workers/messages'

const DEFAULT_BG_COLOR = '#101014'
const DEFAULT_FOV = 60
const DEFAULT_AUTO_ROTATE = false
const DEFAULT_MAX_SCREEN_SIZE = 2048
const DEFAULT_SPLAT_POSITION: [number, number, number] = [0, 0, 0]
// FLiTo objects sit in a [-1, 1] cube with z up (LiTo/TRELLIS convention), and
// the input photo looks at the object from +x (image right is +y). Instead of
// rotating the Gaussians (which would also mean rotating their SH colour
// coefficients), the camera starts on the +x axis, slightly above, with z as
// its up vector, like Apple's demo. These defaults are also baked into every
// generated .ply so embeds open the same way.
const DEFAULT_SPLAT_ROTATION: [number, number, number] = [0, 0, 0]
const DEFAULT_SPLAT_FLIP: [boolean, boolean, boolean] = [false, false, false]
const DEFAULT_CAMERA_POSITION: [number, number, number] = [2.4, 0, 0.35]
const DEFAULT_CAMERA_TARGET: [number, number, number] = [0, 0, 0]
const DEFAULT_CAMERA_UP: [number, number, number] = [0, 0, 1]
const DEFAULT_VIEWER_META: SharpViewerMeta = {
  cameraPosition: DEFAULT_CAMERA_POSITION,
  cameraTarget: DEFAULT_CAMERA_TARGET,
  cameraUp: DEFAULT_CAMERA_UP,
}

type RendererChoice = 'mkkellogg' | 'aholo'

interface SelectedImage {
  file: File
  /** The cut-out the model sees (518px, transparent background). */
  previewUrl: string
  width: number
  height: number
  /** False when the background was removed in the browser. */
  ownAlpha: boolean
  input: FlitoImageInput
}

interface GenerationResult {
  previewPlyUrl: string
  downloadPlyUrl: string
  downloadName: string
  selectedGaussians: number
  totalGaussians: number
  occupiedVoxels: number
  fileSizeBytes: number
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`
}

function toOutputName(fileName: string): string {
  const dot = fileName.lastIndexOf('.')
  const stem = dot > 0 ? fileName.slice(0, dot) : fileName
  return `${stem}.ply`
}

function App() {
  const workerRef = useRef<FlitoWorkerClient | null>(null)
  const imageInputRef = useRef<HTMLInputElement | null>(null)
  const actionsRef = useRef<Record<string, () => void>>({})

  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null)

  const [isBusy, setIsBusy] = useState(false)
  const [statusText, setStatusText] = useState<string>('Load the model to begin.')
  const [workerStage, setWorkerStage] = useState<WorkerStatusMessage['stage']>('idle')
  const [workerProgress, setWorkerProgress] = useState<number | undefined>(undefined)
  const [errorText, setErrorText] = useState<string | null>(null)

  const [result, setResult] = useState<GenerationResult | null>(null)
  const [plyBytes, setPlyBytes] = useState<Uint8Array | null>(null)
  const [generationKey, setGenerationKey] = useState(0)

  const [modelLoadState, setModelLoadState] = useState<'idle' | 'loading' | 'loaded' | 'error'>('idle')
  const loadedModelUrlRef = useRef<string | null>(null)

  const [bakedMeta, setBakedMeta] = useState<SharpViewerMeta | null>(null)
  const [saveStatus, setSaveStatus] = useState<string | undefined>(undefined)
  const cameraSnapshotRef = useRef<CameraSnapshot | null>(null)

  // Position and rotation are not user-editable — they hold the fixed
  // FLiTo orientation (or whatever a loaded PLY baked in). Flip stays editable,
  // toggled by the Flip X/Y/Z action buttons.
  const [splatPosition, setSplatPosition] = useState<[number, number, number]>(DEFAULT_SPLAT_POSITION)
  const [splatRotation, setSplatRotation] = useState<[number, number, number]>(DEFAULT_SPLAT_ROTATION)
  const [splatFlip, setSplatFlip] = useState<[boolean, boolean, boolean]>(DEFAULT_SPLAT_FLIP)

  const runAction = useCallback((action: string) => {
    actionsRef.current[action]?.()
  }, [])

  const effectiveModelUrl = DEFAULT_MODEL_BASE_URL
  const modelLoaded = modelLoadState === 'loaded' && loadedModelUrlRef.current === effectiveModelUrl

  // Once the model is loaded, the load/upload buttons are replaced by a static
  // "loaded" indicator so it can't be loaded twice. Typed as a plain record so
  // the branch difference doesn't collapse the config's inferred value types.
  const modelSection: Record<string, { type: 'action'; label: string }> = modelLoaded
    ? {
        loaded: { type: 'action', label: '✓ Model loaded' },
        resetModel: { type: 'action', label: 'Reset model' },
      }
    : {
        loadModel: { type: 'action', label: 'Load model' },
        resetModel: { type: 'action', label: 'Reset model' },
      }

  // A single panel whose controls are grouped into labelled folders that follow
  // the workflow: Model → Image → Generation → Export → Viewer. The viewer
  // folder starts collapsed (`_collapsed`); DialKit only supports collapsing
  // nested folders, not sibling panels, which is why everything lives under one
  // controller. Folder nesting means control/action paths are dot-prefixed
  // (e.g. `generation.seed`, `generation.generate`).
  const controls = useDialKitController(
    'FLiTo',
    {
      model: modelSection,
      image: {
        uploadImage: { type: 'action', label: 'Upload image' },
      },
      generation: {
        seed: [DEFAULT_SEED, 0, 9999, 1],
        newSeed: { type: 'action', label: 'Random seed' },
        opacity: [DEFAULT_OPACITY_THRESHOLD, 0, 1, 0.01],
        maxGaussians: [DEFAULT_MAX_GAUSSIANS, 1000, 10_000_000, 1000],
        shDegree: { type: 'select', options: ['0', '1', '2', '3'], default: String(DEFAULT_SH_DEGREE) },
        generate: { type: 'action', label: 'Generate splat' },
      },
      export: {
        download: { type: 'action', label: 'Download .ply' },
        copyEmbed: { type: 'action', label: 'Copy embed' },
      },
      viewer: {
        _collapsed: true,
        renderer: { type: 'select', options: ['mkkellogg', 'aholo'], default: 'mkkellogg' },
        bg: { type: 'color', default: DEFAULT_BG_COLOR },
        fov: [DEFAULT_FOV, 20, 120, 1],
        maxScreenSize: [DEFAULT_MAX_SCREEN_SIZE, 256, 4096, 1],
        autoRotate: DEFAULT_AUTO_ROTATE as boolean,
        flipX: { type: 'action', label: 'Flip X' },
        flipY: { type: 'action', label: 'Flip Y' },
        flipZ: { type: 'action', label: 'Flip Z' },
        resetFlip: { type: 'action', label: 'Reset flip' },
        saveDefaults: { type: 'action', label: 'Save as defaults' },
      },
    },
    { onAction: runAction },
  )

  const renderer = controls.values.viewer.renderer as RendererChoice

  useEffect(() => {
    const worker = new FlitoWorkerClient((message) => {
      setWorkerStage(message.stage)
      setStatusText(message.message)
      setWorkerProgress(message.progress)
    })
    workerRef.current = worker

    return () => {
      workerRef.current = null
      worker.dispose()
    }
  }, [])

  useEffect(() => {
    return () => {
      if (result) {
        URL.revokeObjectURL(result.previewPlyUrl)
        if (result.downloadPlyUrl !== result.previewPlyUrl) {
          URL.revokeObjectURL(result.downloadPlyUrl)
        }
      }
    }
  }, [selectedImage, result])

  // DialKit action buttons expose no per-button hook, so tag the primary
  // (Generate) and the "model loaded" indicator by label and re-tag whenever
  // DialKit re-renders the panel, letting CSS style them distinctly.
  useEffect(() => {
    const tag = () => {
      for (const el of document.querySelectorAll<HTMLButtonElement>('.dialkit-button')) {
        const text = el.textContent?.trim() ?? ''
        el.classList.toggle('dialkit-button--primary', text === 'Generate splat')
        el.classList.toggle('dialkit-button--ok', text.startsWith('✓'))
      }
    }
    tag()
    const observer = new MutationObserver(tag)
    observer.observe(document.body, { childList: true, subtree: true })
    return () => observer.disconnect()
  }, [])

  const handleLoadModel = async () => {
    if (!workerRef.current || !effectiveModelUrl || modelLoadState === 'loading') return
    setModelLoadState('loading')
    setErrorText(null)
    setStatusText('Starting model download…')
    setWorkerStage('loading-model')
    try {
      const info = await workerRef.current.loadModel({ modelBaseUrl: effectiveModelUrl })
      loadedModelUrlRef.current = effectiveModelUrl
      setModelLoadState('loaded')
      setWorkerProgress(undefined)
      setWorkerStage('idle')
      if (info.backend !== 'webgpu') {
        setErrorText('WebGPU is not available in this browser, so generation will be extremely slow. Use a recent desktop Chrome or Edge.')
      }
      if (selectedImage) {
        void runGeneration(selectedImage, true)
      } else {
        setStatusText('Model loaded. Upload an image to generate.')
      }
    } catch (error) {
      setModelLoadState('error')
      const message = error instanceof Error ? error.message : String(error)
      setErrorText(`Model load failed: ${message}`)
      setStatusText('Model load failed.')
      setWorkerStage('idle')
      setWorkerProgress(undefined)
    }
  }

  const handleResetModel = () => {
    const message =
      modelLoadState === 'loading'
        ? 'Cancel the model load? The current download will be aborted.'
        : 'Reset the model? Running work is stopped; downloaded files stay cached in this browser.'
    if (!window.confirm(message)) return
    workerRef.current?.reset()
    loadedModelUrlRef.current = null
    setModelLoadState('idle')
    setStatusText('Load the model to begin.')
    setWorkerStage('idle')
    setWorkerProgress(undefined)
    setErrorText(null)
    setIsBusy(false)
  }

  const handleCameraChange = useCallback((snap: CameraSnapshot) => {
    cameraSnapshotRef.current = snap
  }, [])

  const handleImageSelection = async (file: File | null) => {
    if (!file || !workerRef.current) return
    setErrorText(null)
    setIsBusy(true)
    setStatusText('Reading image…')

    try {
      const rgba = await imageFileToRgba(file)
      const ownAlpha = rgbaHasAlpha(rgba)
      if (!ownAlpha) {
        // No cut-out in the file: find the object ourselves.
        setWorkerStage('removing-background')
        setStatusText('Removing background…')
        const removed = await workerRef.current.removeBackground({
          modelUrl: BACKGROUND_MODEL_URL,
          pixels: rgbaToSquareBytes(rgba, BACKGROUND_MODEL_SIZE).buffer,
          size: BACKGROUND_MODEL_SIZE,
        })
        applyForegroundMask(rgba, new Float32Array(removed.mask as ArrayBuffer), removed.size)
        setWorkerProgress(undefined)
        setWorkerStage('idle')
      }
      const input = rgbaToFlitoInput(rgba)

      const nextImage: SelectedImage = {
        file,
        previewUrl: input.previewUrl,
        width: rgba.width,
        height: rgba.height,
        ownAlpha,
        input,
      }
      setSelectedImage(nextImage)
      setResult((previous) => {
        if (previous) {
          URL.revokeObjectURL(previous.previewPlyUrl)
          if (previous.downloadPlyUrl !== previous.previewPlyUrl) URL.revokeObjectURL(previous.downloadPlyUrl)
        }
        return null
      })
      setGenerationKey((key) => key + 1)

      // Auto-generate as soon as an image is ready, provided the model is loaded.
      if (modelLoaded) {
        void runGeneration(nextImage)
      } else {
        setIsBusy(false)
        setStatusText('Image ready. Load the model to generate.')
      }
    } catch (error) {
      setIsBusy(false)
      setWorkerStage('idle')
      setWorkerProgress(undefined)
      setErrorText(error instanceof Error ? error.message : String(error))
      setStatusText('Failed to prepare image.')
    }
  }

  const runGeneration = async (imageArg?: SelectedImage, modelJustLoaded = false) => {
    const image = imageArg ?? selectedImage
    if (!image) {
      setErrorText('Upload an image before generating.')
      return
    }
    if (!workerRef.current) {
      setErrorText('The inference worker is not running. Reload the page.')
      return
    }
    if (!modelLoaded && !modelJustLoaded) {
      setErrorText('Load the model before generating.')
      return
    }

    setErrorText(null)
    setIsBusy(true)
    setStatusText('Starting generation…')
    const startTime = performance.now()
    let superseded = false

    try {
      const inference = await workerRef.current.runInference({
        modelBaseUrl: effectiveModelUrl,
        // The worker takes ownership of the buffer, so hand it a copy.
        imageTensor: image.input.tensor.slice().buffer,
        imageSize: image.input.size,
        seed: controls.values.generation.seed,
        opacityThreshold: controls.values.generation.opacity,
        maxGaussians: controls.values.generation.maxGaussians,
        shDegree: Number(controls.values.generation.shDegree),
        plyComments: sharpViewerMetaLines(DEFAULT_VIEWER_META),
      })

      const bytes = new Uint8Array(inference.plyBuffer as ArrayBuffer)
      const blob = new Blob([bytes as BlobPart], { type: 'application/octet-stream' })
      const plyUrl = URL.createObjectURL(blob)
      const elapsedMs = performance.now() - startTime
      const meta = readSharpViewerMeta(bytes)

      controls.setValues({
        viewer: {
          bg: meta?.bgColor ?? DEFAULT_BG_COLOR,
          fov: meta?.fov ?? DEFAULT_FOV,
          maxScreenSize: meta?.maxScreenSize ?? DEFAULT_MAX_SCREEN_SIZE,
          autoRotate: meta?.autoRotate ?? DEFAULT_AUTO_ROTATE,
        },
      })

      startTransition(() => {
        setPlyBytes(bytes)
        setBakedMeta(meta)
        setSplatPosition(meta?.splatPosition ?? DEFAULT_SPLAT_POSITION)
        setSplatRotation(meta?.splatRotation ?? DEFAULT_SPLAT_ROTATION)
        setSplatFlip(meta?.splatFlip ?? DEFAULT_SPLAT_FLIP)
        cameraSnapshotRef.current = null
        setSaveStatus(undefined)
        setResult((previous) => {
          if (previous) {
            URL.revokeObjectURL(previous.previewPlyUrl)
            if (previous.downloadPlyUrl !== previous.previewPlyUrl) URL.revokeObjectURL(previous.downloadPlyUrl)
          }
          return {
            previewPlyUrl: plyUrl,
            downloadPlyUrl: plyUrl,
            downloadName: inference.outputName ?? toOutputName(image.file.name),
            selectedGaussians: inference.selectedGaussians,
            totalGaussians: inference.totalGaussians,
            occupiedVoxels: inference.occupiedVoxels,
            fileSizeBytes: blob.size,
          }
        })
        setGenerationKey((key) => key + 1)
        setStatusText(`Done in ${(elapsedMs / 1000).toFixed(1)}s. Preview and download are ready.`)
        setWorkerStage('idle')
        setWorkerProgress(undefined)
      })
    } catch (error) {
      // A newer image or generation took over: it owns the status and busy state now.
      if (error instanceof SupersededError) {
        superseded = true
        return
      }
      setErrorText(error instanceof Error ? error.message : String(error))
      setStatusText('Generation failed.')
      setWorkerStage('idle')
      setWorkerProgress(undefined)
    } finally {
      if (!superseded) setIsBusy(false)
    }
  }

  const handleSaveDefaults = () => {
    if (!plyBytes) {
      setSaveStatus('Generate a splat first.')
      return
    }
    const camera = cameraSnapshotRef.current
    const meta: SharpViewerMeta = {
      ...(camera
        ? { cameraPosition: camera.position, cameraTarget: camera.target, cameraUp: camera.up }
        : DEFAULT_VIEWER_META),
      bgColor: controls.values.viewer.bg,
      fov: controls.values.viewer.fov,
      autoRotate: controls.values.viewer.autoRotate,
      maxScreenSize: controls.values.viewer.maxScreenSize,
      ...(splatPosition.some((n) => n !== 0) ? { splatPosition } : {}),
      ...(splatRotation.some((n) => n !== 0) ? { splatRotation } : {}),
      ...(splatFlip.some(Boolean) ? { splatFlip } : {}),
    }
    let nextBytes: Uint8Array
    try {
      nextBytes = writeSharpViewerMeta(plyBytes, meta)
    } catch (error) {
      setSaveStatus(`Save failed: ${error instanceof Error ? error.message : String(error)}`)
      return
    }
    setPlyBytes(nextBytes)
    setBakedMeta(meta)
    const blob = new Blob([nextBytes as BlobPart], { type: 'application/octet-stream' })
    const url = URL.createObjectURL(blob)
    setResult((previous) => {
      if (!previous) return previous
      if (previous.downloadPlyUrl !== previous.previewPlyUrl) URL.revokeObjectURL(previous.downloadPlyUrl)
      return { ...previous, downloadPlyUrl: url, fileSizeBytes: blob.size }
    })
    setSaveStatus('Baked into download')
    window.setTimeout(() => setSaveStatus(undefined), 2000)
  }

  const handleResetTransform = () => {
    setSplatPosition(DEFAULT_SPLAT_POSITION)
    setSplatRotation(DEFAULT_SPLAT_ROTATION)
    setSplatFlip(DEFAULT_SPLAT_FLIP)
  }

  const triggerDownload = () => {
    if (!result) {
      setErrorText('Generate a splat before downloading.')
      return
    }
    const anchor = document.createElement('a')
    anchor.href = result.downloadPlyUrl
    anchor.download = result.downloadName
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
  }

  const copyEmbed = async () => {
    try {
      await navigator.clipboard.writeText(EMBED_SNIPPET)
      setSaveStatus('Embed snippet copied')
      window.setTimeout(() => setSaveStatus(undefined), 2000)
    } catch {
      setSaveStatus('Copy failed — clipboard blocked')
    }
  }

  // Reassigned each render so the DialKit action dispatcher always calls the
  // latest handlers (which close over current state).
  actionsRef.current = {
    'model.loadModel': () => void handleLoadModel(),
    'model.resetModel': handleResetModel,
    'image.uploadImage': () => imageInputRef.current?.click(),
    'generation.newSeed': () => controls.setValue('generation.seed', Math.floor(Math.random() * 10000)),
    'generation.generate': () => void runGeneration(),
    'export.download': triggerDownload,
    'export.copyEmbed': () => void copyEmbed(),
    'viewer.flipX': () => setSplatFlip((f) => [!f[0], f[1], f[2]]),
    'viewer.flipY': () => setSplatFlip((f) => [f[0], !f[1], f[2]]),
    'viewer.flipZ': () => setSplatFlip((f) => [f[0], f[1], !f[2]]),
    'viewer.resetFlip': handleResetTransform,
    'viewer.saveDefaults': handleSaveDefaults,
  }

  const resultRatio =
    result && result.totalGaussians > 0 ? (100 * result.selectedGaussians) / result.totalGaussians : 0
  const resultSummary = result
    ? `${result.selectedGaussians.toLocaleString()} / ${result.totalGaussians.toLocaleString()} gaussians (${resultRatio.toFixed(1)}%) • ${result.occupiedVoxels.toLocaleString()} voxels • ${formatBytes(result.fileSizeBytes)}`
    : null

  const previewProps = {
    plyUrl: result?.previewPlyUrl ?? null,
    generationKey,
    initialCameraPosition: bakedMeta?.cameraPosition ?? DEFAULT_CAMERA_POSITION,
    initialCameraTarget: bakedMeta?.cameraTarget ?? DEFAULT_CAMERA_TARGET,
    initialCameraUp: bakedMeta?.cameraUp ?? DEFAULT_CAMERA_UP,
    bgColor: controls.values.viewer.bg,
    fov: controls.values.viewer.fov,
    autoRotate: controls.values.viewer.autoRotate,
    splatPosition,
    splatRotation,
    splatFlip,
    onCameraChange: handleCameraChange,
  }

  const modelLoading = modelLoadState === 'loading'
  const showProgress = workerProgress !== undefined && workerProgress < 1

  return (
    <div className="stage">
      {renderer === 'aholo' ? (
        <AholoSplatPreview {...previewProps} />
      ) : (
        <SplatPreview {...previewProps} maxScreenSize={controls.values.viewer.maxScreenSize} />
      )}

      <input
        ref={imageInputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => {
          const file = event.currentTarget.files?.[0] ?? null
          event.currentTarget.value = ''
          void handleImageSelection(file)
        }}
      />
      <div className="overlays">
        <div className="status-overlay" data-stage={workerStage}>
          <div className="status-overlay-row">
            <span className={`status-dot${isBusy || modelLoading ? ' is-busy' : ''}`} />
            <span className="status-overlay-text">{statusText}</span>
          </div>
          {showProgress ? (
            <div
              className="progress-bar"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round((workerProgress ?? 0) * 100)}
            >
              <div className="progress-bar-fill" style={{ width: `${((workerProgress ?? 0) * 100).toFixed(1)}%` }} />
            </div>
          ) : null}
          {errorText ? <p className="status-overlay-error">{errorText}</p> : null}
          {resultSummary ? <p className="status-overlay-summary">{resultSummary}</p> : null}
          {saveStatus ? <p className="status-overlay-save">{saveStatus}</p> : null}
        </div>

        {selectedImage ? (
          <figure className="thumb-overlay">
            <img src={selectedImage.previewUrl} alt="Input cut-out as the model sees it" />
            <figcaption>
              {selectedImage.width}×{selectedImage.height} ·{' '}
              {selectedImage.ownAlpha ? 'transparency from file' : 'background removed'}
            </figcaption>
          </figure>
        ) : null}

        <div className="links-overlay">
          <a href="https://x.com/bringshrubberyy" target="_blank" rel="noreferrer" aria-label="X (Twitter)" title="X (Twitter)">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
            </svg>
          </a>
          <a href="https://github.com/bring-shrubbery/ml-flito-web" target="_blank" rel="noreferrer" aria-label="GitHub repository" title="GitHub repository">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 .5C5.73.5.5 5.73.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.27-.01-1.16-.02-2.11-3.2.7-3.87-1.36-3.87-1.36-.52-1.33-1.27-1.69-1.27-1.69-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.02 1.75 2.68 1.24 3.34.95.1-.74.4-1.24.72-1.53-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.18-3.1-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.18 1.18.92-.26 1.91-.39 2.9-.39.99 0 1.98.13 2.9.39 2.21-1.49 3.18-1.18 3.18-1.18.62 1.59.23 2.76.11 3.05.74.81 1.18 1.84 1.18 3.1 0 4.42-2.7 5.39-5.27 5.68.41.36.78 1.06.78 2.14 0 1.55-.01 2.79-.01 3.17 0 .31.21.68.8.56C20.21 21.39 23.5 17.08 23.5 12 23.5 5.73 18.27.5 12 .5z" />
            </svg>
          </a>
          <a
            className="links-overlay-license"
            href="https://github.com/apple-aiml-research/ml-flito/blob/main/LICENSE_MODEL"
            target="_blank"
            rel="noreferrer"
          >
            Model license
          </a>
        </div>
      </div>

      <DialRoot mode="popover" theme="dark" position="top-right" productionEnabled defaultOpen />
    </div>
  )
}

export default App
