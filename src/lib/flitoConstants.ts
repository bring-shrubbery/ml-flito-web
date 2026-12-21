/** Side length of the conditioning image FLiTo was trained on. */
export const FLITO_IMAGE_SIZE = 518

/**
 * Folder that holds `flito_web.json` and the exported `.onnx` parts (see
 * `scripts/export_flito_onnx.py`). Defaults to the hosted copy; set
 * `VITE_FLITO_MODEL_BASE_URL=/models/` (e.g. in `.env.local`) to use your own export from
 * `public/models/`, or any other bucket/CDN URL.
 */
export const DEFAULT_MODEL_BASE_URL: string =
  (import.meta.env.VITE_FLITO_MODEL_BASE_URL as string | undefined) || 'https://ml-sharp.quassum.com/flito/'

export const MODEL_MANIFEST_NAME = 'flito_web.json'

export const DEFAULT_OPACITY_THRESHOLD = 0.02
export const DEFAULT_MAX_GAUSSIANS = 2_000_000
/** Spherical-harmonics degree written to the .ply (the model predicts degree 3). */
export const DEFAULT_SH_DEGREE = 1
export const DEFAULT_SEED = 0

/**
 * Background removal for uploads without transparency: U²-Net (Apache-2.0), fetched from the
 * Hugging Face Hub on first use (176 MB). Apple's demo uses BRIA RMBG-2.0, which is gated and
 * non-commercial, so it is not used here.
 */
export const BACKGROUND_MODEL_URL: string =
  (import.meta.env.VITE_BACKGROUND_MODEL_URL as string | undefined) ??
  'https://huggingface.co/BritishWerewolf/U-2-Net/resolve/main/onnx/model.onnx'
/** U²-Net takes the image stretched to 320 x 320. */
export const BACKGROUND_MODEL_SIZE = 320
