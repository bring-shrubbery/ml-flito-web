import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
// Same cross-origin isolation headers as vercel.json sets for the deployed site, so the dev
// server behaves like production.
const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

export default defineConfig({
  plugins: [react()],
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
  // dialkit and motion each import react; without deduping, Vite can hand them a
  // separate React instance than the app, triggering "Invalid hook call".
  resolve: {
    dedupe: ['react', 'react-dom'],
  },
})
