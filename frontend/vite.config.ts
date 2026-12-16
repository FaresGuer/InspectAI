import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { loadEnv } from 'vite'
import { defineConfig } from 'vitest/config'

export default defineConfig(({ mode }) => {
  const { INSPECTAI_API_TARGET } = loadEnv(mode, process.cwd(), 'INSPECTAI_API_TARGET')
  const proxy = { '/api': { target: INSPECTAI_API_TARGET || 'http://127.0.0.1:8000' } }
  return {
    plugins: [react(), tailwindcss()],
    server: { host: '127.0.0.1', strictPort: true, proxy },
    preview: { host: '127.0.0.1', strictPort: true, proxy },
    test: {
      environment: 'jsdom',
      setupFiles: ['src/test/setup.ts'],
      include: ['src/**/*.test.{ts,tsx}'],
    },
  }
})
