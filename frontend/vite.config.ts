import { defineConfig } from 'vitest/config';

const proxy = { '/api': 'http://127.0.0.1:8000' };

export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? '/',
  server: { proxy },
  preview: { proxy },
  test: { environment: 'jsdom', exclude: ['e2e/**', 'node_modules/**'] },
});
