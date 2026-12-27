import { defineConfig, devices } from '@playwright/test'

const channel = process.env.PLAYWRIGHT_CHANNEL ?? undefined
const deployedPort = process.env.INSPECTAI_DEPLOYED_PORT
const port = deployedPort ? Number(deployedPort) : 5175
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('INSPECTAI_DEPLOYED_PORT must be a valid local port')
}

export default defineConfig({
  testDir: './e2e',
  timeout: 70_000,
  fullyParallel: false,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    ...devices['Desktop Chrome'],
    channel,
    trace: 'retain-on-failure',
  },
  webServer: deployedPort ? undefined : {
    command: `npm run dev -- --port ${port}`,
    url: `http://127.0.0.1:${port}`,
    reuseExistingServer: false,
    timeout: 45_000,
  },
})
