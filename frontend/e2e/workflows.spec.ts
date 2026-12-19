import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'
import type { Report } from '../src/lib/types'
import { citationFixture, docFixture, inspectionFixture } from '../src/test/fixtures'

const png = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a1S8AAAAASUVORK5CYII=', 'base64',
)

async function mockWorkspace(page: Page, failingSummary = false) {
  let uploadedInspection = false
  let documentPresent = false
  let summaryAvailable = !failingSummary
  let report: Report | null = null
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname.replace('/api/v1', '')
    const method = route.request().method()
    if (path === '/health') return route.fulfill({ json: { status: 'ok' } })
    if (path === '/analytics/summary') {
      if (!summaryAvailable) {
        return route.fulfill({ status: 503, json: { detail: { message: 'Database unavailable.' } } })
      }
      return route.fulfill({ json: {
        total_inspections: Number(uploadedInspection), normal_inspections: 0,
        anomalous_inspections: Number(uploadedInspection), anomaly_rate: uploadedInspection ? 1 : null,
        average_latency_ms: uploadedInspection ? 33.6 : null, total_reports: Number(Boolean(report)),
        total_documents: Number(documentPresent),
      } })
    }
    if (path === '/analytics/activity') return route.fulfill({ json: [
      { date: '2026-12-15', normal: 0, anomalous: 0 },
      { date: '2026-12-16', normal: 0, anomalous: Number(uploadedInspection) },
    ] })
    if (path === '/inspections') {
      if (method === 'GET') return route.fulfill({ json: uploadedInspection ? [inspectionFixture] : [] })
      expect(route.request().postData()).toContain('filename="board.png"')
      uploadedInspection = true
      return route.fulfill({ status: 201, json: inspectionFixture })
    }
    if (path.includes('/files/')) return route.fulfill({ contentType: 'image/png', body: png })
    if (path.endsWith('/report')) {
      report = {
        id: 'report-fixture', inspection_id: inspectionFixture.id, evidence_status: 'inspection_only',
        observation: 'The inspection exceeded its image threshold.', answer: null,
        question: null, citations: [], created_at: inspectionFixture.created_at,
      }
      return route.fulfill({ status: 201, json: report })
    }
    if (path.startsWith('/inspections/')) return route.fulfill({ json: { ...inspectionFixture, latest_report: report } })
    if (path === '/documents') {
      if (method === 'GET') return route.fulfill({ json: documentPresent ? [docFixture] : [] })
      expect(route.request().postData()).toContain('Test publisher')
      documentPresent = true
      return route.fulfill({ status: 201, json: docFixture })
    }
    if (path.startsWith('/documents/')) {
      documentPresent = false
      return route.fulfill({ status: 204 })
    }
    if (path === '/copilot/chat') {
      const request = route.request().postDataJSON()
      expect(request.document_ids).toEqual([docFixture.id])
      const supported = request.question.includes('connector')
      return route.fulfill({ json: {
        answer: supported ? citationFixture.excerpt : 'The available documents do not provide enough evidence to answer.',
        abstained: !supported, reason: supported ? null : 'no_relevant_sources',
        observations: [], citations: supported ? [citationFixture] : [],
      } })
    }
    if (path === '/models') return route.fulfill({ json: ['pcb1', 'pcb2', 'pcb3', 'pcb4'].map((board_category, i) => ({
      id: i ? `fixture-${i}` : inspectionFixture.model_id, board_category, algorithm: 'patchcore', checkpoint_sha256: 'b'.repeat(64),
      image_threshold: 1.99, pixel_threshold: 2.03, score_semantics: 'Feature distance',
    })) })
    return route.fulfill({ status: 404, json: { detail: 'Unknown test route' } })
  })
  return () => { summaryAvailable = true }
}

test('runs an inspection, adjusts the overlay and saves a report', async ({ page }) => {
  await mockWorkspace(page)
  await page.goto('/')
  await expect(page.getByText('No inspections yet')).toBeVisible()
  await page.getByRole('link', { name: 'New inspection' }).last().click()
  await expect(page.getByText('Automatic board identification')).toBeVisible()
  await expect(page.getByText(/PCB4 .* USB module/)).toBeVisible()
  await page.getByLabel('Choose a PCB image').setInputFiles({ name: 'board.png', mimeType: 'image/png', buffer: png })
  await page.getByRole('button', { name: 'Run inspection' }).click()
  await expect(page.getByRole('heading', { name: 'board.png' })).toBeVisible()
  await expect(page.getByText(/PCB1 .* Ultrasonic front/)).toBeVisible()
  await expect(page.getByText(/Check the highlighted areas/)).toBeVisible()
  const range = page.getByRole('slider', { name: 'Heatmap opacity' })
  await range.fill('73')
  await expect(page.getByAltText('Anomaly heatmap overlay')).toHaveCSS('opacity', '0.73')
  await page.getByRole('button', { name: 'Mask', exact: true }).click()
  await expect(page.getByAltText('Anomaly mask')).toBeVisible()
  await page.getByRole('button', { name: 'Generate report' }).click()
  await expect(page.getByText('Report saved.')).toBeVisible()
  await page.getByRole('link', { name: 'Inspection History', exact: true }).first().click()
  await expect(page.getByRole('link', { name: /board.png/ }).first()).toBeVisible()
})

test('shows a retake message when no unique board is identified', async ({ page }) => {
  await mockWorkspace(page)
  await page.route('**/api/v1/inspections', route => route.fulfill({
    status: 422, json: { detail: { code: 'unsupported_board', message: 'No unique match for PCB1–PCB4.' } },
  }))
  await page.goto('/new-inspection')
  await page.getByLabel('Choose a PCB image').setInputFiles({ name: 'unknown.png', mimeType: 'image/png', buffer: png })
  await page.getByRole('button', { name: 'Run inspection' }).click()
  await expect(page.getByRole('alert')).toContainText('No unique match')
  await expect(page.getByRole('button', { name: 'Run inspection' })).toBeEnabled()
  await expect(page).toHaveURL(/new-inspection$/)
})

test('indexes a PDF, expands a citation, shows abstention and removes the PDF', async ({ page }) => {
  await mockWorkspace(page)
  await page.goto('/knowledge')
  await expect(page.getByText('No indexed documents')).toBeVisible()
  await page.getByLabel('Choose a PDF').setInputFiles({
    name: docFixture.name, mimeType: 'application/pdf', buffer: Buffer.from('%PDF-test fixture'),
  })
  await page.getByLabel('Provenance').fill('Test publisher')
  await page.getByRole('button', { name: 'Upload and index' }).click()
  await expect(page.getByText('Indexed', { exact: true })).toBeVisible()
  await page.getByRole('link', { name: `Ask about ${docFixture.name}` }).click()
  await page.getByLabel('Your question').fill('What is the test connector?')
  await page.getByRole('button', { name: 'Send' }).click()
  await page.getByText('Page 4').click()
  await expect(page.getByRole('blockquote')).toHaveText(citationFixture.excerpt)
  await page.getByLabel('Your question').fill('How much does the board weigh?')
  await page.getByRole('button', { name: 'Send' }).click()
  await expect(page.getByText('Insufficient evidence', { exact: true })).toBeVisible()
  await page.getByRole('link', { name: 'Knowledge Base', exact: true }).click()
  await page.getByRole('button', { name: `Remove ${docFixture.name}` }).click()
  await page.getByRole('button', { name: 'Remove document', exact: true }).click()
  await expect(page.getByText('No indexed documents')).toBeVisible()
})

test('recovers from an API failure and opens model results on mobile', async ({ page }) => {
  const restoreSummary = await mockWorkspace(page, true)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('Database unavailable.')
  restoreSummary()
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByText('No inspections recorded this week')).toBeVisible()
  await page.getByRole('button', { name: 'Open menu' }).click()
  await page.getByRole('link', { name: 'Model Performance' }).click()
  await expect(page.getByRole('heading', { name: 'Active models' })).toBeVisible()
  const boards = page.getByRole('table', { name: 'VisA board benchmarks' })
  await expect(boards.getByRole('row', { name: /PCB4/ })).toContainText('98 / 100')
  const results = page.getByRole('table', { name: 'Recorded model benchmarks' })
  await expect(results.getByRole('row', { name: /PatchCore \(full image\)/ })).toContainText('82.5%')
  await expect(results.getByRole('row', { name: /PatchCore \(aligned\)/ })).toContainText('94.0%')
  await expect(results.getByRole('row', { name: /PatchCore \(lighting normalized\)/ })).toContainText('92.5%')
})
