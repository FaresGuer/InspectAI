import { basename } from 'node:path'
import { expect, test } from '@playwright/test'

const imagePath = process.env.INSPECTAI_TEST_IMAGE
const pdfPath = process.env.INSPECTAI_TEST_PDF
test.skip(process.env.INSPECTAI_LIVE !== '1', 'Requires the isolated real API and PostgreSQL')
test.describe.configure({ timeout: 240_000 })

test('runs a real temporary visual review without changing inspection history', async ({ page }) => {
  test.skip(!imagePath, 'Set INSPECTAI_TEST_IMAGE to a PCB image')
  await page.goto('/new-inspection')
  await expect(page.getByText('Automatic board identification')).toBeVisible({ timeout: 150_000 })
  const before = await page.request.get('/api/v1/analytics/summary')
  expect(before.ok()).toBeTruthy()
  await page.getByText('Advanced options').click()
  await page.getByRole('button', { name: /Other boards/ }).click()
  await expect(page.getByText(/209 of 402 normal photos/)).toBeVisible()
  await page.getByLabel('Choose a PCB image').setInputFiles(imagePath!)
  await page.getByRole('button', { name: 'Run visual review' }).click()
  await expect(page.getByRole('heading', { name: 'Visual review', exact: true })).toBeVisible({ timeout: 60_000 })
  if (process.env.INSPECTAI_TEST_SCREENING_ID) {
    await expect(page.getByText(`Model ${process.env.INSPECTAI_TEST_SCREENING_ID}`, { exact: false })).toBeVisible()
  }
  for (const alt of ['Original PCB', 'Anomaly heatmap overlay']) {
    await expect.poll(() => page.getByAltText(alt).evaluate((img) => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(100)
  }
  await page.getByRole('button', { name: 'Mask', exact: true }).click()
  await expect.poll(() => page.getByAltText('Anomaly mask').evaluate((img) => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(100)
  if (process.env.INSPECTAI_TEST_SOLDER_ID) {
    await page.getByRole('button', { name: 'Solder review' }).click()
    await expect(page.getByText(/A clear mask cannot confirm/)).toBeVisible()
    await expect(page.getByAltText('Anomaly mask')).toHaveCount(0)
    await page.getByRole('button', { name: 'Run visual review' }).click()
    await expect(page.getByText(`Model ${process.env.INSPECTAI_TEST_SOLDER_ID}`, { exact: false })).toBeVisible({ timeout: 60_000 })
    if (process.env.INSPECTAI_TEST_V4 === '1') {
      await expect(page.getByText(/Full image and 20 overlapping tiles/)).toBeVisible()
      await expect(page.getByText(/189 of 255/)).toBeVisible()
    }
    await expect.poll(() => page.getByAltText('Anomaly heatmap overlay').evaluate((img) => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(100)
  }
  if (process.env.INSPECTAI_TEST_ENSEMBLE_ID) {
    await page.getByRole('button', { name: 'Combined review' }).click()
    await page.getByRole('button', { name: 'Run visual review' }).click()
    await expect(page.getByText(`Model ${process.env.INSPECTAI_TEST_ENSEMBLE_ID}`, { exact: false })).toBeVisible({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Agreement', exact: true }).click()
    await expect.poll(() => page.getByAltText('Shared highlights').evaluate((img) => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(100)
    await page.getByText('Compare model results').click()
    await page.getByRole('button', { name: 'Solder · V4' }).click()
    await expect(page.getByText(`Model ${process.env.INSPECTAI_TEST_SOLDER_ID}`, { exact: false })).toBeVisible()
  }
  const after = await page.request.get('/api/v1/analytics/summary')
  expect(await after.json()).toEqual(await before.json())
})

test('saves a real PatchCore inspection and report through the browser', async ({ page }) => {
  test.skip(!imagePath, 'Set INSPECTAI_TEST_IMAGE to a PCB image')
  await page.goto('/new-inspection')
  await page.getByLabel('Choose a PCB image').setInputFiles(imagePath!)
  await page.getByRole('button', { name: 'Run inspection' }).click()
  await expect(page.getByRole('heading', { name: basename(imagePath!) })).toBeVisible({ timeout: 150_000 })
  const original = page.getByAltText('Original PCB')
  await expect(original).toHaveJSProperty('complete', true)
  expect(await original.evaluate((image) => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(10)
  await page.getByRole('slider', { name: 'Heatmap opacity' }).fill('65')
  await expect(page.getByAltText('Anomaly heatmap overlay')).toHaveCSS('opacity', '0.65')
  await page.getByRole('button', { name: 'Generate report' }).click()
  await expect(page.getByText('Report saved.')).toBeVisible()
  await page.reload()
  await expect(page.getByText('Latest report')).toBeVisible()
  await page.getByRole('link', { name: 'Dashboard', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Inspection activity' })).toBeVisible()
  await expect(page.getByRole('link', { name: new RegExp(basename(imagePath!)) }).first()).toBeVisible()
  if (process.env.INSPECTAI_TEST_SCREENSHOT) {
    await page.screenshot({ path: process.env.INSPECTAI_TEST_SCREENSHOT, fullPage: true })
  }
})

test('indexes a real PDF and shows the local Ollama citation in the browser', async ({ page }) => {
  test.skip(!pdfPath, 'Set INSPECTAI_TEST_PDF to the generated connector fixture')
  await page.goto('/knowledge')
  await page.getByLabel('Choose a PDF').setInputFiles(pdfPath!)
  await page.getByLabel('Provenance').fill('Generated connector demonstration')
  await page.getByLabel('Source type').selectOption('synthetic')
  await page.getByRole('button', { name: 'Upload and index' }).click()
  const indexed = page.getByRole('status').filter({ hasText: /was indexed successfully|is already indexed/ })
  await expect(indexed).toContainText(basename(pdfPath!), { timeout: 150_000 })
  await page.getByRole('link', { name: `Ask about ${basename(pdfPath!)}` }).click()
  await page.getByLabel('Your question').fill('Which test connector is used for the bench continuity test?')
  await page.getByRole('button', { name: 'Send' }).click()
  await expect(page.getByText('Page 1')).toBeVisible({ timeout: 70_000 })
  await page.getByText('Page 1').click()
  await expect(page.getByRole('blockquote')).toContainText('J17')
  await page.getByRole('link', { name: 'Knowledge Base', exact: true }).click()
  await page.getByRole('button', { name: `Remove ${basename(pdfPath!)}` }).click()
  await page.getByRole('button', { name: 'Remove document', exact: true }).click()
  await expect(page.getByText(`${basename(pdfPath!)} was removed.`, { exact: true })).toBeVisible()
})
