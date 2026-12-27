// Run from frontend with a dedicated demo database, optionally after live.spec.ts.
import { copyFile, mkdir, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { chromium, expect, request } from '@playwright/test'
import { preview } from 'vite'

const api = process.env.INSPECTAI_API_TARGET
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(api ?? '') || process.env.INSPECTAI_DEMO !== '1') {
  throw new Error('Specify the isolated loopback API and set INSPECTAI_DEMO=1.')
}
const root = resolve('../artifacts/m8')
const destination = resolve(root, 'portfolio')
const viewport = { width: 1440, height: 1000 }
const photo = resolve('../data/raw/VisA/pcb1/Data/Images/Anomaly/054.JPG')
const pdf = resolve(root, 'Bench-test-demo.pdf')
const prompt = 'Which test connector is used for the bench continuity test?'
const samples = [
  ['pcb1', 'Normal/0003.JPG'], ['pcb2', 'Normal/0000.JPG'],
  ['pcb3', 'Normal/0000.JPG'], ['pcb4', 'Anomaly/000.JPG'],
]
const filename = ([view, file]) => view + '-' + file.split('/')[1]
const client = await request.newContext({ baseURL: api, failOnStatusCode: true, timeout: 180000 })

async function prepare() {
  const summary = await (await client.get('/api/v1/analytics/summary')).json()
  const [existing] = await (await client.get('/api/v1/inspections')).json()
  const seeded = summary.total_inspections === 1 && summary.total_reports === 1
    && existing?.image_name === '0003.JPG' && existing.model_id === 'c5e4bbfff4d81ce6'
  if ((!seeded && summary.total_inspections) || summary.total_documents) {
    throw new Error('Use an isolated, empty demo database or the live test database.')
  }
  await mkdir(destination)
  for (const sample of samples.slice(seeded ? 1 : 0)) {
    const [view, file] = sample
    const dir = view === 'pcb1' ? 'VisA' : 'VisA-extra'
    const buffer = await readFile(resolve('../data/raw', dir, view, 'Data/Images', file))
    await client.post('/api/v1/inspections', {
      multipart: { file: { name: filename(sample), mimeType: 'image/jpeg', buffer } },
    })
  }
  await client.post('/api/v1/documents', { multipart: {
    file: { name: 'Bench-test-demo.pdf', mimeType: 'application/pdf', buffer: await readFile(pdf) },
    provenance: 'Generated connector example for InspectAI', source_kind: 'synthetic',
  } })
  // Warm the two optional runtimes before starting the real-time recording.
  await client.post('/api/v1/visual-review?mode=ensemble', {
    multipart: { file: { name: '054.JPG', mimeType: 'image/jpeg', buffer: await readFile(photo) } },
  })
  await client.post('/api/v1/copilot/chat', { data: { question: prompt, source_kind: 'synthetic' } })
  return summary.total_reports
}

async function record(browser, initialReports) {
  const context = await browser.newContext({
    viewport, recordVideo: { dir: root, size: viewport }, reducedMotion: 'reduce',
  })
  const page = await context.newPage()
  const movie = page.video()
  page.setDefaultTimeout(90000)
  const button = name => page.getByRole('button', { name, exact: true })
  const visit = name => page.getByRole('navigation').getByRole('link', { name, exact: true }).click()
  const pause = ms => page.waitForTimeout(ms)
  const shot = async name => {
    await page.screenshot({ path: resolve(destination, name + '.png'), style: '#narration { visibility: hidden }' })
  }
  // Captions live outside React. No app responses, records or results are mocked.
  const caption = async (step, message) => {
    await page.evaluate(([number, text]) => {
      const bar = document.getElementById('narration') || document.createElement('div')
      bar.id = 'narration'
      bar.style.cssText = 'position:fixed;inset:auto 0 0;z-index:100000;display:flex;align-items:center;gap:28px;background:#0c2029;color:white;padding:22px 36px;font:500 21px Segoe UI,sans-serif;pointer-events:none;border-top:3px solid #39d7be'
      const label = document.createElement('strong')
      label.style.cssText = 'color:#6de5d2;letter-spacing:2px;font-size:17px'
      label.textContent = 'INSPECT AI   /   ' + number
      bar.replaceChildren(label, text)
      document.body.append(bar)
    }, [step, message])
  }
  try {
    await page.goto('http://127.0.0.1:5178/')
    await page.getByText('Inspection activity', { exact: true }).waitFor()
    await caption('01', 'Four saved inspections from the VisA dataset. This dashboard summarizes this demo workspace.')
    await shot('dashboard')
    await pause(3600)
    await visit('New Inspection')
    await page.getByText('Automatic board identification').waitFor()
    await page.getByLabel('Choose a PCB image').setInputFiles(photo)
    await page.getByAltText('Selected PCB').waitFor()
    await caption('02', 'Upload a front view. InspectAI matches the board layout before it selects a calibrated model.')
    await pause(3400)
    await button('Run inspection').click()
    await page.getByAltText('Anomaly heatmap overlay').waitFor()
    await caption('03', 'PatchCore flagged this photo. The score measures visual difference from the normal reference set.')
    await pause(1800)
    await button('Original').click()
    await pause(1500)
    await button('Overlay').click()
    const slider = page.getByRole('slider')
    for (const value of ['10', '25', '40', '55', '65']) {
      await slider.fill(value)
      await pause(220)
    }
    await shot('inspection')
    await pause(1900)
    await button('Mask').click()
    await caption('04', 'The mask marks pixels above the localization threshold. A technician still needs to examine the board.')
    await pause(3100)
    await button('Overlay').click()
    await page.evaluate(() => window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' }))
    await pause(850)
    await button('Generate report').click()
    await page.getByText('Report saved.').waitFor()
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight))
    await caption('05', 'The saved report links the observed result to its inspection. No document is required.')
    await shot('report')
    await pause(3200)
    await visit('New Inspection')
    await button('Unsupported boards').click()
    await page.getByLabel('Choose a PCB image').setInputFiles(photo)
    await caption('06', 'For comparison, run the same photo in manual review mode. V2 and V4 share one upload.')
    await pause(1900)
    await button('Run visual review').click()
    await page.getByAltText('Anomaly heatmap overlay').waitFor()
    await shot('review')
    await pause(2100)
    await button('Agreement').click()
    await page.getByAltText('Shared highlights').waitFor()
    await caption('07', 'White marks show overlap between the reviewers. This mode saves no verdict or history entry.')
    await pause(3200)
    await visit('Knowledge Base')
    const ask = page.getByRole('link', { name: 'Ask about Bench-test-demo.pdf' })
    await ask.waitFor()
    await caption('08', 'The knowledge base holds one synthetic PDF. It describes a demonstration bench test.')
    await pause(2800)
    await ask.click()
    await page.getByLabel('Your question').fill(prompt)
    await pause(1100)
    await button('Send').click()
    await page.getByText('Page 1', { exact: false }).click()
    await expect(page.getByRole('blockquote')).toContainText('J17')
    await caption('09', 'The copilot quotes the selected sentence. Open the citation to verify the page and source.')
    await pause(650)
    await shot('citation')
    await pause(3100)
    await page.getByLabel('Your question').fill('When was the last warehouse inventory audit?')
    await button('Send').click()
    await page.getByText('Insufficient evidence', { exact: true }).waitFor()
    await caption('10', 'The PDF has no inventory records. The copilot declines to answer.')
    await pause(3200)
    await visit('Model Performance')
    await page.getByText('PatchCore by board view').waitFor()
    await page.getByText('c5e4bbfff4d81ce6').waitFor()
    await caption('11', 'On 802 supported VisA images, PatchCore made 734 correct decisions, missed 40 anomalies and raised 28 false alarms.')
    await shot('models')
    await pause(4200)
    await caption('END', 'VisA images by Zou et al. (2022) · CC BY 4.0 · InspectAI adds overlays and masks. See docs/dataset.md.')
    await pause(3500)
  } finally {
    await context.close()
  }
  await movie.saveAs(resolve(destination, 'inspectai.webm'))
  const summary = await (await client.get('/api/v1/analytics/summary')).json()
  expect(summary.total_inspections).toBe(5)
  expect(summary.total_reports).toBe(initialReports + 1)
  await copyFile('portfolio.html', resolve(destination, 'index.html'))
  console.log(destination, summary)
}

try {
  const initialReports = await prepare()
  const server = await preview({ preview: { host: '127.0.0.1', strictPort: true, port: 5178 } })
  try {
    const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL })
    try { await record(browser, initialReports) } finally { await browser.close() }
  } finally { server.httpServer.close() }
} finally { await client.dispose() }
