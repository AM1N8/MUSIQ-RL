// Retake the README screenshots. Needs a running app and Chromium or Chrome:
//   MUSIQ_DB=/tmp/demo.db uv run musiq serve &
//   CHROME=$(which chromium) node web/scripts/screenshots.mjs [frames-folder]
// With a folder, it also saves the frames of the demo animation there.
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const URL = process.env.MUSIQ_URL ?? 'http://127.0.0.1:8000'
const OUT = new globalThis.URL('../../docs/images/', import.meta.url).pathname
const frames = process.argv[2]
const REACTIONS = ['l', 'f', 's', 'l', 'p', 'l', 'd', 'f', 'l']

mkdirSync(OUT, { recursive: true })
const browser = await chromium.launch({ executablePath: process.env.CHROME ?? '/usr/bin/chromium' })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const problems = []
page.on('pageerror', (error) => problems.push(error.message))
const shoot = (name, options) => page.screenshot({ path: `${OUT}${name}.png`, ...options })
const open = async (path) => {
  await page.goto(URL + path)
  await page.waitForLoadState('networkidle')
  await page.mouse.move(0, 0)
}

await open('/')
await page.getByRole('button', { name: /^Jazz & Blues/ }).click()
await page.getByRole('button', { name: /^Soul & R&B/ }).click()
await page.waitForTimeout(1200)
if (frames) mkdirSync(frames, { recursive: true })
for (const [i, key] of REACTIONS.entries()) {
  if (frames) await page.screenshot({ path: `${frames}/${String(i).padStart(2, '0')}.png` })
  await page.keyboard.press(key)
  await page.waitForTimeout(900)
}
await shoot('listen')

await open('/versus')
await page.waitForTimeout(6000)
await page.getByRole('button', { name: /^Play to/ }).click()
await page.getByRole('columnheader', { name: 'Tracks heard' }).waitFor({ timeout: 60_000 })
await shoot('versus', { fullPage: true })

await open('/lab')
await page.getByRole('button', { name: 'Start training' }).click()
await page.getByRole('button', { name: 'Listen to it' }).waitFor({ timeout: 300_000 })
await shoot('lab', { fullPage: true })

await open('/results')
await page.waitForTimeout(800)
await shoot('results', { fullPage: true })

await page.getByRole('button', { name: 'Black finish' }).click()
await open('/history')
await shoot('history')
await browser.close()
if (problems.length) throw new Error(problems.join('\n'))
