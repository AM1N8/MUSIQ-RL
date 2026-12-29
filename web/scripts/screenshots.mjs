// Retake the README illustrations. Needs a running app with an empty history, Chromium or
// Chrome, and ffmpeg for the animation:
//   MUSIQ_DB=$(mktemp -u).db uv run musiq serve &
//   CHROME=$(which chromium) node web/scripts/screenshots.mjs
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const APP = process.env.MUSIQ_URL ?? 'http://127.0.0.1:8000'
const OUT = fileURLToPath(new URL('../../docs/images/', import.meta.url))
// Someone who came for jazz and soul: likes what is close to it, skips what is not.
const REACTIONS = ['l', 'f', 's', 'l', 'p', 'l', 'd', 'f', 'l', 'l']

mkdirSync(OUT, { recursive: true })
const browser = await chromium.launch({ executablePath: process.env.CHROME ?? '/usr/bin/chromium' })
const problems = []

async function visit(path, { width = 1440, height = 900, scale = 1.5, finish = 'silver' } = {}) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale })
  await context.addInitScript((f) => localStorage.setItem('musiq.finish', f), finish)
  const page = await context.newPage()
  // The hour is an input to the agents, so fix it: retakes then differ only where the app does.
  await page.clock.setFixedTime(new Date('2026-06-01T19:30:00'))
  page.on('pageerror', (error) => problems.push(`${path}: ${error.message}`))
  await page.goto(APP + path)
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
  return page
}
const save = (target, name, options) => target.screenshot({ path: join(OUT, `${name}.png`), ...options })

// Listen: an animation of one session, then stills of it in the black finish and on a phone.
let page = await visit('/')
await page.getByRole('button', { name: /^Jazz & Blues/ }).click()
await page.getByRole('button', { name: /^Soul & R&B/ }).click()
await page.evaluate(() => document.activeElement.blur())
await page.waitForTimeout(1300)
const frames = mkdtempSync(join(tmpdir(), 'musiq-'))
const frame = (i) => page.screenshot({ path: join(frames, `${String(i).padStart(2, '0')}.png`) })
await frame(0)
for (const [i, key] of REACTIONS.entries()) {
  await page.keyboard.press(key)
  await page.waitForTimeout(1000)
  await frame(i + 1)
}
execFileSync('ffmpeg', [
  '-y', '-loglevel', 'error', '-framerate', '0.8', '-i', join(frames, '%02d.png'),
  '-vf', 'scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none',
  join(OUT, 'demo.gif'),
])
rmSync(frames, { recursive: true })
const session = await page.evaluate(() => localStorage.getItem('musiq.session'))

const resume = async (options) => {
  const copy = await visit('/versus', options)
  await copy.evaluate((id) => localStorage.setItem('musiq.session', id), session)
  await copy.goto(APP)
  await copy.waitForTimeout(1200)
  return copy
}
await save(await resume({ finish: 'black' }), 'listen-black')
await save(await resume({ width: 390, height: 844, scale: 2 }), 'phone')

page = await visit('/versus')
await page.waitForTimeout(6000)
await page.getByRole('button', { name: /^Play to/ }).click()
await page.getByRole('columnheader', { name: 'Tracks heard' }).waitFor({ timeout: 60_000 })
await page.waitForTimeout(400)
await save(page.locator('.arena'), 'versus')
await save(page.locator('.arena + .glass'), 'versus-400')

page = await visit('/lab')
await page.getByRole('button', { name: 'Start training' }).click()
await page.getByRole('button', { name: 'Listen to it' }).waitFor({ timeout: 300_000 })
await page.mouse.move(0, 0)
await save(page, 'lab', { fullPage: true })

page = await visit('/results')
await page.waitForTimeout(600)
// The chart with its legend, without the table underneath.
const panel = page.locator('.page > .glass').first()
await panel.scrollIntoViewIfNeeded()
const box = await panel.boundingBox()
const legend = await panel.locator('.legend').boundingBox()
await save(page, 'benchmark', { clip: { ...box, height: legend.y + legend.height + 20 - box.y } })
await save(page.locator('.ablations'), 'ablations')

await save(await visit('/history', { finish: 'black' }), 'history')
await browser.close()
if (problems.length) throw new Error(problems.join('\n'))
