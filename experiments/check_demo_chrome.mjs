// Screen-independent browser check for an already running local demo.
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const url = process.argv[2] ?? 'http://127.0.0.1:8765/'
const output = resolve(process.argv[3] ?? 'results/shadow_policy')
if (new URL(url).hostname !== '127.0.0.1') throw new Error('Use the loopback demo address')
const profile = await mkdtemp(resolve('tmp/chrome-audit-'))
const executable = process.env.FEDSHIELD_CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome = spawn(executable, [
  '--headless', '--disable-gpu', '--no-first-run', '--disable-background-networking', '--disable-sync',
  '--remote-debugging-port=0', '--window-size=1440,1050', `--user-data-dir=${profile}`, url,
], { windowsHide: true, stdio: ['ignore', 'ignore', 'inherit'] })
let ws

async function until(read, label) {
  const deadline = Date.now() + 30000
  while (Date.now() < deadline) {
    const result = await read()
    if (result) return result
    await delay(150)
  }
  throw new Error(`Timed out waiting for ${label}`)
}

try {
  const portFile = await until(async () => {
    try { return await readFile(resolve(profile, 'DevToolsActivePort'), 'utf8') }
    catch (error) { if (error.code !== 'ENOENT') throw error }
  }, 'Chrome debugging port')
  const port = Number(portFile.split('\n')[0])
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
  const page = targets.find(target => target.type === 'page' && target.url === url)
    ?? targets.find(target => target.type === 'page')
  ws = new WebSocket(page.webSocketDebuggerUrl)
  await new Promise((ok, fail) => {
    ws.addEventListener('open', ok, { once: true })
    ws.addEventListener('error', fail, { once: true })
  })
  let seq = 0
  const pending = new Map()
  const pageErrors = []
  ws.addEventListener('message', event => {
    const data = JSON.parse(event.data)
    if (data.method === 'Runtime.exceptionThrown') {
      pageErrors.push(data.params.exceptionDetails.exception?.description ?? data.params.exceptionDetails.text)
    }
    const waiter = pending.get(data.id)
    if (!waiter) return
    pending.delete(data.id)
    if (data.error) waiter.reject(new Error(data.error.message))
    else waiter.resolve(data.result)
  })
  function cdp(method, params = {}) {
    const id = ++seq
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject })
      ws.send(JSON.stringify({ id, method, params }))
    })
  }
  async function evaluate(expression) {
    const result = await cdp('Runtime.evaluate', { expression, returnByValue: true })
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.text)
    return result.result.value
  }
  const has = text => evaluate(`document.body?.innerText.includes(${JSON.stringify(text)})`)
  function click(text) {
    return until(() => evaluate(`(() => {
      const button = Array.from(document.querySelectorAll('button')).find(b =>
        !b.disabled && b.textContent.trim() === ${JSON.stringify(text)});
      if (button) { button.click(); return true; }
      return false;
    })()`), text)
  }
  async function screenshot(name, selector) {
    const clip = selector && await evaluate(`(() => {
      const rect = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
      return { x: Math.floor(rect.x + scrollX), y: Math.floor(rect.y + scrollY), width: Math.ceil(rect.width), height: Math.ceil(rect.height), scale: 1 };
    })()`)
    const result = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, ...(clip ? {clip} : {}) })
    await writeFile(resolve(output, name), Buffer.from(result.data, 'base64'))
  }

  await cdp('Runtime.enable')
  await cdp('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] })
  await until(() => has('Local API connected'), 'connected demo')
  await until(() => has('Inspect seed'), 'paired decisions')
  await screenshot('chrome-home.png')
  async function chooseFilter(index, value) {
    await evaluate(`(() => {
      const field = document.querySelectorAll('.filters select')[${index}];
      field.value = ${JSON.stringify(value)};
      field.dispatchEvent(new Event('change', {bubbles: true}));
    })()`)
  }
  await chooseFilter(0, 'repeat')
  await chooseFilter(1, 'nf_unsw_nb15_v2')
  await click('17')
  await until(() => has('10.15%'), 'seed 1017 pooled audit')
  await chooseFilter(2, 'Point')
  await click('Dark mode')
  await screenshot('chrome-point.png')
  await click('Light mode')
  await click('Open guided session')
  await click('Create demo session')
  for (let stage = 1; stage <= 8; stage++) {
    await click(`Run stage ${stage}`)
    if (stage === 6) {
      await until(() => has('Still sealed'), 'sealed audit on confirmation screen')
      const shadowCells = await evaluate(`Array.from(document.querySelectorAll('.stage-evidence tbody tr'))
        .map(row => row.cells[2].textContent).filter(text => text !== '—').length`)
      if (shadowCells > 1) throw new Error('More than one candidate reached confirmation')
      await screenshot('chrome-confirmation.png')
      console.log(JSON.stringify({ stage, shadowCells, audit: 'sealed' }))
    }
  }
  await until(() => has('Audit revealed after decision lock'), 'completed audit reveal')
  await screenshot('chrome-audit.png')
  await click('Results workbench')
  await click('Analyze window')
  await until(() => has('Largest marginal divergences'), 'real replay diagnostics')
  await screenshot('chrome-workbench.png')
  await click('Recovery evidence')
  await until(() => has('Paired shadow-policy results'), 'saved paired evidence')
  await screenshot('chrome-evidence.png')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await click('Start-to-finish demo')
  const dimensions = await evaluate('({viewport: innerWidth, content: document.documentElement.scrollWidth})')
  if (dimensions.content > dimensions.viewport + 2) throw new Error(`Mobile page overflow: ${JSON.stringify(dimensions)}`)
  await click('Home')
  await until(() => has('Clean-label resumptions'), 'mobile workspace')
  if (await evaluate('document.documentElement.scrollWidth > innerWidth + 2')) throw new Error('Home exceeds viewport')
  await screenshot('chrome-home-mobile.png')
  await evaluate('history.back()')
  await until(() => has('Audit revealed after decision lock'), 'back navigation restores session')
  if (pageErrors.length) throw new Error(pageErrors.join('\n'))
  console.log(JSON.stringify({ browser: await evaluate('navigator.userAgent'),
    checks: ['eight-stage recovery', 'audit lock', 'saved-model replay', 'paired evidence', 'mobile page width'],
    dimensions, pageErrors, temporaryProfile: profile }))
} finally {
  ws?.close()
  chrome.kill()
}
