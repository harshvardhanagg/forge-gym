// One hidden browser shared by every review tool, so taking a picture never starts another copy of Chrome.
//   const page = await open({ width: 390, height: 844, scale: 2, mobile: true })
//   await page.go('http://127.0.0.1:8765/form/?e=squat'); await page.until("window.formViewer?.raf"); await page.run('js'); await page.shot('out.png'); await page.close()
// Each page has its own empty storage and disappears with the process that opened it. Stop the browser with: node browser.mjs stop
import { spawn } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'

const HOME = '/tmp/forge-browser'
const PLACES = 4            // pages at once; the rest wait their turn
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const sleep = ms => new Promise(r => setTimeout(r, ms))
const alive = pid => { try { return pid > 0 && process.kill(pid, 0) } catch { return false } }
const number = file => { try { return +readFileSync(file, 'utf8').split('\n')[0] } catch { return 0 } }

/** Waits for one of `count` places. A place is a folder naming the process that holds it; those of dead processes are freed. */
async function take(name, count) {
  mkdirSync(HOME, { recursive: true })
  for (;;) {
    for (let i = 0; i < count; i++) {
      const place = `${HOME}/${name}-${i}`
      try {
        mkdirSync(place)
        writeFileSync(`${place}/pid`, String(process.pid))
        return () => rmSync(place, { recursive: true, force: true })
      } catch {}
      const holder = number(`${place}/pid`)
      if (holder && !alive(holder)) rmSync(place, { recursive: true, force: true })
    }
    await sleep(150)
  }
}

async function address() {
  try {
    const port = number(`${HOME}/profile/DevToolsActivePort`)
    return port && (await (await fetch(`http://127.0.0.1:${port}/json/version`, { signal: AbortSignal.timeout(5000) })).json()).webSocketDebuggerUrl
  } catch { return null }
}

async function browser() {
  const release = await take('start', 1)
  try {
    if (!alive(number(`${HOME}/pid`))) {
      rmSync(`${HOME}/profile`, { recursive: true, force: true })
      const child = spawn(CHROME, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${HOME}/profile`, '--no-first-run', '--no-default-browser-check',
        '--disable-extensions', '--hide-scrollbars', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
        'about:blank'], { stdio: 'ignore', detached: true })
      child.unref()
      writeFileSync(`${HOME}/pid`, String(child.pid))
    }
    for (let i = 0; i < 300; i++) {
      const found = await address()
      if (found) return found
      await sleep(200)
    }
    throw new Error('the shared browser does not answer')
  } finally { release() }
}

export async function open({ width = 1280, height = 900, scale = 1, mobile = false } = {}) {
  const release = await take('page', PLACES)
  const ws = new WebSocket(await browser())
  await new Promise((r, stop) => { ws.addEventListener('open', r, { once: true }); ws.addEventListener('error', stop, { once: true }) })
  let n = 0, session
  const waiting = new Map(), problems = []
  ws.addEventListener('message', ({ data }) => {
    const m = JSON.parse(data), p = m.params
    if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id) }
    else if (m.method === 'Runtime.exceptionThrown') problems.push(`exception: ${p.exceptionDetails.exception?.description || p.exceptionDetails.text}`)
    else if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(p.type)) problems.push(`${p.type}: ${p.args.map(a => a.value ?? a.description).join(' ')}`)
    else if (m.method === 'Network.responseReceived' && p.response.status >= 400) problems.push(`${p.response.status}: ${p.response.url}`)
  })
  const send = (method, params = {}) => new Promise(r => { waiting.set(++n, r); ws.send(JSON.stringify({ id: n, method, params, sessionId: session })) })
  const { result: { browserContextId } } = await send('Target.createBrowserContext', { disposeOnDetach: true })
  const { result: { targetId } } = await send('Target.createTarget', { url: 'about:blank', browserContextId, width, height })
  session = (await send('Target.attachToTarget', { targetId, flatten: true })).result.sessionId
  await Promise.all(['Runtime.enable', 'Page.enable', 'Network.enable'].map(m => send(m)))
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile })
  const page = {
    send, problems,
    go: url => send('Page.navigate', { url }),
    async run(expression) {
      const { result } = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true })
      if (result?.exceptionDetails) return `ERROR ${result.exceptionDetails.exception?.description || result.exceptionDetails.text}`
      return result?.result?.value
    },
    async until(expression, seconds = 40) {
      for (let i = 0; i < seconds * 10; i++) {
        const value = await page.run(expression)
        if (value && !String(value).startsWith('ERROR')) return value
        await sleep(100)
      }
      return false
    },
    async shot(file) { writeFileSync(file, Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).result.data, 'base64')) },
    async close() {
      session = undefined
      await Promise.race([send('Target.disposeBrowserContext', { browserContextId }), sleep(2000)])
      ws.close()
      release()
    },
  }
  return page
}

if (process.argv[1]?.endsWith('browser.mjs') && process.argv[2] === 'stop') {
  const pid = number(`${HOME}/pid`)
  if (alive(pid)) process.kill(pid)
  await sleep(500)
  rmSync(HOME, { recursive: true, force: true })
  console.log('stopped')
}
