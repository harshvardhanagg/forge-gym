// Saves a contact sheet: node shoot.mjs "tools/review/sheet.html?id=squat" out.png
// Needs a local server for the repository on port 8765. Every picture uses the one shared browser.
import { writeFileSync } from 'node:fs'
import { open } from './browser.mjs'

const [, , url, out] = process.argv
const page = await open()
await page.go('http://127.0.0.1:8765/' + url)
const ok = await page.until("document.title === 'done'")
const data = ok && await page.run("document.getElementById('sheet').toDataURL('image/png')")
if (data) writeFileSync(out, Buffer.from(data.split(',')[1], 'base64'))
const problems = page.problems.filter(p => !/^404: .*\/form\/content\/[\w-]+\.js$/.test(p))
console.log(data ? `saved ${out}` : 'NOT READY', [...new Set(problems)].slice(0, 8).join('\n'))
await page.close()
process.exit(0)
