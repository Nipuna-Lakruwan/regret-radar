// Does the browser engine give Python's answers? Run: node tests/check_web.mjs
import { readFileSync } from 'node:fs'
import { Engine, sentences } from '../web/engine.js'
const read = f => JSON.parse(readFileSync(new URL(f, import.meta.url)))
const e = new Engine(read('../web/radar.json')), { reviews, trips } = read('../data/processed/web_checks.json')
let worst = 0
for (const r of reviews) worst = Math.max(worst, Math.abs(e.score(r.text, r.vector, e.row.get(r.place) + 1) - r.small))
let trip = 0, words = 0
for (const t of trips) {
  const a = e.before(t), b = t.answer
  trip = Math.max(trip, ...a.by_month.map((x, i) => Math.abs(x - b.by_month[i])))
  if (a.level !== b.level || JSON.stringify(a.complaints) !== JSON.stringify(b.complaints) || a.swaps.length !== b.swaps.length) { words++; console.log(t.place, a.level, b.level, a.swaps, b.swaps) }
}
const kept = reviews.every(r => sentences(r.text).join('').trim() === r.text.trim())
console.log(`${reviews.length} reviews, largest gap ${worst.toExponential(1)}; ${trips.length} trips, largest gap ${trip.toExponential(1)}, ${words} different; sentences keep all text: ${kept}`)
process.exit(worst < 1e-3 && trip < 1e-4 && !words && kept ? 0 : 1)
