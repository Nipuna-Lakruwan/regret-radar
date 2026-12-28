// The final models, rewritten to run in the browser. Checked against Python by tests/check_web.mjs.
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5'
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
const sigmoid = x => 1 / (1 + Math.exp(-x))
const squash = p => { p = Math.min(Math.max(p, 1e-4), 1 - 1e-4); return Math.log(p / (1 - p)) }

export function clean(text) { return text.toLowerCase().normalize('NFKD').replace(/\p{M}/gu, '') }

export function wordTerms(text, pairs) {
  const w = clean(text).match(/[\p{L}\p{N}_]{2,}/gu) || []
  return pairs ? w.concat(w.slice(1).map((x, i) => w[i] + ' ' + x)) : w
}

export function pieceTerms(text) {
  const out = []
  for (const word of clean(text).split(/\s+/).filter(Boolean)) {
    const c = [' ', ...word, ' ']
    for (let n = 3; n <= 5; n++) {
      out.push(c.slice(0, n).join(''))
      let i = 0
      while (i + n < c.length) { i++; out.push(c.slice(i, i + n).join('')) }
      if (i === 0) break // a short word is counted once
    }
  }
  return out
}

function tfidf(model, terms) {
  const count = new Map()
  for (const t of terms) { const i = model.index.get(t); if (i !== undefined) count.set(i, (count.get(i) || 0) + 1) }
  let sum = 0
  for (const [i, n] of count) { const v = (1 + Math.log(n)) * model.idf[i]; count.set(i, v); sum += v * v }
  const size = Math.sqrt(sum) || 1
  for (const [i, v] of count) count.set(i, v / size)
  return count
}

const linear = (m, values) => { let s = m.bias; for (const [i, v] of values) s += m.coef[i] * v; return s }

export function sentences(text) { return (text.match(/[^.!?\n]+[.!?\n]*\s*|[.!?\n]+\s*/g) || []).filter(s => s.trim()) }

export class Engine {
  constructor(data, encode) {
    Object.assign(this, data, { encode })
    for (const m of [this.word, this.char, this.light]) m.index = new Map(m.terms.map((t, i) => [t, i]))
    this.row = new Map(this.places.map((p, i) => [p.name, i]))
  }

  options() {
    const places = {}
    for (const p of this.places) (places[p.type] ||= []).push(p.name)
    return { places: Object.fromEntries(Object.entries(places).sort()), countries: this.countries.slice(0, -1), average: this.average,
      last: this.last, scores: this.scores, reviews: this.places.reduce((s, p) => s + p.reviews, 0) }
  }

  before({ place, month, country }) {
    const here = this.places[this.row.get(place)]
    if (!here) throw Error('That place is not in the data.')
    const c = Math.max(this.countries.indexOf(country), -1), k = c < 0 ? this.countries.length - 1 : c
    const months = here.risk[k], p = months[month - 1]
    const swaps = this.places.filter(x => x.type === here.type && x !== here).map(x => ({ place: x.name, district: x.district, chance: x.risk[k][month - 1] }))
      .sort((a, b) => a.chance - b.chance).slice(0, 3).filter(x => x.chance < p - .02)
    return { place, district: here.district, type: here.type, month: MONTHS[month - 1], chance: p, average: this.average, past: here.past,
      level: p >= this.high ? 'high' : p >= this.average * .75 ? 'medium' : 'low', reviews: here.reviews, by_month: months, unhappy: here.complaints.unhappy, swaps,
      complaints: Object.keys(this.themes).map(t => ({ theme: t, share: here.complaints[t] || 0 })).sort((a, b) => b.share - a.share).filter(x => x.share > 0).slice(0, 4) }
  }

  score(text, vector, row) {
    const full = '. ' + text
    const w = linear(this.word, tfidf(this.word, wordTerms(full, true)))
    const c = linear(this.char, tfidf(this.char, pieceTerms(full)))
    const x = tfidf(this.light, wordTerms(full, false)), n = this.light.terms.length, h = this.history[row]
    let boosted = 0
    for (let t of this.light.trees) {
      while (typeof t !== 'number') { const v = t[0] < n ? Math.fround(x.get(t[0]) || 0) : h[t[0] - n]; t = v <= t[1] ? t[2] : t[3] }
      boosted += t
    }
    let m = this.meaning.bias
    for (let i = 0; i < vector.length; i++) m += this.meaning.coef[i] * vector[i]
    const parts = [w, c, boosted, m].map(z => squash(sigmoid(z))).concat(this.before_logit[row])
    return sigmoid(parts.reduce((s, v, i) => s + v * this.final.coef[i], this.final.bias))
  }

  async after({ text, place }) {
    text = text.trim()
    if (text.length < 15 || text.split(/\s+/).length < 3) throw Error('Please write at least one full sentence.')
    const row = place ? this.row.get(place) + 1 : 0
    const parts = sentences(text).slice(0, 40)
    const texts = [text].concat(parts.length > 1 ? parts.map((_, i) => parts.filter((_, j) => j !== i).join('')) : [])
    const p = []
    for (const t of texts) p.push(this.score(t, await this.encode('. ' + t), row))
    const effect = p.length > 1 ? p.slice(1).map(x => p[0] - x) : [p[0] - this.average]
    const low = text.toLowerCase()
    return { chance: p[0], unhappy: p[0] >= this.cutoff, cutoff: this.cutoff, sentences: parts.map((s, i) => ({ text: s, effect: effect[i] })),
      themes: Object.keys(this.themes).filter(t => new RegExp(this.themes[t]).test(low)), expected: place ? this.expected[row] : null }
  }
}

// DistilBERT: first-token vector plus the average vector, scaled to length 1
export function pool(data, size) {
  const n = data.length / size, v = new Float64Array(size)
  for (let i = 0; i < n; i++) for (let j = 0; j < size; j++) v[j] += data[i * size + j] / n
  let s = 0
  for (let j = 0; j < size; j++) { v[j] += data[j]; s += v[j] ** 2 }
  return v.map(x => x / Math.sqrt(s))
}

// Long reviews are cut to 256 pieces. Python keeps the end marker (102) when it cuts; this library drops it.
export const encoder = (tok, net) => async text => {
  const x = tok(text, { truncation: true, max_length: 256 }), ids = x.input_ids.data
  ids[ids.length - 1] = 102n
  const { last_hidden_state: h } = await net(x)
  return pool(h.data, h.dims[2])
}

if (typeof window !== 'undefined' && document.getElementById('f2')) {
  const engine = fetch('radar.json').then(r => { if (!r.ok) throw Error('The model file did not load.'); return r.json() }).then(d => new Engine(d))
  let language
  const load = () => language ||= (async () => {
    const T = await import(LIB)
    T.env.allowRemoteModels = false
    T.env.allowLocalModels = true
    T.env.localModelPath = new URL('model/', location.href).href
    const seen = {}
    const progress_callback = e => { if (e.status === 'progress') { seen[e.file] = [e.loaded, e.total]; const [a, b] = Object.values(seen).reduce((s, x) => [s[0] + x[0], s[1] + x[1]], [0, 0]); window.radarProgress?.(a / 1e6, b / 1e6) } }
    const tok = await T.AutoTokenizer.from_pretrained('distilbert')
    const net = await T.AutoModel.from_pretrained('distilbert', { dtype: 'q8', device: 'wasm', progress_callback })
    return encoder(tok, net)
  })().catch(e => { language = null; console.error(e); throw Error('The language model did not load. Check your connection and try again.') })
  window.radarWarm = () => load().catch(() => {}) // start the download when the review tab opens
  window.radarLocal = async (url, body) => {
    const e = await engine
    if (url.endsWith('options')) return e.options()
    if (url.endsWith('before')) return e.before(body)
    e.encode = await load()
    return e.after(body)
  }
}
