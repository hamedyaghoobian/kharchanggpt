// Every hand's candidate seed words for the web demo, sampled exactly as the browser's Pen.hand samples them
// (three words at temperature 0.8, seeds h+k for k < K). tune_hands.py then picks the most legible per hand.
//   node hand_seeds.mjs path/to/pen.js path/to/kharchanggpt.npz hand_cands.json 12
import fs from 'node:fs'
const {Pen, npz, accelerate, mulberry} = await import(process.argv[2])
const b = fs.readFileSync(process.argv[3]), K = +process.argv[5]
const pen = new Pen(await npz(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))
await accelerate(pen).catch(()=>{})
const HAND = 'باران دریا سلام', out = []
const W = pen.writers.slice(1)
for (const [i, writer] of W.entries()) {
  let h = 0x811c9dc5
  for (const c of writer) h = Math.imul(h ^ c.codePointAt(0), 16777619)
  const cands = []
  for (let k = 0; k < K; k++) {
    const t = pen.tokens(HAND, writer, [], 0.8, null, mulberry(h + k))
    cands.push(t.length === 3 && t.every(x => x.length) ? t : null)
  }
  out.push({index: i + 1, writer, cands})
  if (i % 20 === 0) console.log(i, new Date().toISOString())
}
fs.writeFileSync(process.argv[4], JSON.stringify(out))
