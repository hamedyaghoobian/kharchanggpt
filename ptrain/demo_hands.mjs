// Each web-demo hand's three hidden words, as tokens, exactly as the browser's Pen.hand writes them (tuned seeds).
//   node demo_hands.mjs path/to/pen.js path/to/kharchanggpt.npz demo_hands.json
import fs from 'node:fs'
const {Pen, npz, accelerate} = await import(process.argv[2])
const b = fs.readFileSync(process.argv[3])
const pen = new Pen(await npz(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))
await accelerate(pen).catch(() => {})
fs.writeFileSync(process.argv[4], JSON.stringify(pen.writers.slice(1).map(w => pen.hand(w)?.tokens ?? null)))
