// node web/parity.test.mjs  -> checks the JS scorer against LightGBM's own predictions
import { readFileSync } from "node:fs";
import { buildFeatures, score } from "./model.js";

const here = new URL(".", import.meta.url);
const model = JSON.parse(readFileSync(new URL("data/model.json", here)));
const check = JSON.parse(readFileSync(new URL("../model/parity_check.json", here)));
const samples = JSON.parse(readFileSync(new URL("data/samples.json", here)));
let fail = 0;

// 1) 2,000 random held-out rows, features as computed in Python
let maxDiff = 0, flips = 0;
check.X.forEach((x, i) => {
  const { p } = score(model, x.map(Math.fround));
  maxDiff = Math.max(maxDiff, Math.abs(p - check.p[i]));
  if ((p >= model.threshold) !== (check.p[i] >= model.threshold)) flips++;
});
console.log(`parity: ${check.X.length} rows, max |p_js - p_lightgbm| = ${maxDiff.toExponential(2)}, verdict flips = ${flips}`);
if (maxDiff > 1e-4 || flips) fail++;

// 2) demo transactions: build features from the raw transaction in JS, compare score and TreeSHAP to Python's
let maxS = 0, maxShap = 0;
for (const s of samples) {
  const tx = { ...s.tx, hour: s.tx.step % 24, destIsMerchant: s.tx.nameDest.startsWith("M") };
  const r = score(model, buildFeatures(tx, model.features), true);
  maxS = Math.max(maxS, Math.abs(r.p - s.score));
  const sum = r.bias + r.contrib.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - r.raw) > 1e-5) { console.log("contributions don't add up", sum, r.raw); fail++; }
  model.features.forEach((f, i) => { maxShap = Math.max(maxShap, Math.abs(r.contrib[i] - s.shap[f])); });
  maxShap = Math.max(maxShap, Math.abs(r.bias - s.bias));
}
console.log(`samples: ${samples.length} raw transactions, max score diff = ${maxS.toExponential(2)}`);
console.log(`TreeSHAP: max |js - lightgbm pred_contrib| = ${maxShap.toExponential(2)} (Python values are rounded to 4 decimals)`);
if (maxS > 1e-5 || maxShap > 2e-4) fail++;

console.log(fail ? "FAIL" : "OK");
process.exit(fail ? 1 : 0);
