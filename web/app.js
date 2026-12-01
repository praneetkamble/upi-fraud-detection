import { buildFeatures, score } from "./model.js";

const $ = (s) => document.querySelector(s);
const fmt = (n) => n.toLocaleString("en-IN");
const pct = (x) => (x * 100).toFixed(x >= 0.9995 && x < 1 ? 2 : 1) + "%";

const LABELS = {
  amount: "Amount", hour: "Hour of day", type_CASH_OUT: "Is cash out", type_TRANSFER: "Is transfer",
  type_PAYMENT: "Is payment", type_CASH_IN: "Is cash in", type_DEBIT: "Is debit",
  oldbalanceOrg: "Sender's balance", oldbalanceDest: "Receiver's balance", amount_to_balance: "Amount ÷ sender balance",
  sends_whole_balance: "Sends whole balance", dest_is_merchant: "Receiver is merchant",
};

const [model, samples, metrics] = await Promise.all(
  ["data/model.json", "data/samples.json", "data/metrics.json"].map((u) => fetch(u).then((r) => r.json()))
);
const byName = Object.fromEntries(metrics.results.map((r) => [r.model, r]));
const main = byName["LightGBM"], rule = byName["Rule: sender sends exactly their whole balance"];
const noBal = byName["LightGBM, no balance columns"];
const te = metrics.split.test;

// ---------- header stats ----------
$("#stats").innerHTML = [
  [pct(main.recall), `of test-set fraud caught (${fmt(main.confusion.tp)} of ${fmt(te.fraud)})`],
  [fmt(main.confusion.fp), `false alarms on ${fmt(te.rows - te.fraud)} normal transactions`],
  [main.pr_auc.toFixed(4), "PR-AUC (held-out, last 20% by time)"],
  [fmt(metrics.split.train.rows + metrics.split.val.rows + te.rows), "transactions in the dataset"],
].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");

// ---------- presets ----------
const groups = { "caught fraud": ["t-caught", "Fraud, caught"], "missed fraud": ["t-missed", "Fraud, missed"], normal: ["t-normal", "Normal"] };
const picks = [];
for (const g of Object.keys(groups)) picks.push(...samples.filter((s) => s.group === g).slice(0, g === "normal" ? 3 : 2));
$("#presets").innerHTML = picks.map((s, i) => {
  const [cls, label] = groups[s.group];
  return `<button type="button" data-i="${i}"><span class="tag ${cls}">${label}</span>${s.tx.type.replace("_", " ").toLowerCase()} · ${fmt(Math.round(s.tx.amount))}</button>`;
}).join("");

const form = $("#form");
let current = null;
function load(s) {
  current = s;
  form.type.value = s.tx.type;
  form.amount.value = s.tx.amount;
  form.oldbalanceOrg.value = s.tx.oldbalanceOrg;
  form.oldbalanceDest.value = s.tx.oldbalanceDest;
  form.hour.value = s.tx.step % 24;
  form.destIsMerchant.checked = s.tx.nameDest.startsWith("M");
  render();
}
$("#presets").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  document.querySelectorAll("#presets button").forEach((x) => x.classList.toggle("on", x === b));
  load(picks[+b.dataset.i]);
});
form.addEventListener("input", () => { current = null; document.querySelectorAll("#presets button").forEach((x) => x.classList.remove("on")); render(); });

// ---------- scoring ----------
function render() {
  const tx = {
    type: form.type.value, amount: +form.amount.value || 0, oldbalanceOrg: +form.oldbalanceOrg.value || 0,
    oldbalanceDest: +form.oldbalanceDest.value || 0, hour: Math.min(23, Math.max(0, Math.round(+form.hour.value || 0))),
    destIsMerchant: form.destIsMerchant.checked,
  };
  const r = score(model, buildFeatures(tx, model.features), true);
  const flagged = r.p >= model.threshold;
  const maxP = 0.62; // highest score this model gives on the test set is ~0.61
  const items = model.features.map((f, i) => [f, r.contrib[i]]).filter(([, v]) => Math.abs(v) > 0.005)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
  const big = Math.max(1, ...items.map(([, v]) => Math.abs(v)));
  const bars = items.map(([f, v]) => {
    const w = (Math.abs(v) / big) * 50;
    const style = v > 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`;
    const xv = buildFeatures(tx, model.features)[model.features.indexOf(f)];
    const yn = /^type_|sends_whole|dest_is/.test(f) ? (xv ? ": yes" : ": no") : "";
    return `<div class="bar"><span>${LABELS[f]}${yn}</span><div class="track"><div class="fill ${v > 0 ? "up" : "down"}" style="${style}"></div></div><span class="val">${v > 0 ? "+" : ""}${v.toFixed(2)}</span></div>`;
  }).join("");
  let truth = "";
  if (current) {
    const right = (current.label === 1) === flagged;
    truth = `<p class="truth">This is a real test-set transaction. Its true label is <strong>${current.label ? "fraud" : "normal"}</strong>, so the model got it <strong>${right ? "right" : "wrong"}</strong>.</p>`;
    if (current.group === "missed fraud" && current.tx.amount === 1e7)
      truth += `<p class="small">Almost every fraud this model misses is a transfer of exactly 10,000,000 from an account holding more than that. PaySim caps a single transfer at 10 million, so its fraudsters split big balances into several transfers, and these don't look like "emptying the account".</p>`;
  }
  $("#result").innerHTML = `
    <div class="verdict"><span class="pill ${flagged ? "bad" : "ok"}">${flagged ? "Flag for review" : "Looks normal"}</span>
      <span class="small">score ${r.p.toFixed(4)} · alert cut-off ${model.threshold.toFixed(4)}</span></div>
    <div class="meter"><i style="width:${Math.min(100, (r.p / maxP) * 100)}%"></i><u style="left:${(model.threshold / maxP) * 100}%"></u></div>
    <p class="small">The score ranks transactions by risk. It isn't a calibrated probability: the model was trained with extra weight on fraud, and its highest score is about 0.61.</p>
    ${truth}
    <div class="bars"><p class="small" style="margin:0 0 6px">What pushed the score (TreeSHAP, log-odds; red = towards fraud):</p>${bars || '<p class="small">No single input stood out.</p>'}</div>`;
}
load(picks[0]);
document.querySelector("#presets button").classList.add("on");

// ---------- results ----------
$("#splitText").textContent = `Trained on the first ${fmt(metrics.split.train.rows)} transactions (simulated hours ${metrics.split.train.steps.join("–")}). ` +
  `Tested once on the last ${fmt(te.rows)} (hours ${te.steps.join("–")}), which hold ${fmt(te.fraud)} frauds. The alert cut-off was picked on the ${fmt(metrics.split.val.rows)} rows in between.`;
const rows = metrics.results.map((r) => {
  const cls = r.model === "LightGBM" ? "main" : r.model.includes("leaky") ? "leaky" : "";
  const name = r.model === "LightGBM" ? "LightGBM (this demo)" : r.model;
  return `<tr class="${cls}"><td>${name}</td><td>${pct(r.precision)}</td><td>${pct(r.recall)}</td><td>${r.pr_auc.toFixed(4)}</td><td>${fmt(r.confusion.tp)}</td><td>${fmt(r.confusion.fn)}</td><td>${fmt(r.confusion.fp)}</td></tr>`;
}).join("");
$("#table").innerHTML = `<thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>PR-AUC</th><th>Fraud caught</th><th>Fraud missed</th><th>False alarms</th></tr></thead><tbody>${rows}</tbody>`;
const c = main.confusion;
$("#confusion").innerHTML = `<h3 style="margin:0">LightGBM confusion matrix</h3><p class="small" style="margin:4px 0 0">Test set, ${fmt(te.rows)} transactions</p>
  <div class="cm"><div class="h"></div><div class="h">Flagged</div><div class="h">Not flagged</div>
  <div class="h">Fraud</div><div class="g"><b>${fmt(c.tp)}</b><br><span class="small">caught</span></div><div class="r"><b>${fmt(c.fn)}</b><br><span class="small">missed</span></div>
  <div class="h">Normal</div><div class="r"><b>${fmt(c.fp)}</b><br><span class="small">false alarms</span></div><div class="g"><b>${fmt(c.tn)}</b><br><span class="small">left alone</span></div></div>`;

// ---------- honest notes ----------
$("#honestList").innerHTML = [
  `<strong>This is simulated data, not UPI.</strong> PaySim is a simulator built from one African mobile-money service's logs. Real UPI fraud (fake collect requests, screen-sharing scams, mule accounts) looks different, and a real system would also use device, location and account-history signals that this dataset doesn't have.`,
  `<strong>The fraud here is easy to spot.</strong> A one-line rule, "the sender moves out exactly their whole balance", already catches ${pct(rule.recall)} of test-set fraud with ${fmt(rule.confusion.fp)} false alarms. LightGBM catches ${fmt(main.confusion.tp - rule.confusion.tp)} more frauds than the rule (${fmt(main.confusion.tp)} vs ${fmt(rule.confusion.tp)}) and also has no false alarms. That's a real gain, but a small one.`,
  `<strong>It leans heavily on account balances.</strong> With the balance columns removed, PR-AUC drops from ${main.pr_auc.toFixed(3)} to ${noBal.pr_auc.toFixed(3)} and recall to ${pct(noBal.recall)}.`,
  `<strong>The "after" balances leak the answer in this dataset.</strong> The model doesn't use them. The table includes a leaky version just for comparison: on this split it isn't even better.`,
  `<strong>Where it fails.</strong> ${fmt(main.confusion.fn)} frauds were missed, all of them transfers, and almost all of exactly 10,000,000 (the simulator's per-transfer cap). Adding an "amount is exactly 10 million" feature would fix the score, but it would be learning a quirk of the simulator, so I left it out.`,
  `<strong>One split, one run.</strong> These are the numbers from a single time-based split with fixed settings. There are no error bars, and the settings weren't tuned beyond a first fix (capping each tree's step so early stopping doesn't quit after one tree).`,
].map((t) => `<li>${t}</li>`).join("");
