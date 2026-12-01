// Scores a transaction with the exported LightGBM trees, in plain JavaScript.
// Same features as features.py. Values are rounded to float32 first, because that is what LightGBM saw in training.

export const TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"];

const f32 = Math.fround;

export function buildFeatures(tx, featureNames) {
  const amount = f32(tx.amount), oldOrg = f32(tx.oldbalanceOrg), oldDest = f32(tx.oldbalanceDest);
  const v = {
    amount,
    hour: f32(tx.hour),
    type_CASH_OUT: tx.type === "CASH_OUT" ? 1 : 0,
    type_TRANSFER: tx.type === "TRANSFER" ? 1 : 0,
    type_PAYMENT: tx.type === "PAYMENT" ? 1 : 0,
    type_CASH_IN: tx.type === "CASH_IN" ? 1 : 0,
    type_DEBIT: tx.type === "DEBIT" ? 1 : 0,
    oldbalanceOrg: oldOrg,
    oldbalanceDest: oldDest,
    // pandas computes this in float64 from the raw columns, then casts to float32
    amount_to_balance: f32(tx.amount / (tx.oldbalanceOrg + 1.0)),
    sends_whole_balance: tx.amount === tx.oldbalanceOrg && tx.amount > 0 ? 1 : 0,
    dest_is_merchant: tx.destIsMerchant ? 1 : 0,
  };
  return featureNames.map((n) => v[n]);
}

// split node = [feature, threshold, defaultLeft, left, right, rows]; leaf = [value, rows]
const isLeaf = (n) => n.length === 2;
const rows = (n) => (isLeaf(n) ? n[1] : n[5]);

function walk(node, x) {
  while (!isLeaf(node)) node = x[node[0]] <= node[1] ? node[3] : node[4];
  return node[0];
}

// Average leaf value weighted by training rows: the tree's "expected value" (SHAP base value).
function expected(node) {
  if (isLeaf(node)) return node[0];
  return (expected(node[3]) * rows(node[3]) + expected(node[4]) * rows(node[4])) / rows(node);
}

// TreeSHAP (Lundberg et al. 2018, Algorithm 2), the same method LightGBM uses for pred_contrib.
function treeShap(root, x, phi) {
  function extend(m, pz, po, pi) {
    const l = m.length;
    m.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 });
    for (let i = l - 1; i >= 0; i--) {
      m[i + 1].w += (po * m[i].w * (i + 1)) / (l + 1);
      m[i].w = (pz * m[i].w * (l - i)) / (l + 1);
    }
  }
  function unwind(m, i) {
    const l = m.length - 1, { o, z } = m[i];
    let n = m[l].w;
    for (let j = l - 1; j >= 0; j--) {
      if (o !== 0) {
        const t = m[j].w;
        m[j].w = (n * (l + 1)) / ((j + 1) * o);
        n = t - (m[j].w * z * (l - j)) / (l + 1);
      } else {
        m[j].w = (m[j].w * (l + 1)) / (z * (l - j));
      }
    }
    for (let j = i; j < l; j++) { m[j].d = m[j + 1].d; m[j].z = m[j + 1].z; m[j].o = m[j + 1].o; }
    m.pop();
  }
  function unwoundSum(m, i) {
    const l = m.length - 1, { o, z } = m[i];
    let total = 0;
    if (o !== 0) {
      let n = m[l].w;
      for (let j = l - 1; j >= 0; j--) {
        const t = (n * (l + 1)) / ((j + 1) * o);
        total += t;
        n = m[j].w - (t * z * (l - j)) / (l + 1);
      }
    } else {
      for (let j = l - 1; j >= 0; j--) total += (m[j].w * (l + 1)) / (z * (l - j));
    }
    return total;
  }
  function recurse(node, path, pz, po, pi) {
    const m = path.map((e) => ({ ...e }));
    extend(m, pz, po, pi);
    if (isLeaf(node)) {
      for (let i = 1; i < m.length; i++) phi[m[i].d] += unwoundSum(m, i) * (m[i].o - m[i].z) * node[0];
      return;
    }
    const [f, thr, , left, right] = node;
    const [hot, cold] = x[f] <= thr ? [left, right] : [right, left];
    let iz = 1, io = 1;
    const k = m.findIndex((e, idx) => idx > 0 && e.d === f);
    if (k > 0) { iz = m[k].z; io = m[k].o; unwind(m, k); }
    recurse(hot, m, (iz * rows(hot)) / rows(node), io, f);
    recurse(cold, m, (iz * rows(cold)) / rows(node), 0, f);
  }
  recurse(root, [], 1, 1, -1);
}

export function score(model, x, explain = false) {
  let raw = 0, bias = 0;
  const contrib = explain ? new Array(model.features.length).fill(0) : null;
  for (const t of model.trees) {
    raw += walk(t.root, x);
    if (explain) { bias += expected(t.root); treeShap(t.root, x, contrib); }
  }
  const p = 1 / (1 + Math.exp(-raw));
  return { p, raw, bias, contrib };
}
