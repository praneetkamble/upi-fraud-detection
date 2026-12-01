# UPI-style fraud detection

**Live demo:** https://upi-fraud-detection-azure.vercel.app

I trained a LightGBM model to flag fraudulent mobile-money transactions, scored it on a held-out slice of time, and put it in a web page that runs the model in your browser. You can pick a real test-set transaction or type your own, and see the score and which inputs pushed it up or down.

![Demo page](reports/demo-desktop.png)

## Results

These numbers come from the last 20% of the data by time: 1,272,524 transactions, 4,254 of them fraud. I scored that slice once, after all choices were made.

| Model | Precision | Recall | PR-AUC | Fraud caught | Missed | False alarms |
|---|---|---|---|---|---|---|
| Rule: sender moves out exactly their whole balance | 100% | 97.5% | 0.9754 | 4,149 | 105 | 0 |
| Logistic regression | 100% | 97.2% | 0.9960 | 4,136 | 118 | 0 |
| **LightGBM (used in the demo)** | **100%** | **99.2%** | **0.9973** | **4,218** | **36** | **0** |
| LightGBM, no balance columns | 59.1% | 38.0% | 0.4143 | 1,616 | 2,638 | 1,117 |
| LightGBM + after-transaction balances (leaky) | 100% | 98.9% | 0.9922 | 4,206 | 48 | 0 |

The full output is in [`reports/metrics.json`](reports/metrics.json), and the precision-recall curves are in [`reports/pr_curve.png`](reports/pr_curve.png).

## Please read before quoting these numbers

- **The data is simulated, and it isn't UPI.** [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a simulator built from one African mobile-money service's logs. Real UPI fraud (fake collect requests, screen-share scams, mule accounts) looks different. A real system would also use device, location and account-history signals that this dataset doesn't have. "UPI-style" means the kind of problem, not the data.
- **The fraud in PaySim is easy.** A one-line rule already catches 97.5% of it with no false alarms. LightGBM catches 69 frauds the rule misses (4,218 vs 4,149) and misses none that the rule catches. That's a real improvement, but a small one.
- **The model depends on balances.** With the balance columns removed, PR-AUC falls from 0.997 to 0.414.
- **Where it fails.** All 36 missed frauds are transfers, and 35 of them are for exactly 10,000,000, which is PaySim's cap on a single transfer. Fraudsters in the simulator split big balances into several capped transfers, so these don't look like someone emptying their account. A feature like "amount is exactly 10 million" would catch them, but it would only be learning a quirk of the simulator, so I left it out.
- **The score is a ranking, not a probability.** Fraud gets extra weight in training, and each tree's step is capped, so the highest score the model gives is about 0.61. The alert cut-off is 0.197.
- **These numbers come from one split and one training run**, so there are no error bars.

## How it works

- **Split by time.** Rows are sorted by simulated hour. The first 70% train the model, the next 10% choose when to stop training and where to put the alert cut-off (best F1), and the last 20% are the test set.
- **Only "before" information.** Features are the amount, type, hour, both balances *before* the transaction, amount ÷ sender balance, "sends the whole balance" and "receiver is a merchant" ([`features.py`](features.py)). In PaySim, the balances *after* the transaction leak the label, so they appear only in the comparison row marked "leaky".
- **Imbalance.** Only 0.13% of rows are fraud. LightGBM weights fraud rows by √(normal/fraud) ≈ 35, and caps each tree's step (`max_delta_step=1`). Without the cap, the first tree already pushed some scores to 1.0 and early stopping quit after one or two trees. That bug is fixed in this version, and the numbers above come from the fixed run.
- **In the browser.** The 151 trees are exported to JSON ([`web/data/model.json`](web/data/model.json), 250 KB) and walked in plain JavaScript ([`web/model.js`](web/model.js)). The explanation bars are TreeSHAP values, also computed in JavaScript. `node web/parity.test.mjs` checks the JavaScript against LightGBM: scores agree within 1e-8 on 2,000 test rows, and TreeSHAP values match LightGBM's `pred_contrib` to 4 decimal places. `python check_export.py` re-scores the whole test set with the exported model and checks that it gives the same confusion matrix as the report.

## Run it yourself

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# download PaySim (free Kaggle account) and put the CSV at data/paysim.csv
#   https://www.kaggle.com/datasets/ealaxi/paysim1
python train.py          # about 1 minute on an 8-core CPU, writes reports/ and model/
python check_export.py   # re-scores the test set with the exported model
python export_web.py     # copies model + metrics into web/data
node web/parity.test.mjs # JS scorer vs LightGBM
cd web && python -m http.server 8000   # open http://localhost:8000
```

The `web/` folder is a static site with no build step, which is how it runs on Vercel.

## Data and licence

PaySim is by E. A. Lopez-Rojas, A. Elmir and S. Axelsson, *"PaySim: A financial mobile money simulator for fraud detection"* (EMSS 2016), and is shared on Kaggle under CC BY-SA 4.0. The dataset isn't included in this repo. The code is MIT licensed.
