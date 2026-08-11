# Hybrid fraud scoring service

A production-shaped fraud detection service that keeps the scoring path in the JVM and reserves language models for the analyst review queue — where they actually help.

**Why it exists:** to demonstrate that a payments engineer can make the build/buy calls that separate a hype-driven ML deployment from one that survives an audit.

---

## Results

| Metric | Value |
|---|---|
| AUC on held-out test set | **0.9436** |
| End-to-end scoring latency (warm) | **~6 ms** (score + SHAP + top-3 attribution) |
| Training rows | 472,432 |
| Test rows (held out) | 118,108 |
| Features | 380 numeric |
| Fraud base rate | 3.50% |
| Dataset | IEEE-CIS Fraud Detection (Vesta) |

For context: the industry-standard authorization budget in a card switch is ~50 ms end-to-end. This model uses roughly a tenth of that, leaving room for network, HSM, downstream calls, and jitter.

---

## Architecture

```
Transaction arrives (POST /score)
        │
        ▼
Spring Boot service
        │
        ▼
XGBoost booster (in-process, JVM)   ◄── model + feature schema
        │
        ├── score ∈ [0, 1]
        └── SHAP contributions (per-feature)
        │
        ▼
   Decision router
   ┌──┴──┐
 <0.3   >0.8         0.3 – 0.8
approve decline  →  review queue
                       │
                       ▼
                LLM writes a plain-English
                summary for the analyst
                       │
                       ▼
                verdict → training data
```

The two-lane design is the point of the project: gradient-boosted trees for every transaction, a language model only for the small grey-zone slice that a human is already going to look at.

---

## Design decisions worth calling out

### 1. Why not an LLM on the hot path?
A single LLM call costs 200–500 ms and dollars per thousand calls. The whole authorization has 50 ms. Even if latency were free, the scoring problem is a rows-and-columns problem — gradient boosting has beaten deep learning on tabular data at every serious benchmark since 2017. Using an LLM here would be worse *and* slower *and* more expensive.

### 2. Why XGBoost specifically?
Trains in minutes on a laptop. Scores in microseconds. Handles missing values natively (which matters — 240 of the 380 features are >90% missing, and that missingness is itself signal). Explainable via SHAP with a public API a regulator will accept.

### 3. Why XGBoost4J instead of a Python sidecar?
Latency and operational surface area. In-JVM keeps scoring co-located with the authorization flow, no network hop, no separate deploy target, no cross-language RPC serialization. Python sidecars are fine for training pipelines and offline analytics — not for the 50ms path.

### 4. Why SHAP?
"The model was uneasy" does not survive a regulator asking why a payment was declined. SHAP gives per-feature contributions — "velocity C13 contributed +0.42, TransactionAmt +0.18" — that map directly onto the kind of reasoning a rules engine can defend.

---

## Sample response

```
POST /score
{ "TransactionAmt": 107.95, "card1": 7585, "C13": 9, ... }

200 OK
{
  "score": 0.0956,
  "decision": "APPROVE",
  "topReasons": [
    { "feature": "card1",  "contribution": 0.213 },
    { "feature": "card2",  "contribution": 0.176 },
    { "feature": "card5",  "contribution": 0.122 }
  ],
  "latencyMicros": 5986
}
```

---

## Running it

```
# 1. Train the model
cd notebooks && jupyter lab
# open 01_data_exploration.ipynb, run all cells

# 2. Copy the artifacts into the service
cp fraud_model.json feature_schema.json ../service/src/main/resources/models/

# 3. Start the service
cd ../service && mvn spring-boot:run

# 4. Score a transaction
curl -X POST http://localhost:8080/score \
  -H "Content-Type: application/json" \
  -d @sample_txn.json
```

---

## Tech stack

- **Model:** XGBoost 2.1 (Python for training, XGBoost4J for serving)
- **Service:** Spring Boot 4.1, Java 21
- **Explainability:** SHAP (TreeExplainer in training, `predictContrib` at inference)
- **Observability:** Spring Actuator + Micrometer

---

## What's next

- [ ] Only compute SHAP for grey-zone transactions to cut median latency further
- [ ] Wire an LLM summariser into the review-queue path (Claude / GPT-4o-mini)
- [ ] Kafka feedback loop — analyst verdicts become new training rows
- [ ] Model versioning & shadow scoring

---

## Author

Shashank Agarwal — 18+ years IT, 13+ in fintech/payments.
Currently VP Technology at Innoviti Payment Solutions.
Indian Patent 309274 (Secure QR-UPI on Unconnected POS).
