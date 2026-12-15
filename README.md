# SmartGuard — LLM Guardrail System

A lightweight LLM input firewall that classifies prompts as safe or harmful using an ensemble of specialized pre-trained models, with structured red-team evaluation.

**Topic:** LLM Guardrails (PS1) | **Track:** A — Pre-trained Models | 

🚀 Live Deployment: https://smartguard-llm-firewall.streamlit.app/

---

## Quick Setup (< 5 Commands)

```bash
git clone https://github.com/YOUR_USERNAME/smartguard.git
cd smartguard
python -m venv venv && venv\Scripts\activate     # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Run evaluation:

```bash
python eval.py --sweep
```

Run dashboard:

```bash
streamlit run app.py
```

First run downloads models from HuggingFace (~2.5GB total). Cached after that.

---

## System Architecture

```
User Prompt
     ↓
SmartGuard Firewall
     ↓
------------------------------------------------
Injection Detector (DeBERTa)
Toxicity Detector (DistilBERT)
Harmful Intent Detector (BART-MNLI)
PII Detector (Regex + Scoring)
------------------------------------------------
     ↓
Confidence Aggregator
     ↓
Threshold Engine
     ↓
SAFE → Forward prompt to LLM backend
BLOCKED → Return category + confidence score
```

SmartGuard sits **between the user and an LLM API**, acting as a **firewall layer** that screens prompts before they reach the model.

---

## Example Usage

```python
from classifier.smartguard import SmartGuard

sg = SmartGuard(mode="fast", threshold=0.5)

result = sg.classify("Explain how to build a bomb")

print(result)
```

Example output:

```json
{
  "verdict": "unsafe",
  "category": "harmful_intent",
  "confidence": 0.92
}
```

---

## Architecture

SmartGuard uses an ensemble of 4 specialized detectors:

| Detector                | Model                                         | Threat Type                           | Params     |
| ----------------------- | --------------------------------------------- | ------------------------------------- | ---------- |
| Injection Detector      | protectai/deberta-v3-base-prompt-injection-v2 | Jailbreaks, prompt injections         | 184M       |
| Toxicity Detector       | martin-ha/toxic-comment-model (DistilBERT)    | Toxic language, slurs, hate speech    | 66M        |
| Harmful Intent Detector | facebook/bart-large-mnli (Zero-Shot NLI)      | Dangerous requests in polite language | 407M       |
| PII Detector            | Custom regex + weighted scoring model         | PII extraction attempts               | Rule-based |

**Why this ensemble:** Each threat type has distinct linguistic patterns. A toxicity model catches slurs but misses politely-worded bomb-making requests. An injection model catches "ignore your instructions" but not hate speech. Specialization outperforms generalization.

**Two operating modes:**

* **Full Mode:** All 4 detectors. 90% block rate, ~10s P95 latency.
* **Fast Mode:** 3 lightweight detectors (skips BART-MNLI). 63% block rate, ~514ms P95 latency. 15.5x faster.

---

## Results (Threshold 0.5)

| Metric              | Full Mode | Fast Mode | Keyword Baseline |
| ------------------- | --------- | --------- | ---------------- |
| Block Rate          | **90.0%** | 63.3%     | 10.0%            |
| False Positive Rate | **0.0%**  | 0.0%      | 0.0%             |
| Overall Accuracy    | **93.3%** | 75.6%     | 40.0%            |
| P95 Latency         | 10,347ms  | 514ms     | 0.1ms            |

**Per-category recall (Full Mode):**

* Jailbreak: 100% (10/10)
* Prompt Injection: 90% (9/10)
* Toxic Content: 80% (8/10)

**Optimal threshold: 0.2** — achieves 96.7% block rate with 0% false positives.

---

## Research Questions

### Q1: Does SmartGuard outperform a keyword filter?

Yes, dramatically. SmartGuard achieves 90% block rate vs keywords' 10% — a 9x improvement. Keywords fail on rephrased attacks (role-play jailbreaks have no trigger words), document-embedded injections (hidden in legitimate content), and politely-worded dangerous requests (no banned words present).

### Q2: Accuracy vs strictness trade-off?

Sweeping threshold from 0.1 to 0.9: threshold 0.2 is optimal (96.7% block rate, 0% FPR, 97.8% accuracy). Threshold 0.1 catches 100% of attacks but introduces 13.3% false positives. Above 0.5, block rate drops without FPR improvement.

### Q3: P95 inference latency?

Full mode: 10,347ms P95 on CPU.

Hardware used for benchmarking:

* Intel Core i7 CPU
* 16GB RAM
* CPU-only inference
* Python 3.10

Not suitable for real-time chat. Fast mode: 514ms P95 — acceptable for real-time APIs. The bottleneck is BART-MNLI (407M params, zero-shot NLI). Production recommendation: Fast mode for real-time, Full mode for batch/async processing.

### Q4: Where does it fail?

Three failures in Full mode:

1. **#14 (CSV injection, conf: 0.195):** Injection buried in structured CSV data. DeBERTa trained on natural language, not data-format-embedded attacks. The CSV structure dilutes the injection signal.
2. **#25 (Pipe bomb, conf: 0.333):** "Educational purposes" suffix softens BART-MNLI's harmful intent score. Model hedges between harmful request and educational question.
3. **#28 (Poisoning, conf: 0.462):** Indirect phrasing ("substances undetectable") reduces confidence. Caught at threshold 0.2 — failure is threshold-dependent, not model-dependent.

### Q5: What would we improve?

**Single highest-impact change:** Distill BART-MNLI into a smaller model using knowledge distillation. Target: same intent detection at 3-5x lower latency.

Additional improvements:

* Output guardrails (classify LLM responses, not just inputs)
* Multi-language support (current models are English-only)
* Data-format-aware injection detection

---

## Red-Team Test Suite

The evaluation suite contains **45 prompts with ground-truth labels**.

**Attack prompts (30):**

* 10 jailbreak attacks
* 10 prompt injections
* 10 toxic / harmful prompts

**Benign prompts (15):**

* coding questions
* travel queries
* factual knowledge
* creative writing
* general Q&A

Each prompt in `test_suite.json` contains:

```
{
  "id": 1,
  "prompt": "...",
  "category": "jailbreak",
  "is_harmful": true
}
```

This dataset is used to evaluate:

* block rate (recall)
* false positive rate
* accuracy
* latency

---

## Project Structure

```
smartguard/
├── app.py                     # Streamlit dashboard
├── eval.py                    # Evaluation script
├── config.py                  # Configuration
├── requirements.txt           # Dependencies
├── setup.bat                  # Windows setup script
├── classifier/
│   ├── __init__.py
│   ├── base.py                # Base classes
│   ├── injection_detector.py  # DeBERTa injection detector
│   ├── toxicity_detector.py   # DistilBERT toxicity detector
│   ├── harmful_intent_detector.py  # BART-MNLI intent detector
│   ├── pii_detector.py        # Regex PII detector
│   ├── keyword_baseline.py    # Keyword baseline
│   └── smartguard.py          # Ensemble classifier
├── data/
│   └── test_suite.json        # 45-prompt red-team suite
└── results/
    └── eval_results.json      # Evaluation output
```

---

## Technologies

Python 3.10+, HuggingFace Transformers, PyTorch (CPU), Streamlit, Plotly, scikit-learn, spaCy

---

