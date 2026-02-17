# 📊 NLI Classification - Comprehensive Results Document

> **Generated**: February 4, 2026  
> **Project**: Adaptive NLI Classification System  
> **Dataset**: MultiNLI (Multi-Genre Natural Language Inference Corpus)

---

## Executive Summary

| Model/Stage | Best Strategy | Accuracy | Macro-F1 | Notes |
|-------------|---------------|----------|----------|-------|
| **BERT (RoBERTa-large-MNLI)** | N/A | **89.33%** | **0.894** | ⭐ Best overall |
| Mock Gemini | Few-shot | 84.0% | 0.839 | Testing |
| GPT-4o (Adaptive) | Adaptive | 82.8% | 0.831 | Production |

> **Key Finding**: BERT outperforms all LLM strategies by 5-7% accuracy with zero token cost!

---

## 1. BERT Results (RoBERTa-large-MNLI)

> **Model**: `roberta-large-mnli` (355M parameters)  
> **Samples**: 75 test samples

### Overall Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | **89.33%** |
| **Macro F1** | **0.8938** |
| Mean Confidence | 96.28% |

### Per-Class F1 Scores

| Class | F1 Score |
|-------|----------|
| **Contradiction** | 0.9388 |
| **Neutral** | 0.8800 |
| **Entailment** | 0.8627 |

### Per-Genre F1 Scores

| Genre | Macro-F1 |
|-------|----------|
| **slate** | **1.0000** |
| **fiction** | 0.9327 |
| **telephone** | 0.8660 |
| **travel** | 0.8660 |
| **government** | 0.7963 |

### Confidence Analysis

| Threshold | Samples | Coverage | Accuracy |
|-----------|---------|----------|----------|
| ≥ 0.85 | 68 | 90.7% | 92.65% |
| ≥ 0.90 | 66 | 88.0% | 93.94% |
| ≥ 0.95 | 61 | 81.3% | 95.08% |

> **Insight**: High-confidence BERT predictions (≥0.95) achieve 95% accuracy

---

## 2. Mock Gemini Results

> **Source**: `run_inference.py --mock`

### Overall Metrics by Strategy

| Strategy | Accuracy | Macro-F1 | Ent-F1 | Neu-F1 | Con-F1 |
|----------|----------|----------|--------|--------|--------|
| **Few-shot** | **84.00%** | **0.8392** | 0.791 | 0.833 | 0.894 |
| Adaptive | 82.67% | 0.8289 | 0.800 | 0.793 | 0.894 |
| One-shot | 80.00% | 0.7996 | 0.762 | 0.780 | 0.857 |
| Zero-shot | 78.67% | 0.7860 | 0.714 | 0.746 | 0.898 |
| CoT | 72.00% | 0.7150 | 0.717 | 0.565 | 0.863 |

### Per-Genre Macro-F1 (Mock Gemini)

| Genre | Zero-shot | Few-shot | CoT |
|-------|-----------|----------|-----|
| travel | 0.9327 | **1.0000** | 0.8611 |
| fiction | 0.8027 | 0.8027 | 0.7333 |
| slate | 0.7253 | 0.8611 | 0.7919 |
| telephone | 0.7407 | 0.8027 | 0.4779 |
| government | 0.7136 | 0.7111 | 0.7333 |

---

## 3. GPT-4o API Results

> **Source**: `nli_pipeline.log` via `main.py`  
> **Model**: `gpt-4o` with Adaptive Gatekeeper

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | 82.80% |
| **Overall Macro-F1** | 0.8314 |
| Token Savings | 53.51% |
| Estimated Cost Saving | $0.0201 |

---

## 4. Comparison Summary

### All Models Comparison

| Model | Accuracy | Macro-F1 | Token Cost | Speed |
|-------|----------|----------|------------|-------|
| **BERT** | **89.33%** | **0.894** | $0 | Fast (local) |
| Mock Few-shot | 84.00% | 0.839 | Medium | Mock |
| GPT-4o Adaptive | 82.80% | 0.831 | ~$0.02 | Slow (API) |

### Hybrid BERT + GPT-4o Potential

| Scenario | BERT Coverage | GPT-4o Coverage | Expected Accuracy |
|----------|---------------|-----------------|-------------------|
| Threshold 0.85 | 90.7% (68/75) | 9.3% (7/75) | ~92%* |
| Threshold 0.90 | 88.0% (66/75) | 12.0% (9/75) | ~93%* |
| Threshold 0.95 | 81.3% (61/75) | 18.7% (14/75) | ~94%* |

*Estimated if GPT-4o corrects low-confidence BERT errors

---

## 5. Recommendations

1. **Use BERT as primary classifier** - 89.33% accuracy with zero API cost
2. **Route low-confidence samples to GPT-4o** - Only 9.3% need API calls at threshold 0.85
3. **Optimal threshold**: 0.85 balances coverage (90.7%) with accuracy (92.65%)
4. **Focus on government genre** - BERT's weakest genre (0.796 F1)

---

## Data Files

| File | Description |
|------|-------------|
| `data/predictions/bert_only_predictions.csv` | BERT predictions |
| `data/predictions/bert_only_metrics.json` | BERT metrics |
| `data/predictions/bert_hybrid_predictions.csv` | Hybrid results |
| `data/predictions/strategy_comparison.csv` | Mock strategy comparison |
| `data/predictions/adaptive_predictions.csv` | Adaptive routing results |

---

*Last Updated: February 4, 2026*
