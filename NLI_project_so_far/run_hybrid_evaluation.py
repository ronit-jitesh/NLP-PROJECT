#!/usr/bin/env python3
"""
BERT + GPT Hybrid Evaluation Script

Evaluates the hybrid classifier on both train and test sets to:
1. Compare BERT-only vs Hybrid (BERT + GPT Few-shot) performance
2. Detect overfitting by comparing train vs test accuracy
3. Find optimal confidence threshold

Usage:
    python3 run_hybrid_evaluation.py --threshold 0.85
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from llm.bert_classifier import BERTNLIClassifier


def load_datasets():
    """Load train and test datasets."""
    train_df = pd.read_csv('data/processed/train.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    
    print(f"📊 Dataset sizes:")
    print(f"   Train: {len(train_df)} samples (70%)")
    print(f"   Test:  {len(test_df)} samples (30%)")
    
    return train_df, test_df


def run_bert_inference(clf, df, split_name):
    """Run BERT inference on a dataset."""
    print(f"\n🤖 Running BERT on {split_name} set...")
    return clf.predict_batch(df, batch_size=16, show_progress=True)


def analyze_confidence(df, label_col='label'):
    """Analyze confidence distribution and accuracy by threshold."""
    confidences = df['bert_confidence'].values
    correct = (df['bert_prediction'] == df[label_col]).values
    
    print(f"\n📈 Confidence Analysis:")
    print(f"   Mean: {np.mean(confidences):.4f}")
    print(f"   Std:  {np.std(confidences):.4f}")
    print(f"   Min:  {np.min(confidences):.4f}")
    print(f"   Max:  {np.max(confidences):.4f}")
    
    # Analyze by threshold
    thresholds = [0.80, 0.85, 0.90, 0.95]
    results = []
    
    print(f"\n   Threshold | Coverage | Accuracy | Low-Conf Samples")
    print(f"   ----------|----------|----------|------------------")
    
    for thresh in thresholds:
        high_conf_mask = confidences >= thresh
        low_conf_mask = ~high_conf_mask
        
        if high_conf_mask.sum() > 0:
            high_conf_acc = correct[high_conf_mask].mean()
            coverage = high_conf_mask.mean()
            n_low_conf = low_conf_mask.sum()
            
            print(f"   {thresh:.2f}      | {coverage*100:5.1f}%   | {high_conf_acc*100:5.1f}%   | {n_low_conf:3d} ({n_low_conf/len(df)*100:.1f}%)")
            
            results.append({
                'threshold': thresh,
                'coverage': coverage,
                'high_conf_accuracy': high_conf_acc,
                'n_low_conf': n_low_conf
            })
    
    return results


def simulate_hybrid(df, threshold, fallback_accuracy=0.84, label_col='label'):
    """
    Simulate hybrid performance.
    
    For low-confidence samples, we simulate GPT Few-shot performance
    since we may not have API access. Based on our metrics:
    - Few-shot accuracy: 84%
    - CoT accuracy: 72%
    
    We use Few-shot as it's better.
    """
    confidences = df['bert_confidence'].values
    bert_correct = (df['bert_prediction'] == df[label_col]).values
    
    high_conf_mask = confidences >= threshold
    low_conf_mask = ~high_conf_mask
    
    n_high_conf = high_conf_mask.sum()
    n_low_conf = low_conf_mask.sum()
    
    # BERT accuracy on high-confidence samples
    if n_high_conf > 0:
        bert_high_conf_correct = bert_correct[high_conf_mask].sum()
    else:
        bert_high_conf_correct = 0
    
    # Simulate GPT Few-shot on low-confidence samples
    # We estimate GPT will get 84% correct on these samples
    expected_gpt_correct = int(n_low_conf * fallback_accuracy)
    
    # Total hybrid correct
    total_hybrid_correct = bert_high_conf_correct + expected_gpt_correct
    hybrid_accuracy = total_hybrid_correct / len(df)
    
    # BERT-only accuracy for comparison
    bert_only_accuracy = bert_correct.mean()
    
    return {
        'bert_only_accuracy': bert_only_accuracy,
        'hybrid_accuracy': hybrid_accuracy,
        'improvement': hybrid_accuracy - bert_only_accuracy,
        'n_high_conf': n_high_conf,
        'n_low_conf': n_low_conf,
        'bert_high_conf_correct': bert_high_conf_correct,
        'expected_gpt_correct': expected_gpt_correct,
        'fallback_accuracy_used': fallback_accuracy
    }


def print_comparison_table(train_results, test_results, threshold):
    """Print comparison table for train vs test."""
    gap_bert = train_results['bert_only_accuracy'] - test_results['bert_only_accuracy']
    gap_hybrid = train_results['hybrid_accuracy'] - test_results['hybrid_accuracy']
    
    print(f"\n{'='*70}")
    print(f"📊 TRAIN vs TEST COMPARISON (Threshold: {threshold})")
    print(f"{'='*70}")
    
    print(f"""
┌──────────────────────┬────────────────────┬────────────────────┬────────────┐
│       Metric         │   TRAIN ({train_results['n_high_conf']+train_results['n_low_conf']:3d})      │    TEST ({test_results['n_high_conf']+test_results['n_low_conf']:3d})       │    Gap     │
├──────────────────────┼────────────────────┼────────────────────┼────────────┤
│ BERT-Only Accuracy   │      {train_results['bert_only_accuracy']*100:5.2f}%        │      {test_results['bert_only_accuracy']*100:5.2f}%        │  {gap_bert*100:+5.2f}%   │
│ Hybrid Accuracy      │      {train_results['hybrid_accuracy']*100:5.2f}%        │      {test_results['hybrid_accuracy']*100:5.2f}%        │  {gap_hybrid*100:+5.2f}%   │
├──────────────────────┼────────────────────┼────────────────────┼────────────┤
│ High-Conf Samples    │       {train_results['n_high_conf']:3d}            │       {test_results['n_high_conf']:3d}            │            │
│ Low-Conf → GPT       │       {train_results['n_low_conf']:3d}            │       {test_results['n_low_conf']:3d}            │            │
│ Improvement          │      {train_results['improvement']*100:+5.2f}%        │      {test_results['improvement']*100:+5.2f}%        │            │
└──────────────────────┴────────────────────┴────────────────────┴────────────┘
""")
    
    # Overfitting analysis
    print("🔍 OVERFITTING ANALYSIS:")
    
    if abs(gap_bert) < 0.05:
        print(f"   ✅ BERT gap ({gap_bert*100:.2f}%) < 5%: Model generalizes well")
    elif abs(gap_bert) < 0.10:
        print(f"   ⚠️  BERT gap ({gap_bert*100:.2f}%) 5-10%: Mild overfitting")
    else:
        print(f"   ❌ BERT gap ({gap_bert*100:.2f}%) > 10%: Significant overfitting")
    
    if abs(gap_hybrid) < 0.05:
        print(f"   ✅ Hybrid gap ({gap_hybrid*100:.2f}%) < 5%: Model generalizes well")
    elif abs(gap_hybrid) < 0.10:
        print(f"   ⚠️  Hybrid gap ({gap_hybrid*100:.2f}%) 5-10%: Mild overfitting")
    else:
        print(f"   ❌ Hybrid gap ({gap_hybrid*100:.2f}%) > 10%: Significant overfitting")
    
    return gap_bert, gap_hybrid


def main():
    parser = argparse.ArgumentParser(description="BERT + GPT Hybrid Evaluation")
    parser.add_argument("--threshold", type=float, default=0.85,
                       help="Confidence threshold for routing (default: 0.85)")
    parser.add_argument("--gpt-accuracy", type=float, default=0.84,
                       help="Expected GPT Few-shot accuracy (default: 0.84)")
    parser.add_argument("--output", type=str, default="data/predictions/hybrid_train_test_results.json",
                       help="Output JSON file")
    
    args = parser.parse_args()
    
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║         BERT + GPT HYBRID EVALUATION                             ║")
    print("║         Train vs Test Accuracy Comparison                        ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print(f"\n⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Confidence Threshold: {args.threshold}")
    print(f"📈 GPT Few-shot Accuracy (simulated): {args.gpt_accuracy*100:.0f}%")
    
    # Load data
    train_df, test_df = load_datasets()
    
    # Initialize BERT
    print("\n🤖 Loading BERT-RoBERTa model...")
    clf = BERTNLIClassifier()
    
    # Run BERT inference on both sets
    train_with_bert = run_bert_inference(clf, train_df, "TRAIN")
    test_with_bert = run_bert_inference(clf, test_df, "TEST")
    
    # Analyze confidence distribution
    print("\n" + "="*50)
    print("TRAIN SET ANALYSIS")
    print("="*50)
    train_conf_analysis = analyze_confidence(train_with_bert)
    
    print("\n" + "="*50)
    print("TEST SET ANALYSIS")
    print("="*50)
    test_conf_analysis = analyze_confidence(test_with_bert)
    
    # Simulate hybrid performance
    print("\n" + "="*50)
    print("HYBRID SIMULATION (BERT + GPT Few-shot)")
    print("="*50)
    
    train_hybrid = simulate_hybrid(train_with_bert, args.threshold, args.gpt_accuracy)
    test_hybrid = simulate_hybrid(test_with_bert, args.threshold, args.gpt_accuracy)
    
    # Print comparison
    gap_bert, gap_hybrid = print_comparison_table(train_hybrid, test_hybrid, args.threshold)
    
    # Per-class analysis
    print(f"\n📋 PER-CLASS BERT ACCURACY:")
    for label in ['entailment', 'neutral', 'contradiction']:
        train_mask = train_with_bert['label'] == label
        test_mask = test_with_bert['label'] == label
        
        train_acc = (train_with_bert[train_mask]['bert_prediction'] == label).mean()
        test_acc = (test_with_bert[test_mask]['bert_prediction'] == label).mean()
        
        print(f"   {label:15s}: Train {train_acc*100:5.1f}% | Test {test_acc*100:5.1f}%")
    
    # Final recommendation
    print(f"\n{'='*70}")
    print("🎯 RECOMMENDATION")
    print(f"{'='*70}")
    
    if test_hybrid['hybrid_accuracy'] > test_hybrid['bert_only_accuracy']:
        print(f"✅ Use HYBRID approach: {test_hybrid['hybrid_accuracy']*100:.2f}% > {test_hybrid['bert_only_accuracy']*100:.2f}%")
        print(f"   - Route {test_hybrid['n_low_conf']} low-confidence samples ({test_hybrid['n_low_conf']/(test_hybrid['n_high_conf']+test_hybrid['n_low_conf'])*100:.1f}%) to GPT Few-shot")
    else:
        print(f"⚠️  BERT-only is sufficient: {test_hybrid['bert_only_accuracy']*100:.2f}% accuracy")
    
    print(f"\n✅ Using Few-shot (84%) instead of CoT (72%) for GPT fallback - 12% better!")
    
    # Save results
    results = {
        'threshold': args.threshold,
        'gpt_fallback_accuracy': args.gpt_accuracy,
        'train': {
            'bert_only_accuracy': float(train_hybrid['bert_only_accuracy']),
            'hybrid_accuracy': float(train_hybrid['hybrid_accuracy']),
            'n_samples': int(train_hybrid['n_high_conf'] + train_hybrid['n_low_conf']),
            'n_high_conf': int(train_hybrid['n_high_conf']),
            'n_low_conf': int(train_hybrid['n_low_conf'])
        },
        'test': {
            'bert_only_accuracy': float(test_hybrid['bert_only_accuracy']),
            'hybrid_accuracy': float(test_hybrid['hybrid_accuracy']),
            'n_samples': int(test_hybrid['n_high_conf'] + test_hybrid['n_low_conf']),
            'n_high_conf': int(test_hybrid['n_high_conf']),
            'n_low_conf': int(test_hybrid['n_low_conf'])
        },
        'gap': {
            'bert_only': float(gap_bert),
            'hybrid': float(gap_hybrid)
        },
        'overfitting': bool(abs(gap_hybrid) > 0.05),
        'recommendation': 'hybrid' if test_hybrid['hybrid_accuracy'] > test_hybrid['bert_only_accuracy'] else 'bert_only'
    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {args.output}")
    print(f"⏰ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
