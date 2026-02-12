"""
Calculate Train and Test Accuracy for BERT-RoBERTa model.
Evaluates the model on both train and test sets to check for overfitting.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json
import os

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def load_data():
    """Load train and test datasets."""
    train_df = pd.read_csv('data/processed/train.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    
    print(f"📊 Dataset sizes:")
    print(f"  Train: {len(train_df)} samples ({len(train_df)/(len(train_df)+len(test_df))*100:.0f}%)")
    print(f"  Test:  {len(test_df)} samples ({len(test_df)/(len(train_df)+len(test_df))*100:.0f}%)")
    
    return train_df, test_df


def evaluate_bert(train_df, test_df):
    """Run BERT inference on train and test sets."""
    from llm.bert_classifier import BERTNLIClassifier
    
    print("\n🤖 Loading BERT model (RoBERTa-large-MNLI)...")
    clf = BERTNLIClassifier()
    
    # Evaluate on train set
    print("\n📈 Evaluating on TRAIN set...")
    train_results = clf.predict_batch(train_df, batch_size=16)
    train_acc = accuracy_score(train_results['label'], train_results['bert_prediction'])
    train_f1 = f1_score(train_results['label'], train_results['bert_prediction'], average='macro')
    
    # Evaluate on test set
    print("\n📉 Evaluating on TEST set...")
    test_results = clf.predict_batch(test_df, batch_size=16)
    test_acc = accuracy_score(test_results['label'], test_results['bert_prediction'])
    test_f1 = f1_score(test_results['label'], test_results['bert_prediction'], average='macro')
    
    return {
        'train': {
            'accuracy': train_acc,
            'f1_macro': train_f1,
            'n_samples': len(train_results),
            'df': train_results
        },
        'test': {
            'accuracy': test_acc,
            'f1_macro': test_f1,
            'n_samples': len(test_results),
            'df': test_results
        }
    }


def print_results(results):
    """Print comparison of train vs test performance."""
    train = results['train']
    test = results['test']
    
    gap_acc = train['accuracy'] - test['accuracy']
    gap_f1 = train['f1_macro'] - test['f1_macro']
    
    print("\n" + "=" * 60)
    print("📊 BERT-RoBERTa TRAIN vs TEST COMPARISON")
    print("=" * 60)
    
    print(f"""
┌─────────────────┬──────────────────┬──────────────────┬─────────────┐
│     Metric      │   TRAIN ({train['n_samples']:3d})     │    TEST ({test['n_samples']:3d})     │     Gap     │
├─────────────────┼──────────────────┼──────────────────┼─────────────┤
│   Accuracy      │     {train['accuracy']*100:5.2f}%       │     {test['accuracy']*100:5.2f}%       │   {gap_acc*100:+5.2f}%   │
│   Macro-F1      │     {train['f1_macro']:.4f}       │     {test['f1_macro']:.4f}       │   {gap_f1:+.4f}   │
└─────────────────┴──────────────────┴──────────────────┴─────────────┘
""")
    
    # Overfitting analysis
    print("🔍 OVERFITTING ANALYSIS:")
    if abs(gap_acc) < 0.05:
        print("  ✅ Gap < 5%: Model generalizes well - NO overfitting detected")
    elif abs(gap_acc) < 0.10:
        print("  ⚠️  Gap 5-10%: Mild overfitting - Consider regularization")
    else:
        print("  ❌ Gap > 10%: Significant overfitting - Needs intervention")
    
    # Per-class breakdown
    print("\n📋 PER-CLASS ACCURACY:")
    for label in ['entailment', 'neutral', 'contradiction']:
        train_mask = results['train']['df']['label'] == label
        test_mask = results['test']['df']['label'] == label
        
        train_class_acc = (results['train']['df'][train_mask]['bert_prediction'] == label).mean()
        test_class_acc = (results['test']['df'][test_mask]['bert_prediction'] == label).mean()
        
        print(f"  {label:15s}: Train {train_class_acc*100:5.1f}% | Test {test_class_acc*100:5.1f}%")
    
    return gap_acc, gap_f1


def save_results(results, output_path='data/predictions/train_test_comparison.json'):
    """Save results to JSON."""
    output = {
        'train': {
            'accuracy': results['train']['accuracy'],
            'f1_macro': results['train']['f1_macro'],
            'n_samples': results['train']['n_samples']
        },
        'test': {
            'accuracy': results['test']['accuracy'],
            'f1_macro': results['test']['f1_macro'],
            'n_samples': results['test']['n_samples']
        },
        'gap_accuracy': results['train']['accuracy'] - results['test']['accuracy'],
        'gap_f1': results['train']['f1_macro'] - results['test']['f1_macro'],
        'overfitting': abs(results['train']['accuracy'] - results['test']['accuracy']) > 0.05
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    return output


if __name__ == "__main__":
    print("=" * 60)
    print("🎯 BERT-RoBERTa Train vs Test Accuracy Calculator")
    print("=" * 60)
    
    # Load data
    train_df, test_df = load_data()
    
    # Run BERT evaluation
    results = evaluate_bert(train_df, test_df)
    
    # Print comparison
    print_results(results)
    
    # Save results
    save_results(results)
    
    print("\n✅ Evaluation complete!")
