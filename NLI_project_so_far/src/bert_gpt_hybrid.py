#!/usr/bin/env python3
"""
BERT + GPT-4o Hybrid NLI Pipeline

This script implements a confidence-based hybrid approach:
1. Run BERT on all samples to get predictions with confidence scores
2. Accept high-confidence BERT predictions
3. Route low-confidence samples to GPT-4o for better accuracy
4. Combine results and evaluate

Usage:
    python src/bert_gpt_hybrid.py --samples 75 --confidence-threshold 0.85
"""

import argparse
import json
import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm.bert_classifier import BERTNLIClassifier
from src.prompts.templates import PromptTemplates

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("bert_hybrid_pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("BERT_Hybrid")


class GPT4OClient:
    """Simple GPT-4o client for NLI inference."""
    
    def __init__(self, model: str = "gpt-4o-mini"):
        """Initialize OpenAI client."""
        try:
            from openai import OpenAI
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            self.client = OpenAI(api_key=api_key)
            self.model = model
            logger.info(f"GPT-4o client initialized with model: {model}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise
    
    def predict(
        self,
        premise: str,
        hypothesis: str,
        strategy: str = "few-shot"
    ) -> Dict[str, Any]:
        """
        Get NLI prediction from GPT-4o.
        
        Args:
            premise: Premise sentence
            hypothesis: Hypothesis sentence
            strategy: Prompting strategy ('zero-shot', 'few-shot', 'cot')
            
        Returns:
            Dictionary with prediction and metadata
        """
        # Create prompt
        prompt = PromptTemplates.get_prompt(strategy, premise, hypothesis)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100 if strategy != "cot" else 500,
                temperature=0.0
            )
            
            raw_response = response.choices[0].message.content.strip().lower()
            
            # Parse prediction
            prediction = self._parse_prediction(raw_response)
            
            return {
                "prediction": prediction,
                "raw_response": raw_response,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "model": self.model
            }
        except Exception as e:
            logger.error(f"GPT-4o prediction failed: {e}")
            return {
                "prediction": None,
                "error": str(e)
            }
    
    def _parse_prediction(self, response: str) -> Optional[str]:
        """Extract NLI label from response."""
        response = response.lower()
        
        # Check for exact matches
        for label in ["entailment", "neutral", "contradiction"]:
            if label in response:
                return label
        
        # Fallback
        return None


class BERTGPTHybridPipeline:
    """
    Hybrid pipeline combining BERT with GPT-4o.
    
    Uses BERT for initial predictions with confidence scoring,
    then routes low-confidence samples to GPT-4o for better accuracy.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.85,
        gpt_model: str = "gpt-4o-mini",
        gpt_strategy: str = "few-shot"
    ):
        """
        Initialize the hybrid pipeline.
        
        Args:
            confidence_threshold: Minimum BERT confidence to accept
            gpt_model: GPT model to use for low-confidence samples
            gpt_strategy: Prompting strategy for GPT ('zero-shot', 'few-shot', 'cot')
        """
        self.confidence_threshold = confidence_threshold
        self.gpt_strategy = gpt_strategy
        
        # Initialize BERT classifier
        logger.info("Loading BERT classifier...")
        self.bert = BERTNLIClassifier()
        
        # Initialize GPT-4o client (lazy)
        self.gpt = None
        self.gpt_model = gpt_model
    
    def _ensure_gpt_client(self):
        """Lazy initialization of GPT client."""
        if self.gpt is None:
            logger.info("Initializing GPT-4o client...")
            self.gpt = GPT4OClient(model=self.gpt_model)
    
    def run(
        self,
        df: pd.DataFrame,
        label_col: str = "label",
        show_progress: bool = True,
        bert_only: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run the hybrid pipeline.
        
        Args:
            df: DataFrame with premise, hypothesis, and label columns
            label_col: Column name for true labels
            show_progress: Whether to show progress bars
            
        Returns:
            Tuple of (result DataFrame, metrics dict)
        """
        logger.info(f"Starting hybrid pipeline with {len(df)} samples")
        logger.info(f"Confidence threshold: {self.confidence_threshold}")
        
        # Step 1: Run BERT on all samples
        logger.info("Step 1: Running BERT inference...")
        result_df = self.bert.predict_batch(df, show_progress=show_progress)
        
        # Step 2: Analyze confidence distribution
        logger.info("Step 2: Analyzing confidence distribution...")
        confidence_stats = self.bert.analyze_confidence_distribution(result_df, label_col)
        
        logger.info(f"  Mean confidence: {confidence_stats['mean_confidence']:.4f}")
        logger.info(f"  Optimal threshold suggestion: {confidence_stats['optimal_threshold']:.2f}")
        
        # Step 3: Identify low-confidence samples
        low_conf_mask = result_df["bert_confidence"] < self.confidence_threshold
        n_low_conf = low_conf_mask.sum()
        
        logger.info(f"Step 3: Identified {n_low_conf} low-confidence samples ({n_low_conf/len(df)*100:.1f}%)")
        
        # Initialize final prediction column with BERT predictions
        result_df["final_prediction"] = result_df["bert_prediction"]
        result_df["prediction_source"] = "bert"
        result_df["gpt_prediction"] = None
        result_df["gpt_tokens"] = 0
        
        # Step 4: Route low-confidence samples to GPT-4o
        if n_low_conf > 0 and not bert_only:
            try:
                self._ensure_gpt_client()
                logger.info(f"Step 4: Routing {n_low_conf} samples to GPT-4o...")
                
                low_conf_indices = result_df[low_conf_mask].index
                
                iterator = low_conf_indices
                if show_progress:
                    iterator = tqdm(iterator, desc="GPT-4o Inference")
                
                for idx in iterator:
                    row = result_df.loc[idx]
                    
                    gpt_result = self.gpt.predict(
                        row["premise"],
                        row["hypothesis"],
                        strategy=self.gpt_strategy
                    )
                    
                    if gpt_result["prediction"]:
                        result_df.loc[idx, "final_prediction"] = gpt_result["prediction"]
                        result_df.loc[idx, "prediction_source"] = "gpt-4o"
                        result_df.loc[idx, "gpt_prediction"] = gpt_result["prediction"]
                        result_df.loc[idx, "gpt_tokens"] = gpt_result.get("prompt_tokens", 0) + gpt_result.get("completion_tokens", 0)
            except Exception as e:
                logger.warning(f"GPT-4o routing failed: {e}. Using BERT-only predictions.")
        elif bert_only:
            logger.info(f"Step 4: BERT-only mode - skipping GPT-4o routing for {n_low_conf} low-confidence samples")
        else:
            logger.info("Step 4: No samples need GPT-4o routing (all high confidence)")
        
        # Step 5: Calculate final metrics
        logger.info("Step 5: Calculating final metrics...")
        metrics = self._calculate_metrics(result_df, label_col, confidence_stats)
        
        return result_df, metrics
    
    def _calculate_metrics(
        self,
        df: pd.DataFrame,
        label_col: str,
        confidence_stats: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate comprehensive metrics."""
        y_true = df[label_col].values
        
        # BERT-only metrics
        y_bert = df["bert_prediction"].values
        bert_acc = accuracy_score(y_true, y_bert)
        bert_f1 = f1_score(y_true, y_bert, average="macro")
        
        # Hybrid metrics
        y_hybrid = df["final_prediction"].values
        hybrid_acc = accuracy_score(y_true, y_hybrid)
        hybrid_f1 = f1_score(y_true, y_hybrid, average="macro")
        
        # Routing stats
        n_bert = (df["prediction_source"] == "bert").sum()
        n_gpt = (df["prediction_source"] == "gpt-4o").sum()
        total_gpt_tokens = df["gpt_tokens"].sum()
        
        # Per-class F1
        labels = ["entailment", "neutral", "contradiction"]
        per_class_f1_bert = {}
        per_class_f1_hybrid = {}
        
        for label in labels:
            y_true_bin = (y_true == label).astype(int)
            y_bert_bin = (y_bert == label).astype(int)
            y_hybrid_bin = (y_hybrid == label).astype(int)
            
            per_class_f1_bert[label] = float(f1_score(y_true_bin, y_bert_bin, zero_division=0))
            per_class_f1_hybrid[label] = float(f1_score(y_true_bin, y_hybrid_bin, zero_division=0))
        
        metrics = {
            "bert_only": {
                "accuracy": float(bert_acc),
                "macro_f1": float(bert_f1),
                "per_class_f1": per_class_f1_bert
            },
            "hybrid": {
                "accuracy": float(hybrid_acc),
                "macro_f1": float(hybrid_f1),
                "per_class_f1": per_class_f1_hybrid
            },
            "improvement": {
                "accuracy_gain": float(hybrid_acc - bert_acc),
                "f1_gain": float(hybrid_f1 - bert_f1)
            },
            "routing": {
                "n_bert_predictions": int(n_bert),
                "n_gpt_predictions": int(n_gpt),
                "gpt_percentage": float(n_gpt / len(df) * 100),
                "total_gpt_tokens": int(total_gpt_tokens),
                "confidence_threshold": self.confidence_threshold
            },
            "confidence_analysis": confidence_stats
        }
        
        return metrics


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="BERT + GPT-4o Hybrid NLI Pipeline")
    parser.add_argument("--samples", type=int, default=75,
                       help="Number of samples to process")
    parser.add_argument("--confidence-threshold", type=float, default=0.85,
                       help="Minimum BERT confidence to accept (default: 0.85)")
    parser.add_argument("--gpt-model", type=str, default="gpt-4o-mini",
                       help="GPT model to use (default: gpt-4o-mini)")
    parser.add_argument("--gpt-strategy", type=str, default="few-shot",
                       choices=["zero-shot", "few-shot", "cot"],
                       help="Prompting strategy for GPT (default: few-shot)")
    parser.add_argument("--input", type=str, default="data/processed/test.csv",
                       help="Input CSV file")
    parser.add_argument("--output", type=str, default="data/predictions/bert_gpt_hybrid.csv",
                       help="Output CSV file")
    parser.add_argument("--bert-only", action="store_true",
                       help="Run BERT-only mode without GPT-4o fallback")
    
    args = parser.parse_args()
    
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     BERT + GPT-4o Hybrid NLI Pipeline                    ║")
    print("║     Confidence-Based Adaptive Routing                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input: {args.input}")
    print(f"Samples: {args.samples}")
    print(f"Confidence threshold: {args.confidence_threshold}")
    print(f"GPT model: {args.gpt_model}")
    print(f"GPT strategy: {args.gpt_strategy}")
    
    # Load data
    df = pd.read_csv(args.input)
    if args.samples < len(df):
        df = df.sample(n=args.samples, random_state=42).reset_index(drop=True)
    
    logger.info(f"Loaded {len(df)} samples from {args.input}")
    
    # Run pipeline
    pipeline = BERTGPTHybridPipeline(
        confidence_threshold=args.confidence_threshold,
        gpt_model=args.gpt_model,
        gpt_strategy=args.gpt_strategy
    )
    
    result_df, metrics = pipeline.run(df, bert_only=args.bert_only)
    
    # Save results
    result_df.to_csv(args.output, index=False)
    
    # Save metrics
    metrics_path = args.output.replace(".csv", "_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    print("\n📊 BERT-Only Results:")
    print(f"   Accuracy: {metrics['bert_only']['accuracy']:.4f}")
    print(f"   Macro F1: {metrics['bert_only']['macro_f1']:.4f}")
    
    print("\n📊 Hybrid (BERT + GPT-4o) Results:")
    print(f"   Accuracy: {metrics['hybrid']['accuracy']:.4f}")
    print(f"   Macro F1: {metrics['hybrid']['macro_f1']:.4f}")
    
    print("\n📈 Improvement:")
    print(f"   Accuracy gain: {metrics['improvement']['accuracy_gain']:+.4f}")
    print(f"   F1 gain: {metrics['improvement']['f1_gain']:+.4f}")
    
    print("\n🚦 Routing Statistics:")
    print(f"   BERT predictions: {metrics['routing']['n_bert_predictions']}")
    print(f"   GPT-4o predictions: {metrics['routing']['n_gpt_predictions']}")
    print(f"   GPT-4o usage: {metrics['routing']['gpt_percentage']:.1f}%")
    print(f"   Total GPT tokens: {metrics['routing']['total_gpt_tokens']:,}")
    
    print(f"\n✅ Results saved to: {args.output}")
    print(f"✅ Metrics saved to: {metrics_path}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
