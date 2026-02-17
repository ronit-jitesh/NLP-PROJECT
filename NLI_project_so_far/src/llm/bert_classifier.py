"""
BERT-based NLI Classifier with Confidence Scoring

Uses RoBERTa-large-MNLI pre-trained model from HuggingFace for
Natural Language Inference classification with confidence scores.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from tqdm import tqdm

# Lazy imports to avoid startup delay
_transformers_loaded = False
_model = None
_tokenizer = None


def _load_transformers():
    """Lazy load transformers to avoid startup delay."""
    global _transformers_loaded, _model, _tokenizer
    if _transformers_loaded:
        return
    
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    
    _transformers_loaded = True


class BERTNLIClassifier:
    """
    BERT-based NLI classifier with confidence scoring.
    
    Uses RoBERTa-large-MNLI pre-trained on 433k MultiNLI samples.
    Returns predictions with confidence scores for adaptive routing.
    
    Attributes:
        model_name: HuggingFace model identifier
        device: torch device (cuda/mps/cpu)
        confidence_method: How to calculate confidence ('max_prob' or 'margin')
    """
    
    # Label mapping for roberta-large-mnli
    LABEL_MAP = {
        0: "contradiction",
        1: "neutral", 
        2: "entailment"
    }
    
    def __init__(
        self,
        model_name: str = "roberta-large-mnli",
        device: Optional[str] = None,
        confidence_method: str = "max_prob"
    ):
        """
        Initialize the BERT NLI classifier.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ('cuda', 'mps', 'cpu', or None for auto)
            confidence_method: 'max_prob' (max softmax) or 'margin' (difference between top 2)
        """
        self.model_name = model_name
        self.confidence_method = confidence_method
        self.logger = logging.getLogger(__name__)
        
        # Import torch and transformers
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.logger.info(f"Loading BERT model: {model_name} on {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        self.logger.info(f"Model loaded successfully with {sum(p.numel() for p in self.model.parameters())/1e6:.1f}M parameters")
    
    def predict(
        self,
        premise: str,
        hypothesis: str
    ) -> Dict[str, Any]:
        """
        Predict NLI relationship with confidence score.
        
        Args:
            premise: Premise sentence
            hypothesis: Hypothesis sentence
            
        Returns:
            Dictionary with:
                - prediction: str ('entailment', 'neutral', 'contradiction')
                - confidence: float (0-1)
                - probabilities: dict of class -> probability
        """
        import torch
        
        # Tokenize
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        
        # Get prediction
        pred_idx = int(np.argmax(probs))
        prediction = self.LABEL_MAP[pred_idx]
        
        # Calculate confidence
        confidence = self._calculate_confidence(probs)
        
        # Format probabilities
        probabilities = {
            self.LABEL_MAP[i]: float(probs[i])
            for i in range(len(probs))
        }
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "raw_probs": probs.tolist()
        }
    
    def _calculate_confidence(self, probs: np.ndarray) -> float:
        """
        Calculate confidence score from probabilities.
        
        Args:
            probs: Softmax probabilities array
            
        Returns:
            Confidence score (0-1)
        """
        if self.confidence_method == "max_prob":
            # Simple: max probability
            return float(np.max(probs))
        elif self.confidence_method == "margin":
            # Margin: difference between top 2 probabilities
            sorted_probs = np.sort(probs)[::-1]
            return float(sorted_probs[0] - sorted_probs[1])
        else:
            return float(np.max(probs))
    
    def predict_batch(
        self,
        df: pd.DataFrame,
        premise_col: str = "premise",
        hypothesis_col: str = "hypothesis",
        batch_size: int = 16,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Predict on a batch of samples with confidence scores.
        
        Args:
            df: DataFrame with premise and hypothesis columns
            premise_col: Column name for premises
            hypothesis_col: Column name for hypotheses
            batch_size: Batch size for inference
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with added columns:
                - bert_prediction: str
                - bert_confidence: float
                - bert_prob_entailment: float
                - bert_prob_neutral: float
                - bert_prob_contradiction: float
        """
        import torch
        
        results = []
        n_samples = len(df)
        
        iterator = range(0, n_samples, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="BERT Inference")
        
        for i in iterator:
            batch_df = df.iloc[i:i+batch_size]
            
            # Tokenize batch
            premises = batch_df[premise_col].tolist()
            hypotheses = batch_df[hypothesis_col].tolist()
            
            inputs = self.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
            # Process each sample in batch
            for j, sample_probs in enumerate(probs):
                pred_idx = int(np.argmax(sample_probs))
                prediction = self.LABEL_MAP[pred_idx]
                confidence = self._calculate_confidence(sample_probs)
                
                results.append({
                    "bert_prediction": prediction,
                    "bert_confidence": confidence,
                    "bert_prob_entailment": float(sample_probs[2]),
                    "bert_prob_neutral": float(sample_probs[1]),
                    "bert_prob_contradiction": float(sample_probs[0])
                })
        
        # Add results to dataframe
        result_df = df.copy()
        for key in results[0].keys():
            result_df[key] = [r[key] for r in results]
        
        return result_df
    
    def analyze_confidence_distribution(
        self,
        df: pd.DataFrame,
        label_col: str = "label"
    ) -> Dict[str, Any]:
        """
        Analyze the confidence distribution and find optimal threshold.
        
        Args:
            df: DataFrame with bert_prediction, bert_confidence, and label columns
            label_col: Column name for true labels
            
        Returns:
            Dictionary with:
                - mean_confidence: float
                - confidence_percentiles: dict
                - accuracy_by_confidence: list of (threshold, accuracy, coverage)
                - optimal_threshold: float
        """
        # Ensure predictions exist
        if "bert_confidence" not in df.columns:
            raise ValueError("Run predict_batch first")
        
        # Basic stats
        confidences = df["bert_confidence"].values
        correct = (df["bert_prediction"] == df[label_col]).values
        
        stats = {
            "mean_confidence": float(np.mean(confidences)),
            "std_confidence": float(np.std(confidences)),
            "confidence_percentiles": {
                "10%": float(np.percentile(confidences, 10)),
                "25%": float(np.percentile(confidences, 25)),
                "50%": float(np.percentile(confidences, 50)),
                "75%": float(np.percentile(confidences, 75)),
                "90%": float(np.percentile(confidences, 90))
            }
        }
        
        # Accuracy by threshold
        thresholds = np.arange(0.5, 0.99, 0.05)
        accuracy_by_threshold = []
        
        for thresh in thresholds:
            mask = confidences >= thresh
            if mask.sum() > 0:
                acc = correct[mask].mean()
                coverage = mask.mean()
                accuracy_by_threshold.append({
                    "threshold": float(thresh),
                    "accuracy": float(acc),
                    "coverage": float(coverage),
                    "n_samples": int(mask.sum())
                })
        
        stats["accuracy_by_threshold"] = accuracy_by_threshold
        
        # Find optimal threshold (accuracy > 90% with max coverage)
        optimal = None
        for item in accuracy_by_threshold:
            if item["accuracy"] >= 0.90 and item["coverage"] >= 0.3:
                if optimal is None or item["coverage"] > optimal["coverage"]:
                    optimal = item
        
        stats["optimal_threshold"] = optimal["threshold"] if optimal else 0.85
        
        # Accuracy for correct predictions with high confidence
        high_conf_mask = confidences >= 0.85
        if high_conf_mask.sum() > 0:
            stats["high_confidence_accuracy"] = float(correct[high_conf_mask].mean())
            stats["high_confidence_coverage"] = float(high_conf_mask.mean())
        
        return stats


if __name__ == "__main__":
    # Test the classifier
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 60)
    print("Testing BERT NLI Classifier")
    print("=" * 60)
    
    clf = BERTNLIClassifier()
    
    # Test cases
    test_cases = [
        {
            "premise": "The cat sat on the mat.",
            "hypothesis": "The cat is on the mat.",
            "expected": "entailment"
        },
        {
            "premise": "The sun is shining brightly.",
            "hypothesis": "It is raining heavily.",
            "expected": "contradiction"
        },
        {
            "premise": "John went to the store.",
            "hypothesis": "John bought apples.",
            "expected": "neutral"
        }
    ]
    
    print("\n📊 Single Prediction Tests:")
    for i, case in enumerate(test_cases):
        result = clf.predict(case["premise"], case["hypothesis"])
        status = "✓" if result["prediction"] == case["expected"] else "✗"
        print(f"\nTest {i+1}: {status}")
        print(f"  Premise: {case['premise']}")
        print(f"  Hypothesis: {case['hypothesis']}")
        print(f"  Expected: {case['expected']}")
        print(f"  Predicted: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Probabilities: {result['probabilities']}")
    
    print("\n✅ BERT Classifier tests complete!")
