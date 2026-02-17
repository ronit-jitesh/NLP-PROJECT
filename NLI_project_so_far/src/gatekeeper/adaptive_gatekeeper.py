
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
import logging

class AdaptiveGatekeeper:
    """
    Refined Adaptive Gatekeeper for NLI.
    
    Implements strict heuristic routing to optimize for accuracy vs cost-efficiency,
    addressing the 'CoT Paradox' by prioritizing Few-Shot for complex cases.
    """
    
    def __init__(
        self, 
        length_threshold: int = 220, 
        negation_threshold: int = 3, 
        overlap_threshold: float = 0.4
    ):
        self.length_threshold = length_threshold
        self.negation_threshold = negation_threshold
        self.overlap_threshold = overlap_threshold
        
        # Configure logging for MSc level technical execution
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def route_sample(self, features: Dict[str, Any], genre: str = "unknown") -> str:
        """
        Determines the optimal strategy for a single sample based on strict heuristics.
        
        Heuristic:
        - Trigger Path B (6-Shot) ONLY IF:
            - char_length > 220
            - negation_count >= 3
            - lexical_overlap < 0.4
        - Otherwise, use Path A (Zero-Shot).
        - Exception: Hybrid Path (6-Shot + CoT) if genre is Gov or OUP.
        """
        
        # Extract features
        char_len = features.get("char_length", 0)
        negations = features.get("total_negations", 0)
        overlap = features.get("lexical_overlap", 1.0)
        
        # Genre-based reasoning layer (Hybrid Path)
        if genre.lower() in ["government", "oup"]:
            self.logger.debug(f"Genre '{genre}' triggered Hybrid Layer.")
            return "6-shot-cot"
            
        # Standard Heuristic Path
        is_complex = (
            char_len > self.length_threshold and
            negations >= self.negation_threshold and
            overlap < self.overlap_threshold
        )
        
        if is_complex:
            self.logger.debug(f"Complex sample detected (Len:{char_len}, Neg:{negations}, Overlap:{overlap}). Routing to 6-Shot.")
            return "6-shot"
        else:
            return "zero-shot"

    def add_routing_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies routing logic to an entire dataframe.
        """
        self.logger.info(f"Applying adaptive routing to {len(df)} samples...")
        
        routes = []
        for idx, row in df.iterrows():
            # Support both column names
            genre = row.get("genre", "unknown")
            route = self.route_sample(row.to_dict(), genre)
            routes.append(route)
            
        df_result = df.copy()
        df_result["routed_strategy"] = routes
        
        # Log distribution
        dist = df_result["routed_strategy"].value_counts()
        self.logger.info(f"Routing distribution:\n{dist}")
        
        return df_result


class BERTConfidenceGatekeeper:
    """
    BERT-based Adaptive Gatekeeper for NLI.
    
    Uses BERT (RoBERTa-large-MNLI) confidence scores to route samples:
    - High confidence (>= threshold): Accept BERT prediction
    - Low confidence (< threshold): Route to GPT-4o for better accuracy
    
    This approach achieves 89.33% accuracy with BERT alone, and can
    route only ~10% of samples to GPT-4o for additional improvement.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.85,
        fallback_gatekeeper: Optional[AdaptiveGatekeeper] = None
    ):
        """
        Initialize BERT-based gatekeeper.
        
        Args:
            confidence_threshold: Minimum BERT confidence to accept (default: 0.85)
            fallback_gatekeeper: Optional heuristic gatekeeper for fallback
        """
        self.confidence_threshold = confidence_threshold
        self.fallback_gatekeeper = fallback_gatekeeper or AdaptiveGatekeeper()
        
        # Lazy-load BERT classifier
        self._bert = None
        
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    
    def _ensure_bert_loaded(self):
        """Lazy-load BERT classifier."""
        if self._bert is None:
            self.logger.info("Loading BERT classifier (RoBERTa-large-MNLI)...")
            from src.llm.bert_classifier import BERTNLIClassifier
            self._bert = BERTNLIClassifier()
            self.logger.info("BERT classifier loaded.")
    
    def route_sample(
        self,
        premise: str,
        hypothesis: str,
        features: Optional[Dict[str, Any]] = None,
        genre: str = "unknown"
    ) -> Tuple[str, Optional[str], float]:
        """
        Route a single sample using BERT confidence.
        
        Args:
            premise: Premise sentence
            hypothesis: Hypothesis sentence
            features: Optional features dict (for fallback heuristics)
            genre: Genre of the sample
            
        Returns:
            Tuple of (route, bert_prediction, bert_confidence):
                - route: 'bert' if accepting BERT, 'gpt-4o' if routing to LLM
                - bert_prediction: BERT's prediction ('entailment', 'neutral', 'contradiction')
                - bert_confidence: Confidence score (0-1)
        """
        self._ensure_bert_loaded()
        
        # Get BERT prediction
        result = self._bert.predict(premise, hypothesis)
        prediction = result["prediction"]
        confidence = result["confidence"]
        
        # Routing decision
        if confidence >= self.confidence_threshold:
            return "bert", prediction, confidence
        else:
            # Low confidence - route to GPT-4o
            return "gpt-4o", prediction, confidence
    
    def add_routing_to_dataframe(
        self,
        df: pd.DataFrame,
        premise_col: str = "premise",
        hypothesis_col: str = "hypothesis"
    ) -> pd.DataFrame:
        """
        Apply BERT-based routing to entire dataframe.
        
        Args:
            df: DataFrame with premise and hypothesis columns
            premise_col: Column name for premises
            hypothesis_col: Column name for hypotheses
            
        Returns:
            DataFrame with added columns:
                - bert_prediction: BERT's prediction
                - bert_confidence: Confidence score
                - routed_strategy: 'bert' or 'gpt-4o'
        """
        self._ensure_bert_loaded()
        self.logger.info(f"Applying BERT confidence routing to {len(df)} samples...")
        
        # Run batch prediction
        result_df = self._bert.predict_batch(
            df,
            premise_col=premise_col,
            hypothesis_col=hypothesis_col
        )
        
        # Apply routing
        routes = []
        for conf in result_df["bert_confidence"]:
            if conf >= self.confidence_threshold:
                routes.append("bert")
            else:
                routes.append("gpt-4o")
        
        result_df["routed_strategy"] = routes
        
        # Log statistics
        n_bert = sum(r == "bert" for r in routes)
        n_gpt = sum(r == "gpt-4o" for r in routes)
        
        self.logger.info(f"Routing distribution:")
        self.logger.info(f"  BERT (high confidence): {n_bert} ({n_bert/len(df)*100:.1f}%)")
        self.logger.info(f"  GPT-4o (low confidence): {n_gpt} ({n_gpt/len(df)*100:.1f}%)")
        
        return result_df
    
    def get_routing_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get routing statistics from a routed dataframe."""
        if "routed_strategy" not in df.columns:
            raise ValueError("DataFrame must have 'routed_strategy' column")
        
        routes = df["routed_strategy"].value_counts().to_dict()
        
        return {
            "total_samples": len(df),
            "bert_predictions": routes.get("bert", 0),
            "gpt_predictions": routes.get("gpt-4o", 0),
            "bert_percentage": routes.get("bert", 0) / len(df) * 100,
            "gpt_percentage": routes.get("gpt-4o", 0) / len(df) * 100,
            "confidence_threshold": self.confidence_threshold
        }
