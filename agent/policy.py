"""
Policy reconciliation logic for combining different analysis signals.
Handles decision-making between CV precheck, LLM analysis, and fallback models.
"""
from datetime import datetime
from .schema import TriageResult, CVPrecheckResult, LLMAnalysisResult, FallbackModelResult


class PolicyReconciler:
    """Combines signals from different analysis stages into final decisions."""
    
    def __init__(self):
        self.confidence_threshold = 0.90  # Use fallback model when LLM confidence < 90%
        
    def reconcile(self, cv_result: CVPrecheckResult, 
                  llm_result: LLMAnalysisResult,
                  image_id: str) -> TriageResult:
        """
        Reconcile CV precheck and LLM analysis into final triage result.
        
        Args:
            cv_result: OpenCV preprocessing result
            llm_result: Vision LLM analysis result  
            image_id: Unique identifier for the image
            
        Returns:
            Final TriageResult with reconciled decision
        """
        # Use LLM result as primary classification
        classification = llm_result.classification
        rationale = llm_result.rationale
        
        # Adjust confidence based on CV agreement
        confidence_adjustment = self._calculate_confidence_adjustment(cv_result, llm_result)
        adjusted_confidence = min(max(llm_result.confidence + confidence_adjustment, 0.0), 1.0)
        
        # Determine final recommendation
        recommendation = self._determine_recommendation(classification, adjusted_confidence, cv_result.cv_score)
        
        # Generate justification
        justification = self._generate_justification(
            classification, recommendation, llm_result.confidence, adjusted_confidence, cv_result.cv_score, False
        )
        
        # Combine model signals
        model_signals = [
            f"cv:{cv_result.cv_score:.2f}",
            f"llm:{llm_result.classification} {llm_result.confidence:.2f}"
        ]
        
        return TriageResult(
            image_id=image_id,
            classification=classification,
            confidence=adjusted_confidence,
            rationale=rationale,
            recommendation=recommendation,
            fallback_model_used=False,
            fallback_classification="",
            fallback_recommendation="",
            fallback_confidence=0.0,
            damage_type=llm_result.damage_type,
            identified_content=llm_result.identified_content,
            justification=justification,
            model_signals=model_signals
        )
    
    def reconcile_with_fallback(self, cv_result: CVPrecheckResult,
                               llm_result: LLMAnalysisResult,
                               fallback_result: FallbackModelResult,
                               image_id: str) -> TriageResult:
        """
        Reconcile all three analysis stages including fallback model.
        
        Args:
            cv_result: OpenCV preprocessing result
            llm_result: Vision LLM analysis result
            fallback_result: Fallback model result  
            image_id: Unique identifier for the image
            
        Returns:
            Final TriageResult with all models reconciled
        """
        # Primary classification from LLM
        llm_classification = llm_result.classification
        fallback_classification = fallback_result.classification
        
        # Determine final classification through weighted voting
        final_classification = self._reconcile_classifications(
            llm_classification, fallback_classification, cv_result.cv_score
        )
        
        # Calculate combined confidence
        final_confidence = self._calculate_combined_confidence(
            llm_result.confidence, fallback_result.confidence, cv_result.cv_score
        )
        
        # Enhanced rationale including fallback insights
        enhanced_rationale = self._build_enhanced_rationale(
            llm_result, fallback_result, final_classification
        )
        
        # Determine final recommendation
        final_recommendation = self._determine_recommendation(
            final_classification, final_confidence, cv_result.cv_score
        )
        
        # Combine all model signals
        model_signals = [
            f"cv:{cv_result.cv_score:.2f}",
            f"llm:{llm_result.classification} {llm_result.confidence:.2f}",
            f"vit:{fallback_result.classification} {fallback_result.confidence:.2f}"
        ]
        
        # Determine fallback recommendation
        fallback_recommendation = self._determine_recommendation(
            fallback_classification, fallback_result.confidence, cv_result.cv_score
        )
        
        # Generate enhanced justification with fallback info
        justification = self._generate_justification(
            final_classification, final_recommendation, llm_result.confidence, 
            final_confidence, cv_result.cv_score, True, fallback_result.confidence
        )
        
        return TriageResult(
            image_id=image_id,
            classification=final_classification,
            confidence=final_confidence,
            rationale=enhanced_rationale,
            recommendation=final_recommendation,
            fallback_model_used=True,
            fallback_classification=fallback_classification,
            fallback_recommendation=fallback_recommendation,
            fallback_confidence=fallback_result.confidence,
            damage_type=llm_result.damage_type,
            identified_content=llm_result.identified_content,
            justification=justification,
            model_signals=model_signals
        )
    
    def should_use_fallback(self, llm_confidence: float) -> bool:
        """Determine if fallback model should be used."""
        return llm_confidence < self.confidence_threshold
    
    def _calculate_confidence_adjustment(self, cv_result: CVPrecheckResult, 
                                       llm_result: LLMAnalysisResult) -> float:
        """Calculate confidence adjustment based on CV-LLM agreement."""
        # If CV and LLM broadly agree on damage level, boost confidence
        cv_damage_level = self._cv_score_to_damage_level(cv_result.cv_score)
        llm_damage_level = self._classification_to_damage_level(llm_result.classification)
        
        if cv_damage_level == llm_damage_level:
            return 0.1  # Small boost for agreement
        elif abs(cv_damage_level - llm_damage_level) == 1:
            return 0.0  # Neutral for adjacent levels
        else:
            return -0.05  # Small penalty for disagreement
    
    def _cv_score_to_damage_level(self, cv_score: float) -> int:
        """Convert CV score to damage level (0=none, 1=minor, 2=severe)."""
        if cv_score < 0.3:
            return 0  # no_damage
        elif cv_score < 0.7:
            return 1  # minor_damage
        else:
            return 2  # severe_damage
    
    def _classification_to_damage_level(self, classification: str) -> int:
        """Convert classification to damage level."""
        mapping = {
            "no_damage": 0,
            "minor_damage": 1, 
            "severe_damage": 2,
            "uncertain": 1  # Treat uncertain as middle level
        }
        return mapping.get(classification, 1)
    
    def _reconcile_classifications(self, llm_class: str, fallback_class: str, cv_score: float) -> str:
        """Reconcile LLM and fallback classifications."""
        # If both models agree, use that classification
        if llm_class == fallback_class:
            return llm_class
        
        # Convert to damage levels for comparison
        llm_level = self._classification_to_damage_level(llm_class)
        fallback_level = self._classification_to_damage_level(fallback_class)
        cv_level = self._cv_score_to_damage_level(cv_score)
        
        # Use majority voting with CV as tiebreaker
        levels = [llm_level, fallback_level, cv_level]
        # Give more weight to LLM (count it twice)
        levels.append(llm_level)
        
        # Find most common level
        level_counts = {0: levels.count(0), 1: levels.count(1), 2: levels.count(2)}
        final_level = max(level_counts, key=level_counts.get)
        
        # Convert back to classification
        level_to_class = {0: "no_damage", 1: "minor_damage", 2: "severe_damage"}
        return level_to_class[final_level]
    
    def _calculate_combined_confidence(self, llm_conf: float, fallback_conf: float, cv_score: float) -> float:
        """Calculate combined confidence from all sources."""
        # Weighted average with higher weight for LLM
        combined = (llm_conf * 0.6 + fallback_conf * 0.3 + (1.0 - abs(cv_score - 0.5) * 2) * 0.1)
        return min(max(combined, 0.0), 1.0)
    
    def _build_enhanced_rationale(self, llm_result: LLMAnalysisResult, 
                                 fallback_result: FallbackModelResult,
                                 final_classification: str) -> str:
        """Build enhanced rationale combining insights from both models."""
        base_rationale = llm_result.rationale[:150]  # Truncate base rationale
        
        if fallback_result.classification != llm_result.classification:
            fallback_insight = f" Fallback model suggests: {fallback_result.classification}."
        else:
            fallback_insight = f" Fallback model confirms: {fallback_result.classification}."
        
        agreement_note = " Models agree on assessment." if final_classification == llm_result.classification else " Final assessment balances model signals."
        
        enhanced = base_rationale + fallback_insight + agreement_note
        return enhanced[:300]  # Ensure within length limit
    
    def _determine_recommendation(self, classification: str, confidence: float, cv_score: float) -> str:
        """Determine shipping recommendation based on classification and confidence."""
        if classification == "no_damage":
            if confidence > 0.6:  # Lowered from 0.8
                return "ship_as_is"
            else:
                return "repackage_and_ship"  # Low confidence = be safer
        
        elif classification == "minor_damage":
            if confidence > 0.7:
                return "repackage_and_ship"
            else:
                return "hold_for_review"
        
        elif classification == "severe_damage":
            if confidence > 0.8:
                return "scrap"
            else:
                return "hold_for_review"  # Let human decide on borderline severe cases
        
        else:  # uncertain
            if cv_score > 0.7:  # High CV damage signal
                return "hold_for_review"
            else:
                return "repackage_and_ship"  # Conservative but not too restrictive
    
    def _generate_justification(self, classification: str, recommendation: str, 
                              llm_confidence: float, final_confidence: float, 
                              cv_score: float, fallback_used: bool, 
                              fallback_confidence: float = 0.0) -> str:
        """Generate justification for the final decision."""
        
        # Base justification on primary classification
        base_reason = {
            "no_damage": "Package shows minimal to no visible damage",
            "minor_damage": "Structural damage present but contents appear protected", 
            "severe_damage": "Content exposure or significant damage detected",
            "uncertain": "Analysis results unclear, requiring human judgment"
        }.get(classification, "Classification uncertain")
        
        # Confidence factor
        if final_confidence >= 0.9:
            confidence_note = "High confidence analysis"
        elif final_confidence >= 0.7:
            confidence_note = "Good confidence analysis"
        elif final_confidence >= 0.5:
            confidence_note = "Moderate confidence analysis"
        else:
            confidence_note = "Low confidence - requires review"
        
        # CV agreement factor
        cv_agreement = ""
        if cv_score < 0.3 and classification == "no_damage":
            cv_agreement = "CV analysis confirms minimal damage"
        elif cv_score > 0.7 and classification in ["severe_damage", "minor_damage"]:
            cv_agreement = "CV analysis confirms damage present"
        elif abs(cv_score - 0.5) > 0.2:
            cv_agreement = "Mixed signals between CV and AI analysis"
        
        # Fallback factor
        fallback_note = ""
        if fallback_used:
            if fallback_confidence >= 0.8:
                fallback_note = f"Fallback model provided strong secondary validation ({fallback_confidence:.1%})"
            else:
                fallback_note = f"Fallback model used due to low primary confidence ({fallback_confidence:.1%})"
        
        # Recommendation rationale
        rec_rationale = {
            "ship_as_is": "Safe to ship in current condition",
            "repackage_and_ship": "Repackaging recommended for protection/aesthetics", 
            "hold_for_review": "Human assessment needed for final decision",
            "scrap": "Package unsuitable for shipping due to damage risk"
        }.get(recommendation, "Decision pending review")
        
        # Combine all factors
        parts = [base_reason, confidence_note, cv_agreement, fallback_note, rec_rationale]
        justification = ". ".join([part for part in parts if part])
        
        return justification[:200]  # Limit length for display