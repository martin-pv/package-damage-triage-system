"""
Main orchestration router for the package damage triage system.
Coordinates the multi-stage pipeline and provides Q&A functionality.
"""
import os
import json
from datetime import datetime
from typing import Optional, Dict, Any, List
from .schema import TriageResult
from .cv_precheck import CVPrechecker
from .vision_llm import VisionLLMAnalyzer
from .fallback_vit import FallbackViTAnalyzer
from .policy import PolicyReconciler
from .ocr_detector import OCRDetector
from .marking_kb import MarkingKnowledgeBase


class PackageTriageRouter:
    """Main orchestrator for the package damage triage system."""
    
    def __init__(self, anthropic_api_key: Optional[str] = None):
        """Initialize all components of the triage system."""
        self.cv_checker = CVPrechecker()
        self.llm_analyzer = VisionLLMAnalyzer(api_key=anthropic_api_key)
        self.fallback_analyzer = FallbackViTAnalyzer()
        self.policy_reconciler = PolicyReconciler()
        self.ocr_detector = OCRDetector()
        self.marking_kb = MarkingKnowledgeBase()
        
    def triage_image(self, image_path: str, image_id: Optional[str] = None) -> TriageResult:
        """
        Run complete triage analysis on a single image.
        
        Args:
            image_path: Path to the image file
            image_id: Optional unique identifier (defaults to filename)
            
        Returns:
            TriageResult with complete analysis
        """
        if image_id is None:
            image_id = os.path.basename(image_path)
        
        try:
            # Stage 1: CV Preprocessing
            cv_result = self.cv_checker.analyze_image(image_path)
            
            # Stage 2: OCR Text Detection
            ocr_result = self.ocr_detector.detect_text(image_path)
            
            # Stage 3: Marking Analysis (with LLM fallback if OCR fails)
            if ocr_result.detected_text and not any("OCR failed" in text for text in ocr_result.detected_text):
                detected_markings = self.ocr_detector.extract_shipping_markings(ocr_result.detected_text)
            else:
                # Use LLM for marking detection as fallback
                detected_markings = self._llm_detect_markings(image_path)
                
            marking_definitions = self._analyze_markings(detected_markings)
            
            # Save cropped markings if any detected
            marking_crops = []
            if detected_markings:
                marking_crops = self.ocr_detector.crop_and_save_markings(image_path, ocr_result, image_id)
            
            # Stage 4: Vision LLM Analysis
            llm_result = self.llm_analyzer.analyze_image(image_path, cv_result.cv_score)
            
            # Save damage-specific crops based on damage type
            damage_crops = []
            if hasattr(llm_result, 'damage_type') and llm_result.damage_type != 'none':
                damage_type = llm_result.damage_type
                if damage_type in ['structural', 'mixed']:
                    damage_crops.extend(self.ocr_detector.detect_and_crop_damage_areas(image_path, "dents", image_id))
                if damage_type in ['water', 'mixed']:
                    damage_crops.extend(self.ocr_detector.detect_and_crop_damage_areas(image_path, "liquid", image_id))
                if damage_type in ['spot', 'mixed']:
                    damage_crops.extend(self.ocr_detector.detect_and_crop_damage_areas(image_path, "tears", image_id))
            
            # Stage 5: Check if fallback model is needed
            if self.policy_reconciler.should_use_fallback(llm_result.confidence):
                # Run fallback model
                fallback_result = self.fallback_analyzer.analyze_image(image_path)
                
                # Reconcile all results
                final_result = self.policy_reconciler.reconcile_with_fallback(
                    cv_result, llm_result, fallback_result, image_id
                )
            else:
                # Use only CV and LLM results
                final_result = self.policy_reconciler.reconcile(cv_result, llm_result, image_id)
            
            # Add marking information to final result
            final_result.detected_markings = detected_markings
            final_result.marking_definitions = marking_definitions
            
            return final_result
            
        except Exception as e:
            # Return error result
            return TriageResult(
                image_id=image_id,
                classification="uncertain",
                confidence=0.0,
                rationale=f"Analysis failed: {str(e)}",
                recommendation="hold_for_review",
                model_signals=[f"error:{str(e)[:50]}"]
            )
    
    def _analyze_markings(self, detected_markings: List[str]) -> List[str]:
        """
        Analyze detected markings and return their definitions.
        
        Args:
            detected_markings: List of detected marking texts
            
        Returns:
            List of marking definitions
        """
        definitions = []
        
        found_markings = self.marking_kb.find_markings(detected_markings)
        for marking_info in found_markings:
            definition = f"{marking_info['marking']}: {marking_info['definition']}"
            if marking_info['importance'] in ['high', 'critical']:
                definition += f" [IMPORTANT: {marking_info['importance'].upper()}]"
            definitions.append(definition)
        
        # Handle unknown markings
        known_texts = [m['detected_text'] for m in found_markings]
        for marking in detected_markings:
            if marking not in known_texts:
                definitions.append(f"{marking}: Unknown marking - requires research")
        
        return definitions
    
    def research_unknown_marking(self, marking_text: str, context: str = "") -> str:
        """
        Research an unknown marking using LLM.
        
        Args:
            marking_text: The unknown marking text
            context: Additional context about where it was found
            
        Returns:
            LLM-generated definition and recommendations
        """
        if not self.llm_analyzer.client:
            return f"Cannot research '{marking_text}' - LLM not available"
        
        try:
            prompt = f"""You are a shipping and logistics expert. Research this marking found on a package:

MARKING: "{marking_text}"
CONTEXT: {context if context else "Found on shipping package"}

Provide analysis in this format:
- CATEGORY: (fragile/orientation/hazmat/shipping/content/handling/other)
- DEFINITION: (what this marking means)
- IMPORTANCE: (low/medium/high/critical)
- RECOMMENDATIONS: (how to handle packages with this marking)
- VARIATIONS: (other ways this might appear)

Be concise but thorough. If uncertain, indicate so."""

            message = self.llm_analyzer.client.messages.create(
                model=self.llm_analyzer.model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return message.content[0].text
            
        except Exception as e:
            return f"Research failed for '{marking_text}': {str(e)}"
    
    def add_marking_to_kb(self, marking_text: str, category: str, definition: str,
                         importance: str = "medium", recommendations: List[str] = None) -> bool:
        """
        Add a new marking to the knowledge base.
        
        Args:
            marking_text: The marking text
            category: Category of the marking
            definition: Definition of the marking
            importance: Importance level
            recommendations: Handling recommendations
            
        Returns:
            True if successfully added
        """
        try:
            self.marking_kb.add_new_marking(
                text=marking_text,
                category=category, 
                definition=definition,
                importance=importance,
                recommendations=recommendations or []
            )
            return True
        except Exception as e:
            print(f"Failed to add marking: {e}")
            return False
    
    def get_marking_summary(self) -> Dict[str, Any]:
        """Get summary of marking knowledge base."""
        all_markings = self.marking_kb.get_all_markings()
        
        categories = {}
        for marking in all_markings:
            if marking.category not in categories:
                categories[marking.category] = []
            categories[marking.category].append({
                "text": marking.marking_text,
                "definition": marking.definition,
                "importance": marking.importance,
                "validated": marking.validated
            })
        
        return {
            "total_markings": len(all_markings),
            "categories": categories,
            "validated_count": sum(1 for m in all_markings if m.validated),
            "unvalidated_count": sum(1 for m in all_markings if not m.validated)
        }
    
    def _llm_detect_markings(self, image_path: str) -> List[str]:
        """Use LLM as fallback to detect shipping markings when OCR fails."""
        try:
            # Use the Vision LLM to detect markings
            import base64
            
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            # Create a specialized prompt for marking detection
            marking_prompt = """You are analyzing a shipping package image to identify visible text markings and labels. 
            
            Look for and extract ANY visible text including:
            - Shipping labels (FRAGILE, HANDLE WITH CARE, THIS SIDE UP)
            - Content indicators (LCD, ELECTRONICS, BOOKS, etc.)
            - Directional markings (arrows, orientation text)
            - Hazmat/warning labels 
            - Company/brand names
            - Tracking numbers or codes
            - Any other readable text on the package
            
            Return ONLY a JSON array of detected text strings, for example:
            ["FRAGILE", "HANDLE WITH CARE", "LCD", "PRIORITY SHIPPING"]
            
            If no text is visible, return: []
            """
            
            if self.llm_analyzer.client:
                message = self.llm_analyzer.client.messages.create(
                    model=self.llm_analyzer.model,
                    max_tokens=200,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg", 
                                    "data": image_data
                                }
                            },
                            {
                                "type": "text",
                                "text": marking_prompt
                            }
                        ]
                    }]
                )
                
                response_text = message.content[0].text
                
                # Parse JSON response
                import json
                try:
                    markings = json.loads(response_text)
                    if isinstance(markings, list):
                        return [str(m) for m in markings if m]
                except json.JSONDecodeError:
                    # Fallback: extract text manually from response
                    import re
                    text_matches = re.findall(r'"([^"]+)"', response_text)
                    return text_matches[:10]  # Limit to 10 markings
                        
        except Exception as e:
            print(f"LLM marking detection failed: {e}")
        
        return ["Unknown marking - requires research"]
    
    def answer_question(self, triage_result: TriageResult, question: str) -> str:
        """
        Answer questions about a triage result using LLM.
        
        Args:
            triage_result: The analysis result to ask about
            question: User's question
            
        Returns:
            Answer string
        """
        if not self.llm_analyzer.client:
            return "Q&A service unavailable - LLM not available"
        
        try:
            # Build context from triage result
            context = f"""Package Analysis Results:
- Image: {triage_result.image_id}
- Classification: {triage_result.classification}
- Confidence: {triage_result.confidence:.1%}
- Recommendation: {triage_result.recommendation}
- Rationale: {triage_result.rationale}
- Fallback used: {triage_result.fallback_model_used}
- Detected markings: {', '.join(triage_result.detected_markings) if triage_result.detected_markings else 'None'}
- Marking definitions: {'; '.join(triage_result.marking_definitions) if triage_result.marking_definitions else 'None'}
- Model signals: {', '.join(triage_result.model_signals)}"""

            prompt = f"""You are a shipping logistics expert. Answer this question about a package analysis:

QUESTION: {question}

ANALYSIS CONTEXT:
{context}

Provide a clear, helpful answer based on the analysis results. Consider the damage assessment, markings found, and shipping recommendations."""

            message = self.llm_analyzer.client.messages.create(
                model=self.llm_analyzer.model,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return message.content[0].text
            
        except Exception as e:
            return f"Failed to answer question: {str(e)}"