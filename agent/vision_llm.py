"""
Claude Vision-based package damage analyzer.
Uses Anthropic's Claude Vision API for intelligent damage assessment.
"""
import base64
import json
import time
from typing import Optional
from .schema import LLMAnalysisResult

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    print("Warning: Anthropic library not available. LLM analysis will be disabled.")
    ANTHROPIC_AVAILABLE = False
    Anthropic = None


class VisionLLMAnalyzer:
    """Claude Vision-based package damage analyzer."""
    
    def __init__(self, api_key: Optional[str] = None):
        if not ANTHROPIC_AVAILABLE:
            self.client = None
            return
            
        try:
            # Initialize Anthropic client with API key
            if api_key:
                self.client = Anthropic(api_key=api_key)
            else:
                # Use environment variable
                import os
                api_key = os.getenv('ANTHROPIC_API_KEY')
                if api_key:
                    self.client = Anthropic(api_key=api_key)
                else:
                    print("Warning: No ANTHROPIC_API_KEY found in environment")
                    self.client = None
        except Exception as e:
            print(f"Warning: Could not initialize Anthropic client: {e}")
            self.client = None
            
        self.model = "claude-3-5-sonnet-20241022"
        
    def analyze_image(self, image_path: str, cv_score: float = 0.0) -> LLMAnalysisResult:
        """
        Analyze package image using Claude Vision.
        
        Args:
            image_path: Path to the image file
            cv_score: CV preprocessing score for context
            
        Returns:
            LLMAnalysisResult with classification and recommendation
        """
        start_time = time.time()
        
        if not self.client:
            # Return fallback result when client unavailable
            processing_time = (time.time() - start_time) * 1000
            return LLMAnalysisResult(
                classification="uncertain",
                confidence=0.30,
                rationale="LLM analysis unavailable - no API client",
                recommendation="hold_for_review",
                processing_time_ms=processing_time
            )
        
        try:
            # Load and encode image
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            # Build analysis prompt
            prompt = self._build_analysis_prompt(cv_score)
            
            # Call Claude Vision API
            message = self.client.messages.create(
                model=self.model,
                max_tokens=500,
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
                            "text": prompt
                        }
                    ]
                }]
            )
            
            # Parse response
            response_text = message.content[0].text
            result = self._parse_llm_response(response_text)
            
            processing_time = (time.time() - start_time) * 1000
            result.processing_time_ms = processing_time
            
            return result
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            return LLMAnalysisResult(
                classification="uncertain",
                confidence=0.20,
                rationale=f"LLM analysis failed: {str(e)[:50]}",
                recommendation="hold_for_review",
                processing_time_ms=processing_time
            )    
    def _build_analysis_prompt(self, cv_score: float) -> str:
        """Build analysis prompt for Claude Vision."""
        return f"""You are a professional package damage assessor working for a major shipping company. Your job is to quickly and accurately assess package damage from photos to make shipping decisions.

CONTEXT: CV preprocessing detected damage likelihood of {cv_score:.3f} (0.0=pristine, 1.0=severely damaged)

CRITICAL DISTINCTION - STRUCTURAL vs CONTENT EXPOSURE:
• Structural damage alone (box dented, edges crushed, corners compressed) = MINOR if contents aren't exposed
• Content exposure (tears/holes showing contents, open seams, punctures) = SEVERE
• Focus on whether CONTENTS are at risk, not just cosmetic package damage

DAMAGE CLASSIFICATION GUIDE:
• no_damage: Package intact with minimal wear that doesn't compromise structural integrity. Examples: very light corner wear, minor surface scratches, intact seals
• minor_damage: Structural deformation WITHOUT content exposure. Examples: edge crushing, corner dents, side compression, torn labels - but box still sealed and contents protected
• severe_damage: Damage that EXPOSES or THREATENS contents. Examples: tears showing contents, open seams, punctures, major structural collapse affecting contents
• uncertain: Image quality poor or damage severity unclear

DAMAGE TYPE CLASSIFICATION:
• structural: Damage to box structure (dents, crushing, corner damage) that doesn't expose contents
• spot: Localized damage like puncture holes, small tears, isolated impact damage  
• water: Water damage, staining, moisture damage, discoloration from liquid exposure
• none: No visible damage
• mixed: Multiple types of damage present

CONTENT IDENTIFICATION:
Look for symbols, text, or labels that indicate package contents:
• Electronics: LCD, LED, SCDU, MCDU, HCDU, COMPUTER, MONITOR, TV
• Directional symbols: arrows indicating "THIS SIDE UP", orientation markings
• Fragile indicators: FRAGILE, HANDLE WITH CARE, GLASS symbols
• Hazardous materials: HAZMAT symbols, chemical warnings
• Any readable text that suggests contents (brand names, product codes, descriptions)

RECOMMENDATION LOGIC:
• ship_as_is: No damage or very minimal cosmetic wear
• repackage_and_ship: Structural damage but contents safe - repackage for customer satisfaction and protection
• hold_for_review: Borderline cases requiring human judgment
• scrap: Contents exposed or at risk of damage during shipping

KEY ASSESSMENT CRITERIA:
1. Are contents visible or exposed? → severe_damage
2. Is structural integrity compromised but contents still protected? → minor_damage  
3. Could contents be damaged during continued shipping? → Consider severity
4. Is it just cosmetic/aesthetic damage? → minor_damage + repackage_and_ship
5. What type of damage is present? → classify damage_type
6. What content can be identified from visible text/symbols? → list identified_content

CONFIDENCE SCORING:
• 0.9-1.0: Very clear assessment, obvious damage state
• 0.7-0.9: Clear assessment with good image quality
• 0.5-0.7: Moderate confidence, some uncertainty
• 0.3-0.5: Low confidence, poor visibility or borderline case
• 0.0-0.3: Very uncertain, recommend human review

Respond with ONLY valid JSON:
{{
  "classification": "no_damage|minor_damage|severe_damage|uncertain",
  "confidence": 0.XX,
  "rationale": "Specific observations about package condition and content exposure risk in 30-50 words",
  "recommendation": "ship_as_is|repackage_and_ship|hold_for_review|scrap",
  "damage_type": "structural|spot|water|none|mixed",
  "identified_content": ["list", "of", "identified", "content", "indicators"]
}}"""

    def _parse_llm_response(self, response_text: str) -> LLMAnalysisResult:
        """Parse and validate LLM JSON response."""
        try:
            # Clean response - remove potential markdown formatting
            clean_text = response_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text.replace("```json", "").replace("```", "").strip()
            
            # Parse JSON
            data = json.loads(clean_text)
            
            # Validate required fields
            classification = data.get("classification", "uncertain")
            confidence = float(data.get("confidence", 0.5))
            rationale = data.get("rationale", "No rationale provided")
            recommendation = data.get("recommendation", "hold_for_review")
            damage_type = data.get("damage_type", "none")
            identified_content = data.get("identified_content", [])
            
            # Validate enum values
            valid_classifications = ["no_damage", "minor_damage", "severe_damage", "uncertain"]
            valid_recommendations = ["ship_as_is", "repackage_and_ship", "hold_for_review", "scrap"]
            valid_damage_types = ["structural", "spot", "water", "none", "mixed"]
            
            if classification not in valid_classifications:
                classification = "uncertain"
            if recommendation not in valid_recommendations:
                recommendation = "hold_for_review"
            if damage_type not in valid_damage_types:
                damage_type = "none"
            
            # Ensure identified_content is a list
            if not isinstance(identified_content, list):
                identified_content = []
            
            # Clamp confidence
            confidence = max(0.0, min(1.0, confidence))
            
            return LLMAnalysisResult(
                classification=classification,
                confidence=confidence,
                rationale=rationale[:300],  # Truncate if too long
                recommendation=recommendation,
                damage_type=damage_type,
                identified_content=identified_content,
                processing_time_ms=0.0  # Will be set by caller
            )
            
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            # Return fallback result for parsing errors
            return LLMAnalysisResult(
                classification="uncertain",
                confidence=0.25,
                rationale=f"Failed to parse LLM response: {str(e)[:50]}",
                recommendation="hold_for_review",
                damage_type="none",
                identified_content=[],
                processing_time_ms=0.0
            )