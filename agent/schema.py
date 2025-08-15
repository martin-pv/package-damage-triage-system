"""
Pydantic models for package damage triage system.
Defines the exact JSON schema required for triage results.
"""
from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class TriageResult(BaseModel):
    """Main result schema for package damage triage."""
    
    image_id: str = Field(description="Unique identifier for the image")
    classification: Literal["no_damage", "minor_damage", "severe_damage", "uncertain"] = Field(
        description="Damage classification category"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0"
    )
    rationale: str = Field(
        max_length=300, description="Brief explanation of the classification (≤60 words)"
    )
    recommendation: Literal["ship_as_is", "repackage_and_ship", "hold_for_review", "scrap"] = Field(
        description="Recommended action for the package"
    )
    fallback_model_used: bool = Field(
        default=False, description="Whether fallback model was triggered"
    )
    fallback_classification: str = Field(
        default="", description="Fallback model classification if used"
    )
    fallback_recommendation: str = Field(
        default="", description="Fallback model recommendation if used"
    )
    fallback_confidence: float = Field(
        default=0.0, description="Fallback model confidence score"
    )
    damage_type: Literal["structural", "spot", "water", "none", "mixed"] = Field(
        default="none", description="Type of damage detected"
    )
    identified_content: List[str] = Field(
        default_factory=list, description="Identified package content from symbols/text"
    )
    justification: str = Field(
        default="", description="Justification for the final decision"
    )
    detected_markings: List[str] = Field(
        default_factory=list, description="OCR-detected text/markings on package"
    )
    marking_definitions: List[str] = Field(
        default_factory=list, description="Definitions of detected markings"
    )
    model_signals: List[str] = Field(
        default_factory=list, description="Signals from different analysis stages"
    )
    timestamps: dict = Field(
        default_factory=lambda: {
            "received": datetime.now().isoformat(),
            "analyzed": datetime.now().isoformat()
        },
        description="Processing timestamps"
    )

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return self.model_dump()


class CVPrecheckResult(BaseModel):
    """Result from OpenCV preprocessing stage."""
    
    cv_score: float = Field(ge=0.0, le=1.0, description="CV-based damage likelihood score")
    edge_density: float = Field(description="Edge detection metric")
    texture_variance: float = Field(description="Texture analysis metric") 
    contour_irregularity: float = Field(description="Contour analysis metric")
    processing_time_ms: float = Field(description="Processing time in milliseconds")


class LLMAnalysisResult(BaseModel):
    """Result from Vision LLM analysis."""
    
    classification: Literal["no_damage", "minor_damage", "severe_damage", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=300)
    recommendation: Literal["ship_as_is", "repackage_and_ship", "hold_for_review", "scrap"]
    damage_type: Literal["structural", "spot", "water", "none", "mixed"] = Field(
        default="none", description="Type of damage detected"
    )
    identified_content: List[str] = Field(
        default_factory=list, description="Identified package content from symbols/text"
    )
    processing_time_ms: float = Field(description="LLM processing time")


class FallbackModelResult(BaseModel):
    """Result from fallback ML model."""
    
    classification: Literal["no_damage", "minor_damage", "severe_damage", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0)
    raw_predictions: dict = Field(description="Raw model outputs")
    processing_time_ms: float = Field(description="Model inference time")


class MarkingKnowledge(BaseModel):
    """Knowledge base entry for shipping markings."""
    
    marking_text: str = Field(description="The detected text/marking")
    category: Literal["handling", "fragile", "orientation", "hazmat", "shipping", "content", "other"] = Field(
        description="Category of the marking"
    )
    definition: str = Field(description="What the marking means")
    importance: Literal["low", "medium", "high", "critical"] = Field(
        description="How important this marking is for shipping decisions"
    )
    recommendations: List[str] = Field(
        default_factory=list, description="Handling recommendations based on this marking"
    )
    common_variations: List[str] = Field(
        default_factory=list, description="Common text variations of this marking"
    )
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    validated: bool = Field(default=False, description="Whether definition has been validated")


class OCRResult(BaseModel):
    """Result from OCR text detection."""
    
    detected_text: List[str] = Field(description="All text detected in image")
    confidence_scores: List[float] = Field(description="Confidence for each detected text")
    bounding_boxes: List[dict] = Field(description="Bounding box coordinates for each text")
    processing_time_ms: float = Field(description="OCR processing time")