"""
HuggingFace ViT-based fallback model for package damage classification.
Provides backup analysis when Vision LLM confidence is low.
"""
import time
import logging
from typing import Dict, Any
from PIL import Image
from .schema import FallbackModelResult

# Configure logging to reduce noise
logging.getLogger("transformers").setLevel(logging.ERROR)

try:
    import torch
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Warning: Transformers library not available. Fallback model disabled.")
    TRANSFORMERS_AVAILABLE = False
    torch = None
    pipeline = None


class FallbackViTAnalyzer:
    """HuggingFace ViT-based fallback damage classifier."""
    
    def __init__(self):
        self.pipeline = None
        self.model_name = None
        
        if TRANSFORMERS_AVAILABLE:
            self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the HuggingFace model pipeline with fallback options."""
        model_options = [
            "narinzar/damage-classifier-multi-task",  # Preferred specialized model
            "google/vit-base-patch16-224",           # General ViT model
            "microsoft/resnet-50"                    # ResNet fallback
        ]
        
        device = "cpu"  # Force CPU to avoid GPU issues
        
        for model_name in model_options:
            try:
                print(f"Attempting to load model: {model_name}")
                
                self.pipeline = pipeline(
                    task="image-classification", 
                    model=model_name,
                    device=device,  # Force CPU
                    torch_dtype=torch.float32
                )
                
                self.model_name = model_name
                print(f"✅ Successfully loaded model: {model_name}")
                print(f"Device set to use {device}")
                return
                
            except Exception as e:
                print(f"❌ Failed to load {model_name}: {e}")
                continue
        
        print("⚠️ All model loading attempts failed. Fallback analysis will return neutral results.")
    
    def analyze_image(self, image_path: str) -> FallbackModelResult:
        """
        Analyze package image using HuggingFace ViT model.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            FallbackModelResult with classification and confidence
        """
        start_time = time.time()
        
        if not self.pipeline:
            processing_time = (time.time() - start_time) * 1000
            return FallbackModelResult(
                classification="uncertain",
                confidence=0.33,
                raw_predictions={"error": "Model not available"},
                processing_time_ms=processing_time
            )
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            
            # Run inference
            predictions = self.pipeline(image)
            
            # Process predictions
            classification, confidence = self._process_predictions(predictions)
            
            processing_time = (time.time() - start_time) * 1000
            
            return FallbackModelResult(
                classification=classification,
                confidence=confidence,
                raw_predictions=self._format_predictions(predictions),
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            return FallbackModelResult(
                classification="uncertain",
                confidence=0.25,
                raw_predictions={"error": str(e)},
                processing_time_ms=processing_time
            )
    
    def _process_predictions(self, predictions) -> tuple:
        """Process model predictions into damage classification."""
        if not predictions:
            return "uncertain", 0.33
        
        # Sort predictions by confidence
        sorted_preds = sorted(predictions, key=lambda x: x.get('score', 0), reverse=True)
        top_pred = sorted_preds[0]
        
        # Map model labels to our damage categories
        label = top_pred.get('label', '').lower()
        confidence = float(top_pred.get('score', 0.33))
        
        classification = self._map_label_to_classification(label)
        
        return classification, confidence
    
    def _map_label_to_classification(self, label: str) -> str:
        """Map model output labels to our classification categories."""
        label = label.lower().strip()
        
        # Damage-related mappings
        if any(term in label for term in ['no_damage', 'intact', 'good', 'normal', 'pristine']):
            return "no_damage"
        elif any(term in label for term in ['minor', 'slight', 'small', 'light']):
            return "minor_damage" 
        elif any(term in label for term in ['severe', 'major', 'heavy', 'significant', 'critical']):
            return "severe_damage"
        elif any(term in label for term in ['damage', 'torn', 'broken', 'crushed']):
            return "minor_damage"  # Default damaged items to minor unless specified as severe
        else:
            # For generic models (like ViT-base), try to infer from common ImageNet classes
            if any(term in label for term in ['box', 'container', 'package', 'carton']):
                # If it confidently identifies as a box/package, likely no major damage
                return "no_damage"
            else:
                return "uncertain"
    
    def _format_predictions(self, predictions) -> Dict[str, Any]:
        """Format raw predictions for storage."""
        if not predictions:
            return {"error": "No predictions"}
        
        formatted = {}
        for i, pred in enumerate(predictions[:3]):  # Top 3 predictions
            formatted[f"prediction_{i+1}"] = {
                "label": pred.get('label', 'unknown'),
                "score": float(pred.get('score', 0.0))
            }
        
        return formatted