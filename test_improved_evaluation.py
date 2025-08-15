#!/usr/bin/env python3
"""
Test script for improved evaluation system.
Tests the enhanced prompts and evaluation logic.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from agent.router import PackageTriageRouter

def test_single_image_evaluation():
    """Test evaluation on a single image."""
    print("🧪 Testing Improved Package Damage Evaluation")
    print("=" * 60)
    
    # Initialize router with API key
    router = PackageTriageRouter()
    
    # Test with a specific image
    test_image = "data/images/1.jpg"
    
    print(f"📸 Analyzing: {test_image}")
    result = router.triage_image(test_image)
    
    print(f"\n📊 Results:")
    print(f"  🆔 Image ID: {result.image_id}")
    print(f"  🎯 Classification: {result.classification}")
    print(f"  📈 Confidence: {result.confidence:.1%}")
    print(f"  💡 Recommendation: {result.recommendation}")
    print(f"  🔄 Fallback Used: {result.fallback_model_used}")
    print(f"  📊 Model Signals: {result.model_signals}")
    print(f"  📝 Rationale: {result.rationale}")
    
    # Test Q&A
    print(f"\n❓ Q&A Test:")
    question = "Can this package be shipped?"
    answer = router.answer_question(result, question)
    print(f"  Q: {question}")
    print(f"  A: {answer}")

if __name__ == "__main__":
    test_single_image_evaluation()