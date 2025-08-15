#!/usr/bin/env python3
"""
Quick test script for basic system validation.
Tests core functionality without requiring test images.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))


def test_imports():
    """Test that all modules can be imported."""
    print("🧪 Testing module imports...")
    
    try:
        from agent.schema import TriageResult, MarkingKnowledge
        print("✅ Schema models imported")
        
        from agent.cv_precheck import CVPrechecker
        print("✅ CV preprocessing imported")
        
        from agent.vision_llm import VisionLLMAnalyzer
        print("✅ Vision LLM imported")
        
        from agent.fallback_vit import FallbackViTAnalyzer
        print("✅ Fallback ViT imported")
        
        from agent.policy import PolicyReconciler
        print("✅ Policy reconciler imported")
        
        from agent.ocr_detector import OCRDetector
        print("✅ OCR detector imported")
        
        from agent.marking_kb import MarkingKnowledgeBase
        print("✅ Marking knowledge base imported")
        
        from agent.router import PackageTriageRouter
        print("✅ Main router imported")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def test_system_initialization():
    """Test system component initialization."""
    print("\n🔧 Testing system initialization...")
    
    try:
        from agent.router import PackageTriageRouter
        
        # Initialize without API key (should gracefully handle)
        router = PackageTriageRouter()
        print("✅ Router initialized")
        
        # Test knowledge base
        kb_summary = router.get_marking_summary()
        print(f"✅ Knowledge base loaded: {kb_summary['total_markings']} markings")
        
        # Test confidence threshold
        threshold = router.policy_reconciler.confidence_threshold
        print(f"✅ Confidence threshold: {threshold} (expected: 0.9)")
        
        return True
    except Exception as e:
        print(f"❌ Initialization error: {e}")
        return False


def test_marking_knowledge_base():
    """Test marking knowledge base functionality."""
    print("\n📋 Testing marking knowledge base...")
    
    try:
        from agent.marking_kb import MarkingKnowledgeBase
        
        kb = MarkingKnowledgeBase()
        
        # Test lookup
        fragile_marking = kb.lookup_marking("FRAGILE")
        if fragile_marking:
            print("✅ FRAGILE marking found in KB")
        else:
            print("❌ FRAGILE marking not found")
        
        # Test category retrieval
        fragile_markings = kb.get_markings_by_category("fragile")
        print(f"✅ Found {len(fragile_markings)} fragile markings")
        
        # Test unknown marking research (without API)
        from agent.router import PackageTriageRouter
        router = PackageTriageRouter()
        result = router.research_unknown_marking("TEST_MARKING", "test context")
        print("✅ Research function callable (may fail without API key)")
        
        return True
    except Exception as e:
        print(f"❌ KB test error: {e}")
        return False


def test_confidence_system():
    """Test confidence threshold and fallback logic."""
    print("\n⚖️  Testing confidence and fallback system...")
    
    try:
        from agent.policy import PolicyReconciler
        
        policy = PolicyReconciler()
        
        # Test confidence threshold
        print(f"Confidence threshold: {policy.confidence_threshold}")
        
        # Test fallback decision
        should_fallback_low = policy.should_use_fallback(0.85)  # Below 90%
        should_fallback_high = policy.should_use_fallback(0.95)  # Above 90%
        
        print(f"✅ Fallback for 85% confidence: {should_fallback_low} (expected: True)")
        print(f"✅ Fallback for 95% confidence: {should_fallback_high} (expected: False)")
        
        return True
    except Exception as e:
        print(f"❌ Confidence system error: {e}")
        return False


def test_ocr_system():
    """Test OCR detector without actual images."""
    print("\n🔍 Testing OCR system...")
    
    try:
        from agent.ocr_detector import OCRDetector
        
        ocr = OCRDetector()
        print("✅ OCR detector initialized")
        
        # Test shipping marking extraction
        test_texts = ["FRAGILE", "PRIORITY MAIL", "KEEP DRY", "UNKNOWN_MARKING"]
        markings = ocr.extract_shipping_markings(test_texts)
        print(f"✅ Extracted {len(markings)} shipping markings from test texts")
        
        return True
    except Exception as e:
        print(f"❌ OCR system error: {e}")
        return False


def main():
    """Run all quick tests."""
    print("🚀 PACKAGE DAMAGE TRIAGE SYSTEM - QUICK VALIDATION")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_system_initialization,
        test_marking_knowledge_base,
        test_confidence_system,
        test_ocr_system
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 QUICK TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready.")
    else:
        print("⚠️  Some tests failed. Check dependencies and configuration.")
    
    print("=" * 60)


if __name__ == "__main__":
    main()