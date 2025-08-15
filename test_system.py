#!/usr/bin/env python3
"""
Test script for the Package Damage Triage System.
Tests all components and provides comprehensive analysis results.
"""
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from agent.router import PackageTriageRouter


def test_complete_system():
    """Test the complete triage system with all enhancements."""
    print("🧪 PACKAGE DAMAGE TRIAGE SYSTEM - COMPREHENSIVE TEST")
    print("=" * 70)
    
    # Initialize router
    print("Initializing system components...")
    router = PackageTriageRouter()
    
    print("✅ System initialized successfully!")
    print()
    
    # Test images (assuming they exist in data/images/)
    test_images = [
        'data/images/1.jpg',
        'data/images/5.jpg',
        'data/images/8.jpg',
        'data/images/9.jpg',
        'data/images/10.jpg'
    ]
    
    print("🔍 TESTING INDIVIDUAL IMAGES")
    print("-" * 40)
    
    results = []
    for img_path in test_images:
        if os.path.exists(img_path):
            print(f"\nAnalyzing {img_path}...")
            start_time = time.time()
            
            try:
                result = router.triage_image(img_path)
                processing_time = time.time() - start_time
                results.append(result)
                
                # Display results
                fallback_status = "🔄 FALLBACK" if result.fallback_model_used else "🧠 LLM-ONLY"
                print(f"  Status: {fallback_status}")
                print(f"  Classification: {result.classification}")
                print(f"  Confidence: {result.confidence:.3f}")
                print(f"  Recommendation: {result.recommendation}")
                print(f"  Processing time: {processing_time:.2f}s")
                
                # Show detected markings
                if hasattr(result, 'detected_markings') and result.detected_markings:
                    print(f"  📋 Markings: {', '.join(result.detected_markings)}")
                
                if hasattr(result, 'marking_definitions') and result.marking_definitions:
                    print(f"  📖 Definitions: {len(result.marking_definitions)} found")
                
                if result.fallback_model_used:
                    print(f"  Fallback: {result.fallback_classification} → {result.fallback_recommendation}")
                
                print(f"  Signals: {result.model_signals}")
                
            except Exception as e:
                print(f"  ❌ Error: {str(e)}")
        else:
            print(f"  ⚠️  Image not found: {img_path}")
    
    print("\n" + "=" * 70)
    print("📊 SYSTEM PERFORMANCE SUMMARY")
    print("-" * 40)
    
    if results:
        # Performance metrics
        total_results = len(results)
        fallback_used = sum(1 for r in results if r.fallback_model_used)
        avg_confidence = sum(r.confidence for r in results) / total_results
        
        print(f"Total images processed: {total_results}")
        print(f"LLM-only analyses: {total_results - fallback_used}")
        print(f"Fallback model used: {fallback_used}")
        print(f"Fallback usage rate: {fallback_used/total_results*100:.1f}%")
        print(f"Average confidence: {avg_confidence:.3f}")
        
        # Classification breakdown
        classifications = [r.classification for r in results]
        for class_type in ['no_damage', 'minor_damage', 'severe_damage', 'uncertain']:
            count = classifications.count(class_type)
            if count > 0:
                print(f"{class_type}: {count} ({count/total_results*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("📋 MARKING KNOWLEDGE BASE TEST")
    print("-" * 40)
    
    # Test marking knowledge base
    kb_summary = router.get_marking_summary()
    print(f"Total markings in knowledge base: {kb_summary['total_markings']}")
    print(f"Validated markings: {kb_summary['validated_count']}")
    print(f"Categories: {len(kb_summary['categories'])}")
    
    for category, markings in kb_summary['categories'].items():
        print(f"  {category.title()}: {len(markings)} markings")
    
    print("\n" + "=" * 70)
    print("🎯 SPECIFIC TESTS")
    print("-" * 40)
    
    # Test Image 5 specifically (should be minor_damage + repackage_and_ship)
    if os.path.exists('data/images/5.jpg'):
        print("\n🔍 Testing Image 5 (damaged box, contents not exposed):")
        result_5 = router.triage_image('data/images/5.jpg')
        expected_class = "minor_damage"
        expected_rec = "repackage_and_ship"
        
        class_match = "✅" if result_5.classification == expected_class else "❌"
        rec_match = "✅" if result_5.recommendation == expected_rec else "❌"
        
        print(f"  Expected: {expected_class} + {expected_rec}")
        print(f"  Actual: {result_5.classification} + {result_5.recommendation}")
        print(f"  Classification: {class_match} | Recommendation: {rec_match}")
        print(f"  Confidence: {result_5.confidence:.3f}")
        print(f"  Rationale: {result_5.rationale[:100]}...")
    
    # Test confidence threshold (90%)
    print(f"\n⚙️  Confidence threshold test:")
    print(f"  Current threshold: {router.policy_reconciler.confidence_threshold}")
    print(f"  Expected fallback trigger: < 90% confidence")
    
    if results:
        high_conf = sum(1 for r in results if r.confidence >= 0.9)
        low_conf = sum(1 for r in results if r.confidence < 0.9)
        print(f"  High confidence (≥90%): {high_conf}")
        print(f"  Low confidence (<90%): {low_conf}")
    
    print("\n" + "=" * 70)
    print("✅ COMPREHENSIVE SYSTEM TEST COMPLETE!")
    print("=" * 70)


def test_marking_research():
    """Test the marking research functionality."""
    print("\n🔬 TESTING MARKING RESEARCH")
    print("-" * 40)
    
    router = PackageTriageRouter()
    
    # Test research of unknown marking
    unknown_marking = "EXPEDITE"
    print(f"Researching unknown marking: '{unknown_marking}'")
    
    try:
        research_result = router.research_unknown_marking(unknown_marking, "Found on priority package")
        print("Research Result:")
        print(research_result)
    except Exception as e:
        print(f"Research failed: {e}")


if __name__ == "__main__":
    # Run comprehensive test
    test_complete_system()
    
    # Optionally test marking research
    print("\n" + "🔬" * 35)
    test_marking_research()