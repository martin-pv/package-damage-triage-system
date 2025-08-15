"""
Knowledge base for shipping package markings and their definitions.
Stores and manages understanding of package markings, labels, and symbols.
"""
import json
import os
from typing import List, Optional, Dict, Any
from datetime import datetime
from .schema import MarkingKnowledge

class MarkingKnowledgeBase:
    """Knowledge base for package marking definitions and interpretations."""
    
    def __init__(self, kb_file: str = "markings_kb.json"):
        self.kb_file = kb_file
        self.markings: Dict[str, MarkingKnowledge] = {}
        self._load_knowledge_base()
        self._populate_default_markings()
    
    def _load_knowledge_base(self):
        """Load existing knowledge base from file."""
        if os.path.exists(self.kb_file):
            try:
                with open(self.kb_file, 'r') as f:
                    data = json.load(f)
                
                for key, marking_data in data.items():
                    self.markings[key] = MarkingKnowledge(**marking_data)
                print(f"Loaded {len(self.markings)} markings from knowledge base")
            except Exception as e:
                print(f"Error loading knowledge base: {e}")
    
    def _save_knowledge_base(self):
        """Save knowledge base to file."""
        try:
            data = {}
            for key, marking in self.markings.items():
                data[key] = marking.model_dump()
            
            with open(self.kb_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving knowledge base: {e}")
    
    def _populate_default_markings(self):
        """Populate knowledge base with common shipping markings."""
        if self.markings:
            return  # Skip if already populated
        
        default_markings = [
            # Fragile/Handling Markings
            {
                "marking_text": "FRAGILE",
                "category": "fragile",
                "definition": "Package contains breakable items requiring careful handling",
                "importance": "high",
                "recommendations": ["Handle with extreme care", "Use additional padding", "Avoid stacking heavy items on top"],
                "common_variations": ["fragile", "breakable", "handle with care", "delicate"]
            },
            {
                "marking_text": "THIS SIDE UP",
                "category": "orientation", 
                "definition": "Package must be kept in specified orientation during transport",
                "importance": "high",
                "recommendations": ["Maintain proper orientation", "Do not flip or rotate", "Stack accordingly"],
                "common_variations": ["this way up", "top", "up", "keep upright"]
            },
            {
                "marking_text": "GLASS",
                "category": "fragile",
                "definition": "Package contains glass items requiring special handling",
                "importance": "critical",
                "recommendations": ["Extra cushioning required", "No rough handling", "Priority fragile handling"],
                "common_variations": ["glass", "glassware", "mirror", "crystal"]
            },
            
            # Hazmat/Safety Markings
            {
                "marking_text": "HAZARDOUS MATERIAL",
                "category": "hazmat",
                "definition": "Package contains hazardous substances requiring special handling protocols",
                "importance": "critical",
                "recommendations": ["Follow hazmat procedures", "Special vehicle required", "Trained handler only"],
                "common_variations": ["hazmat", "dangerous goods", "hazardous", "toxic", "flammable"]
            },
            {
                "marking_text": "FLAMMABLE",
                "category": "hazmat",
                "definition": "Contents are flammable and pose fire risk",
                "importance": "critical", 
                "recommendations": ["Keep away from heat sources", "No smoking zone", "Proper ventilation"],
                "common_variations": ["flammable", "inflammable", "combustible", "fire hazard"]
            },
            
            # Shipping Priority/Service
            {
                "marking_text": "PRIORITY",
                "category": "shipping",
                "definition": "High-priority shipment requiring expedited handling",
                "importance": "medium",
                "recommendations": ["Process first", "Faster delivery required", "Track closely"],
                "common_variations": ["priority", "rush", "urgent", "express", "expedite"]
            },
            {
                "marking_text": "OVERNIGHT",
                "category": "shipping",
                "definition": "Package requires next-day delivery",
                "importance": "high",
                "recommendations": ["Next-day delivery mandatory", "Priority processing", "Time-sensitive"],
                "common_variations": ["overnight", "next day", "1-day", "express overnight"]
            },
            
            # Environmental/Storage
            {
                "marking_text": "KEEP DRY", 
                "category": "handling",
                "definition": "Package contents are moisture-sensitive",
                "importance": "high",
                "recommendations": ["Protect from moisture", "Dry storage required", "Waterproof handling"],
                "common_variations": ["keep dry", "moisture sensitive", "do not wet", "protect from rain"]
            },
            {
                "marking_text": "PERISHABLE",
                "category": "handling",
                "definition": "Contents have limited shelf life and may spoil",
                "importance": "high", 
                "recommendations": ["Temperature control", "Fast processing", "Check expiration"],
                "common_variations": ["perishable", "expires", "refrigerate", "fresh", "food"]
            },
            
            # Delivery Requirements
            {
                "marking_text": "SIGNATURE REQUIRED",
                "category": "shipping",
                "definition": "Delivery requires recipient signature confirmation",
                "importance": "medium",
                "recommendations": ["Obtain signature", "ID verification", "No safe drop"],
                "common_variations": ["signature required", "adult signature", "delivery confirmation"]
            },
            
            # Content Type Indicators
            {
                "marking_text": "ELECTRONICS",
                "category": "content",
                "definition": "Package contains electronic devices",
                "importance": "medium",
                "recommendations": ["Handle with care", "Avoid magnetic fields", "Temperature control"],
                "common_variations": ["electronics", "electronic device", "computer", "phone"]
            },
            {
                "marking_text": "BOOKS",
                "category": "content", 
                "definition": "Package contains books or printed materials",
                "importance": "low",
                "recommendations": ["Standard handling", "Keep dry", "Moderate weight"],
                "common_variations": ["books", "printed matter", "documents", "media mail"]
            },
            {
                "marking_text": "LIQUID",
                "category": "content",
                "definition": "Package contains liquid contents",
                "importance": "high",
                "recommendations": ["Keep upright", "Leak-proof packaging", "Careful handling"],
                "common_variations": ["liquid", "fluid", "beverage", "contains liquid"]
            }
        ]
        
        for marking_data in default_markings:
            marking = MarkingKnowledge(**marking_data, validated=True)
            key = marking.marking_text.lower().replace(" ", "_")
            self.markings[key] = marking
        
        self._save_knowledge_base()
        print(f"Populated knowledge base with {len(default_markings)} default markings")
    
    def lookup_marking(self, text: str) -> Optional[MarkingKnowledge]:
        """
        Look up a marking in the knowledge base.
        
        Args:
            text: The detected text to look up
            
        Returns:
            MarkingKnowledge if found, None otherwise
        """
        text_lower = text.lower()
        
        # Direct lookup
        key = text_lower.replace(" ", "_")
        if key in self.markings:
            return self.markings[key]
        
        # Search for partial matches in variations
        for marking in self.markings.values():
            for variation in marking.common_variations:
                if variation.lower() in text_lower or text_lower in variation.lower():
                    return marking
        
        return None
    
    def find_markings(self, detected_texts: List[str]) -> List[Dict[str, Any]]:
        """
        Find all known markings in a list of detected texts.
        
        Args:
            detected_texts: List of OCR-detected text
            
        Returns:
            List of dictionaries with marking info and definitions
        """
        found_markings = []
        
        for text in detected_texts:
            marking = self.lookup_marking(text)
            if marking:
                found_markings.append({
                    "detected_text": text,
                    "marking": marking.marking_text,
                    "category": marking.category,
                    "definition": marking.definition,
                    "importance": marking.importance,
                    "recommendations": marking.recommendations
                })
        
        return found_markings
    
    def add_new_marking(self, text: str, category: str, definition: str, 
                       importance: str = "medium", recommendations: List[str] = None,
                       variations: List[str] = None) -> MarkingKnowledge:
        """
        Add a new marking to the knowledge base.
        
        Args:
            text: The marking text
            category: Category of the marking
            definition: Definition/meaning of the marking
            importance: Importance level
            recommendations: List of handling recommendations
            variations: Common text variations
            
        Returns:
            The created MarkingKnowledge object
        """
        if recommendations is None:
            recommendations = []
        if variations is None:
            variations = [text.lower()]
        
        marking = MarkingKnowledge(
            marking_text=text.upper(),
            category=category,
            definition=definition,
            importance=importance,
            recommendations=recommendations,
            common_variations=variations,
            validated=False  # New markings start unvalidated
        )
        
        key = text.lower().replace(" ", "_")
        self.markings[key] = marking
        self._save_knowledge_base()
        
        return marking
    
    def validate_marking(self, text: str) -> bool:
        """Mark a marking as validated."""
        key = text.lower().replace(" ", "_")
        if key in self.markings:
            self.markings[key].validated = True
            self._save_knowledge_base()
            return True
        return False
    
    def get_all_markings(self) -> List[MarkingKnowledge]:
        """Get all markings in the knowledge base."""
        return list(self.markings.values())
    
    def get_markings_by_category(self, category: str) -> List[MarkingKnowledge]:
        """Get all markings in a specific category."""
        return [m for m in self.markings.values() if m.category == category]
    
    def export_knowledge_base(self) -> Dict[str, Any]:
        """Export the entire knowledge base as a dictionary."""
        return {key: marking.model_dump() for key, marking in self.markings.items()}