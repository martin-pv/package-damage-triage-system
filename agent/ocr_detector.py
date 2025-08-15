"""
OCR-based text detection for package markings and labels.
Detects and extracts text from shipping packages for marking analysis.
"""
import os
import time
from typing import List, Tuple
from PIL import Image
import cv2
import numpy as np
from .schema import OCRResult

try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    print("Warning: pytesseract not available. OCR functionality disabled.")
    OCR_AVAILABLE = False
    pytesseract = None


class OCRDetector:
    """Text detection and extraction from package images."""
    
    def __init__(self):
        self.confidence_threshold = 30  # Minimum confidence for text detection
        
    def detect_text(self, image_path: str) -> OCRResult:
        """
        Detect and extract text from package image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            OCRResult with detected text and metadata
        """
        start_time = time.time()
        
        if not OCR_AVAILABLE:
            processing_time = (time.time() - start_time) * 1000
            return OCRResult(
                detected_text=["OCR not available"],
                confidence_scores=[0.0],
                bounding_boxes=[{"error": "pytesseract not installed"}],
                processing_time_ms=processing_time
            )
        
        try:
            # Load and preprocess image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Preprocess for better OCR
            processed_image = self._preprocess_for_ocr(image)
            
            # Convert to PIL Image for pytesseract
            pil_image = Image.fromarray(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB))
            
            # Extract text with bounding boxes and confidence
            ocr_data = pytesseract.image_to_data(
                pil_image, 
                output_type=pytesseract.Output.DICT,
                config='--oem 3 --psm 6'  # Use LSTM OCR and assume uniform text block
            )
            
            # Filter and process results
            detected_text, confidence_scores, bounding_boxes = self._process_ocr_results(ocr_data)
            
            processing_time = (time.time() - start_time) * 1000
            
            return OCRResult(
                detected_text=detected_text,
                confidence_scores=confidence_scores,
                bounding_boxes=bounding_boxes,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            return OCRResult(
                detected_text=[f"OCR failed: {str(e)[:50]}"],
                confidence_scores=[0.0],
                bounding_boxes=[{"error": str(e)}],
                processing_time_ms=processing_time
            )
    
    def _preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image to improve OCR accuracy."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Apply Gaussian blur to reduce noise
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Convert back to BGR for consistency
        processed = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        
        return processed
    
    def _process_ocr_results(self, ocr_data: dict) -> Tuple[List[str], List[float], List[dict]]:
        """Process raw OCR data into filtered results."""
        detected_text = []
        confidence_scores = []
        bounding_boxes = []
        
        n_boxes = len(ocr_data['text'])
        
        for i in range(n_boxes):
            # Get confidence score
            conf = int(ocr_data['conf'][i])
            
            # Skip low-confidence detections
            if conf < self.confidence_threshold:
                continue
            
            # Get text and clean it
            text = ocr_data['text'][i].strip()
            
            # Skip empty or very short text
            if len(text) < 2:
                continue
            
            # Skip pure numeric strings that are too short (likely noise)
            if text.isdigit() and len(text) < 3:
                continue
            
            # Add to results
            detected_text.append(text)
            confidence_scores.append(float(conf) / 100.0)  # Convert to 0-1 range
            
            # Create bounding box
            bounding_box = {
                'left': int(ocr_data['left'][i]),
                'top': int(ocr_data['top'][i]),
                'width': int(ocr_data['width'][i]),
                'height': int(ocr_data['height'][i]),
                'right': int(ocr_data['left'][i]) + int(ocr_data['width'][i]),
                'bottom': int(ocr_data['top'][i]) + int(ocr_data['height'][i])
            }
            bounding_boxes.append(bounding_box)
        
        # If no text detected, return placeholder
        if not detected_text:
            detected_text = ["No readable text detected"]
            confidence_scores = [0.0]
            bounding_boxes = [{"error": "no_text_found"}]
        
        return detected_text, confidence_scores, bounding_boxes
    
    def extract_shipping_markings(self, detected_text: List[str]) -> List[str]:
        """
        Extract likely shipping markings from detected text.
        
        Args:
            detected_text: List of all detected text
            
        Returns:
            List of text that appears to be shipping markings
        """
        shipping_terms = [
            # Fragile/Handling
            'fragile', 'handle with care', 'this side up', 'do not drop',
            'glass', 'breakable', 'delicate',
            
            # Orientation
            'this way up', 'top', 'bottom', 'up', 'down',
            
            # Hazmat/Safety
            'hazardous', 'flammable', 'corrosive', 'toxic', 'danger',
            'caution', 'warning', 'poison',
            
            # Shipping/Handling
            'priority', 'express', 'overnight', 'next day', '2-day',
            'rush', 'urgent', 'expedite',
            'signature required', 'adult signature', 'delivery confirmation',
            
            # Storage/Temperature
            'keep dry', 'moisture sensitive', 'temperature sensitive',
            'refrigerate', 'freeze', 'room temperature',
            
            # Content indicators
            'books', 'documents', 'electronics', 'clothing', 'food',
            'liquid', 'powder', 'perishable'
        ]
        
        markings = []
        
        for text in detected_text:
            text_lower = text.lower()
            
            # Check for exact matches or partial matches
            for term in shipping_terms:
                if term in text_lower or any(word in text_lower for word in term.split()):
                    markings.append(text)
                    break
        
        return markings
    
    def crop_and_save_markings(self, image_path: str, ocr_result: OCRResult, image_id: str) -> List[str]:
        """
        Crop and save detected text markings to separate files.
        
        Args:
            image_path: Original image path
            ocr_result: OCR detection result with bounding boxes
            image_id: Identifier for the image
            
        Returns:
            List of saved crop file paths
        """
        if not OCR_AVAILABLE or not ocr_result.detected_text:
            return []
        
        try:
            # Load original image
            image = cv2.imread(image_path)
            if image is None:
                return []
            
            # Create markings directory
            markings_dir = "data/images/markings"
            os.makedirs(markings_dir, exist_ok=True)
            
            saved_crops = []
            
            for i, (text, bbox) in enumerate(zip(ocr_result.detected_text, ocr_result.bounding_boxes)):
                if isinstance(bbox, dict) and 'left' in bbox:
                    # Extract bounding box coordinates with padding
                    padding = 10
                    left = max(0, bbox['left'] - padding)
                    top = max(0, bbox['top'] - padding)
                    right = min(image.shape[1], bbox['right'] + padding)
                    bottom = min(image.shape[0], bbox['bottom'] + padding)
                    
                    # Crop the region
                    cropped = image[top:bottom, left:right]
                    
                    if cropped.size > 0:
                        # Create filename
                        clean_text = ''.join(c for c in text if c.isalnum() or c in ' -_').strip()
                        crop_filename = f"{image_id}_marking_{i}_{clean_text[:20]}.jpg"
                        crop_path = os.path.join(markings_dir, crop_filename)
                        
                        # Save cropped image
                        cv2.imwrite(crop_path, cropped)
                        saved_crops.append(crop_path)
            
            return saved_crops
            
        except Exception as e:
            print(f"Error cropping markings: {e}")
            return []
    
    def detect_and_crop_damage_areas(self, image_path: str, damage_type: str, image_id: str) -> List[str]:
        """
        Detect and crop damage areas based on damage type.
        
        Args:
            image_path: Original image path
            damage_type: Type of damage (dents, liquid, tears)
            image_id: Identifier for the image
            
        Returns:
            List of saved damage crop file paths
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return []
            
            # Create damage-specific directory
            damage_dir = f"data/images/{damage_type}"
            os.makedirs(damage_dir, exist_ok=True)
            
            saved_crops = []
            
            if damage_type == "dents":
                crops = self._detect_dents(image)
            elif damage_type == "liquid":
                crops = self._detect_liquid_damage(image)
            elif damage_type == "tears":
                crops = self._detect_tears(image)
            else:
                return []
            
            # Save detected areas
            for i, crop in enumerate(crops):
                if crop.size > 0:
                    crop_filename = f"{image_id}_{damage_type}_{i}.jpg"
                    crop_path = os.path.join(damage_dir, crop_filename)
                    cv2.imwrite(crop_path, crop)
                    saved_crops.append(crop_path)
            
            return saved_crops
            
        except Exception as e:
            print(f"Error detecting {damage_type}: {e}")
            return []
    
    def _detect_dents(self, image: np.ndarray) -> List[np.ndarray]:
        """Detect dented areas using edge detection and contours."""
        crops = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and aspect ratio (potential dents)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 100 < area < 5000:  # Filter by area
                x, y, w, h = cv2.boundingRect(contour)
                
                # Add padding
                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    crops.append(crop)
        
        return crops[:5]  # Limit to 5 crops
    
    def _detect_liquid_damage(self, image: np.ndarray) -> List[np.ndarray]:
        """Detect liquid damage areas using color analysis."""
        crops = []
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Define range for dark/water stains (darker regions)
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 100])
        
        # Create mask for dark regions
        mask = cv2.inRange(hsv, lower_dark, upper_dark)
        
        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter and crop potential liquid damage areas
        for contour in contours:
            area = cv2.contourArea(contour)
            if 200 < area < 8000:  # Filter by area
                x, y, w, h = cv2.boundingRect(contour)
                
                # Add padding
                padding = 15
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    crops.append(crop)
        
        return crops[:5]  # Limit to 5 crops
    
    def _detect_tears(self, image: np.ndarray) -> List[np.ndarray]:
        """Detect tear/hole areas using edge and contour analysis."""
        crops = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply morphological gradient to detect edges/tears
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        
        # Threshold to get binary image
        _, binary = cv2.threshold(gradient, 50, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours for tear-like shapes (elongated or irregular)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 150 < area < 6000:  # Filter by area
                # Check aspect ratio for elongated shapes (tears)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = max(w, h) / min(w, h)
                
                if aspect_ratio > 1.5:  # Elongated shapes more likely to be tears
                    # Add padding
                    padding = 15
                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(image.shape[1], x + w + padding)
                    y2 = min(image.shape[0], y + h + padding)
                    
                    crop = image[y1:y2, x1:x2]
                    if crop.size > 0:
                        crops.append(crop)
        
        return crops[:5]  # Limit to 5 crops