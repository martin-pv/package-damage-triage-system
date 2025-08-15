"""
OpenCV-based preprocessing for package damage detection.
Provides heuristic analysis of image features before LLM processing.
"""
import cv2
import numpy as np
from typing import Tuple
import time
from .schema import CVPrecheckResult


class CVPrechecker:
    """OpenCV-based damage likelihood analyzer."""
    
    def __init__(self):
        self.resize_width = 800  # Resize images for consistent processing
        
    def analyze_image(self, image_path: str) -> CVPrecheckResult:
        """
        Perform OpenCV-based preprocessing analysis.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            CVPrecheckResult with damage likelihood metrics
        """
        start_time = time.time()
        
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Resize for consistent processing
            height, width = img.shape[:2]
            if width > self.resize_width:
                ratio = self.resize_width / width
                new_height = int(height * ratio)
                img = cv2.resize(img, (self.resize_width, new_height))
            
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Calculate metrics
            edge_density = self._calculate_edge_density(gray)
            texture_variance = self._calculate_texture_variance(gray)
            contour_irregularity = self._calculate_contour_irregularity(gray)
            
            # Combine into damage likelihood score
            cv_score = self._calculate_damage_score(edge_density, texture_variance, contour_irregularity)
            
            processing_time = (time.time() - start_time) * 1000
            
            return CVPrecheckResult(
                cv_score=cv_score,
                edge_density=edge_density,
                texture_variance=texture_variance,
                contour_irregularity=contour_irregularity,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            # Return neutral scores on error
            return CVPrecheckResult(
                cv_score=0.5,
                edge_density=0.0,
                texture_variance=0.0,
                contour_irregularity=0.0,
                processing_time_ms=processing_time
            )
    
    def _calculate_edge_density(self, gray_img: np.ndarray) -> float:
        """Calculate edge density using Canny edge detection."""
        edges = cv2.Canny(gray_img, 50, 150)
        total_pixels = gray_img.shape[0] * gray_img.shape[1]
        edge_pixels = np.sum(edges > 0)
        return min(edge_pixels / total_pixels * 10, 1.0)  # Scale and cap at 1.0
    
    def _calculate_texture_variance(self, gray_img: np.ndarray) -> float:
        """Calculate texture variance using Laplacian."""
        laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
        variance = np.var(laplacian)
        return min(variance / 10000, 1.0)  # Normalize and cap
    
    def _calculate_contour_irregularity(self, gray_img: np.ndarray) -> float:
        """Calculate contour irregularity."""
        # Apply threshold and morphological operations
        _, thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0
        
        irregularity_sum = 0.0
        for contour in contours:
            if len(contour) > 10:  # Only consider substantial contours
                # Calculate hull-to-contour ratio as irregularity measure
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                contour_area = cv2.contourArea(contour)
                
                if hull_area > 0:
                    ratio = contour_area / hull_area
                    irregularity = 1.0 - ratio  # More irregular = lower ratio
                    irregularity_sum += irregularity
        
        return min(irregularity_sum / len(contours), 1.0)
    
    def _calculate_damage_score(self, edge_density: float, texture_variance: float, contour_irregularity: float) -> float:
        """Combine metrics into overall damage likelihood score."""
        # Weighted combination of features
        weights = {
            'edge_density': 0.4,      # High edge density may indicate tears/damage
            'texture_variance': 0.3,   # High variance may indicate surface damage
            'contour_irregularity': 0.3 # Irregular contours may indicate deformation
        }
        
        score = (
            edge_density * weights['edge_density'] +
            texture_variance * weights['texture_variance'] +
            contour_irregularity * weights['contour_irregularity']
        )
        
        return min(max(score, 0.0), 1.0)  # Ensure score is between 0 and 1