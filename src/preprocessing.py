"""
Document Image Preprocessing
Author: Jude Ogene
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path


class DocumentPreprocessor:
    """Preprocessing pipeline for document images."""
    
    def __init__(
        self,
        target_dpi: int = 300,
        denoise: bool = True,
        deskew: bool = True,
        remove_borders: bool = True,
        enhance_contrast: bool = True
    ):
        """
        Initialize preprocessor.
        
        Args:
            target_dpi: Target resolution
            denoise: Apply denoising
            deskew: Correct rotation
            remove_borders: Remove page borders
            enhance_contrast: Enhance image contrast
        """
        self.target_dpi = target_dpi
        self.denoise = denoise
        self.deskew = deskew
        self.remove_borders = remove_borders
        self.enhance_contrast = enhance_contrast
    
    def process(
        self,
        image: np.ndarray,
        return_steps: bool = False
    ) -> np.ndarray:
        """
        Apply full preprocessing pipeline.
        
        Args:
            image: Input image (BGR)
            return_steps: Return intermediate steps
            
        Returns:
            Preprocessed image
        """
        steps = {'original': image.copy()}
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        steps['grayscale'] = gray.copy()
        
        # Denoise
        if self.denoise:
            gray = self._denoise(gray)
            steps['denoised'] = gray.copy()
        
        # Deskew
        if self.deskew:
            gray = self._deskew(gray)
            steps['deskewed'] = gray.copy()
        
        # Remove borders
        if self.remove_borders:
            gray = self._remove_borders(gray)
            steps['borders_removed'] = gray.copy()
        
        # Enhance contrast
        if self.enhance_contrast:
            gray = self._enhance_contrast(gray)
            steps['enhanced'] = gray.copy()
        
        if return_steps:
            return gray, steps
        return gray
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply denoising."""
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct image rotation."""
        angle = self._detect_skew_angle(image)
        
        if abs(angle) < 0.5:  # Skip if nearly straight
            return image
        
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return rotated
    
    def _detect_skew_angle(self, image: np.ndarray) -> float:
        """Detect skew angle using Hough transform."""
        # Edge detection
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        
        # Hough lines
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, 100,
            minLineLength=100, maxLineGap=10
        )
        
        if lines is None:
            return 0.0
        
        # Calculate angles
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            # Only consider near-horizontal lines
            if abs(angle) < 45:
                angles.append(angle)
        
        if not angles:
            return 0.0
        
        return np.median(angles)
    
    def _remove_borders(self, image: np.ndarray) -> np.ndarray:
        """Remove dark borders from scanned documents."""
        # Find contours
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
        
        # Find largest contour (document region)
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        
        # Add small padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        return image[y:y+h, x:x+w]
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    @staticmethod
    def binarize(
        image: np.ndarray,
        method: str = 'adaptive',
        block_size: int = 11,
        c: int = 2
    ) -> np.ndarray:
        """
        Binarize image.
        
        Args:
            image: Grayscale image
            method: 'adaptive', 'otsu', or 'sauvola'
            block_size: Block size for adaptive methods
            c: Constant subtracted from mean
            
        Returns:
            Binary image
        """
        if method == 'adaptive':
            return cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block_size, c
            )
        elif method == 'otsu':
            _, binary = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            return binary
        elif method == 'sauvola':
            return DocumentPreprocessor._sauvola_threshold(image)
        else:
            raise ValueError(f"Unknown binarization method: {method}")
    
    @staticmethod
    def _sauvola_threshold(
        image: np.ndarray,
        window_size: int = 25,
        k: float = 0.5,
        r: int = 128
    ) -> np.ndarray:
        """Sauvola binarization for document images."""
        mean = cv2.blur(image.astype(float), (window_size, window_size))
        mean_sq = cv2.blur(image.astype(float) ** 2, (window_size, window_size))
        std = np.sqrt(mean_sq - mean ** 2)
        
        threshold = mean * (1 + k * (std / r - 1))
        binary = (image > threshold).astype(np.uint8) * 255
        
        return binary


class PerspectiveCorrector:
    """Correct perspective distortion in document images."""
    
    @staticmethod
    def detect_document_corners(
        image: np.ndarray,
        approx_poly_epsilon: float = 0.02
    ) -> Optional[np.ndarray]:
        """
        Detect document corners for perspective correction.
        
        Args:
            image: Input image
            approx_poly_epsilon: Approximation accuracy
            
        Returns:
            4 corner points or None if not detected
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Blur and edge detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 75, 200)
        
        # Find contours
        contours, _ = cv2.findContours(
            edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, approx_poly_epsilon * peri, True)
            
            if len(approx) == 4:
                return approx.reshape(4, 2)
        
        return None
    
    @staticmethod
    def correct_perspective(
        image: np.ndarray,
        corners: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Apply perspective correction.
        
        Args:
            image: Input image
            corners: 4 corner points
            output_size: Output (width, height), auto if None
            
        Returns:
            Perspective-corrected image
        """
        # Order points: top-left, top-right, bottom-right, bottom-left
        corners = PerspectiveCorrector._order_points(corners)
        
        # Calculate output dimensions
        if output_size is None:
            width = int(max(
                np.linalg.norm(corners[0] - corners[1]),
                np.linalg.norm(corners[2] - corners[3])
            ))
            height = int(max(
                np.linalg.norm(corners[0] - corners[3]),
                np.linalg.norm(corners[1] - corners[2])
            ))
        else:
            width, height = output_size
        
        dst = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        warped = cv2.warpPerspective(image, M, (width, height))
        
        return warped
    
    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Order points: top-left, top-right, bottom-right, bottom-left."""
        rect = np.zeros((4, 2), dtype=np.float32)
        
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # Top-left
        rect[2] = pts[np.argmax(s)]  # Bottom-right
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # Top-right
        rect[3] = pts[np.argmax(diff)]  # Bottom-left
        
        return rect


class TextLineDetector:
    """Detect text lines in documents."""
    
    @staticmethod
    def detect_lines(
        image: np.ndarray,
        min_width: int = 50,
        min_height: int = 10,
        max_height: int = 100
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detect text line bounding boxes.
        
        Args:
            image: Grayscale image
            min_width: Minimum line width
            min_height: Minimum line height
            max_height: Maximum line height
            
        Returns:
            List of (x, y, w, h) bounding boxes
        """
        # Binarize
        _, binary = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        
        # Horizontal dilation to connect characters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        lines = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            if w >= min_width and min_height <= h <= max_height:
                lines.append((x, y, w, h))
        
        # Sort by vertical position
        lines.sort(key=lambda l: l[1])
        
        return lines
    
    @staticmethod
    def extract_lines(
        image: np.ndarray,
        lines: List[Tuple[int, int, int, int]],
        padding: int = 5
    ) -> List[np.ndarray]:
        """
        Extract line images.
        
        Args:
            image: Source image
            lines: Line bounding boxes
            padding: Padding around each line
            
        Returns:
            List of line images
        """
        h, w = image.shape[:2]
        line_images = []
        
        for x, y, lw, lh in lines:
            # Add padding
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + lw + padding)
            y2 = min(h, y + lh + padding)
            
            line_img = image[y1:y2, x1:x2]
            line_images.append(line_img)
        
        return line_images


if __name__ == '__main__':
    # Example usage
    preprocessor = DocumentPreprocessor()
    
    image = cv2.imread('document.jpg')
    processed = preprocessor.process(image)
    
    cv2.imwrite('processed.jpg', processed)
    print("Document preprocessed successfully!")
