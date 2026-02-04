"""
Document OCR Extractor
Author: Jude Ogene
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, List, Dict, Optional, Tuple
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class DocumentExtractor:
    """Extract text from documents using deep learning OCR."""
    
    def __init__(
        self,
        backend: str = 'trocr',
        model_name: str = 'microsoft/trocr-base-printed',
        device: str = 'auto',
        language: str = 'en'
    ):
        """
        Initialize the document extractor.
        
        Args:
            backend: OCR backend ('trocr', 'easyocr', 'tesseract')
            model_name: Model identifier for TrOCR
            device: Compute device
            language: Language code
        """
        self.backend = backend
        self.device = self._get_device(device)
        self.language = language
        
        if backend == 'trocr':
            self._init_trocr(model_name)
        elif backend == 'easyocr':
            self._init_easyocr()
        elif backend == 'tesseract':
            self._init_tesseract()
        else:
            raise ValueError(f"Unknown backend: {backend}")
    
    def _get_device(self, device: str) -> str:
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device
    
    def _init_trocr(self, model_name: str):
        """Initialize TrOCR model."""
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
    
    def _init_easyocr(self):
        """Initialize EasyOCR."""
        import easyocr
        self.reader = easyocr.Reader([self.language], gpu=self.device == 'cuda')
    
    def _init_tesseract(self):
        """Initialize Tesseract."""
        import pytesseract
        self.pytesseract = pytesseract
    
    def extract(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_boxes: bool = False,
        confidence_threshold: float = 0.5
    ) -> Dict:
        """
        Extract text from image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            return_boxes: Return bounding boxes for detected text
            confidence_threshold: Minimum confidence for results
            
        Returns:
            Dictionary with extracted text and metadata
        """
        # Load and prepare image
        if isinstance(image, str):
            if image.lower().endswith('.pdf'):
                return self._extract_pdf(image, return_boxes, confidence_threshold)
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Route to appropriate backend
        if self.backend == 'trocr':
            return self._extract_trocr(image, return_boxes, confidence_threshold)
        elif self.backend == 'easyocr':
            return self._extract_easyocr(image, return_boxes, confidence_threshold)
        elif self.backend == 'tesseract':
            return self._extract_tesseract(image, return_boxes, confidence_threshold)
    
    def _extract_trocr(
        self,
        image: Image.Image,
        return_boxes: bool,
        confidence_threshold: float
    ) -> Dict:
        """Extract text using TrOCR."""
        # TrOCR works best with line-level images
        # For full documents, we need to segment into lines first
        
        pixel_values = self.processor(
            images=image, return_tensors='pt'
        ).pixel_values.to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(pixel_values, max_length=256)
        
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return {
            'text': text,
            'confidence': 1.0,  # TrOCR doesn't provide confidence scores directly
            'backend': 'trocr',
            'boxes': [] if not return_boxes else self._detect_text_lines(image)
        }
    
    def _extract_easyocr(
        self,
        image: Image.Image,
        return_boxes: bool,
        confidence_threshold: float
    ) -> Dict:
        """Extract text using EasyOCR."""
        img_array = np.array(image)
        results = self.reader.readtext(img_array)
        
        # Filter by confidence
        filtered = [(box, text, conf) for box, text, conf in results 
                   if conf >= confidence_threshold]
        
        # Combine text
        full_text = ' '.join([text for _, text, _ in filtered])
        avg_confidence = np.mean([conf for _, _, conf in filtered]) if filtered else 0
        
        boxes = []
        if return_boxes:
            for box, text, conf in filtered:
                boxes.append({
                    'text': text,
                    'confidence': conf,
                    'bbox': box
                })
        
        return {
            'text': full_text,
            'confidence': float(avg_confidence),
            'backend': 'easyocr',
            'boxes': boxes,
            'raw_results': filtered
        }
    
    def _extract_tesseract(
        self,
        image: Image.Image,
        return_boxes: bool,
        confidence_threshold: float
    ) -> Dict:
        """Extract text using Tesseract."""
        if return_boxes:
            data = self.pytesseract.image_to_data(
                image, output_type=self.pytesseract.Output.DICT
            )
            
            boxes = []
            texts = []
            
            for i, conf in enumerate(data['conf']):
                if conf >= confidence_threshold * 100:  # Tesseract uses 0-100
                    text = data['text'][i].strip()
                    if text:
                        texts.append(text)
                        boxes.append({
                            'text': text,
                            'confidence': conf / 100,
                            'bbox': [
                                data['left'][i],
                                data['top'][i],
                                data['width'][i],
                                data['height'][i]
                            ]
                        })
            
            return {
                'text': ' '.join(texts),
                'confidence': np.mean([b['confidence'] for b in boxes]) if boxes else 0,
                'backend': 'tesseract',
                'boxes': boxes
            }
        else:
            text = self.pytesseract.image_to_string(image)
            return {
                'text': text.strip(),
                'confidence': None,
                'backend': 'tesseract',
                'boxes': []
            }
    
    def _extract_pdf(
        self,
        pdf_path: str,
        return_boxes: bool,
        confidence_threshold: float
    ) -> Dict:
        """Extract text from PDF."""
        import fitz  # PyMuPDF
        
        doc = fitz.open(pdf_path)
        all_text = []
        all_boxes = []
        
        for page_num, page in enumerate(doc):
            # Render page to image
            pix = page.get_pixmap(dpi=300)
            img = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            
            result = self.extract(img, return_boxes, confidence_threshold)
            all_text.append(result['text'])
            
            if return_boxes:
                for box in result['boxes']:
                    box['page'] = page_num
                    all_boxes.append(box)
        
        doc.close()
        
        return {
            'text': '\n\n'.join(all_text),
            'pages': len(doc),
            'backend': self.backend,
            'boxes': all_boxes
        }
    
    def _detect_text_lines(self, image: Image.Image) -> List[Dict]:
        """Detect text line regions for TrOCR processing."""
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 20 and h > 10:  # Filter small noise
                boxes.append({
                    'bbox': [x, y, w, h],
                    'text': None  # Would need to process each region
                })
        
        return boxes
    
    def batch_extract(
        self,
        images: List[str],
        return_boxes: bool = False,
        confidence_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Extract text from multiple images.
        
        Args:
            images: List of image paths
            return_boxes: Return bounding boxes
            confidence_threshold: Minimum confidence
            
        Returns:
            List of extraction results
        """
        results = []
        for img_path in images:
            try:
                result = self.extract(img_path, return_boxes, confidence_threshold)
                result['source'] = img_path
                result['success'] = True
            except Exception as e:
                result = {
                    'source': img_path,
                    'success': False,
                    'error': str(e)
                }
            results.append(result)
        
        return results
    
    def extract_lines(
        self,
        image: Union[str, np.ndarray, Image.Image]
    ) -> List[str]:
        """
        Extract text as list of lines.
        
        Args:
            image: Input image
            
        Returns:
            List of text lines
        """
        result = self.extract(image)
        return [line.strip() for line in result['text'].split('\n') if line.strip()]


class TextBlockDetector:
    """Detect text blocks/regions in documents."""
    
    @staticmethod
    def detect_blocks(
        image: np.ndarray,
        min_area: int = 1000,
        merge_distance: int = 20
    ) -> List[Dict]:
        """
        Detect text block regions.
        
        Args:
            image: Input image (BGR or grayscale)
            min_area: Minimum block area
            merge_distance: Distance to merge nearby blocks
            
        Returns:
            List of block dictionaries
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Dilate to connect text
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (merge_distance, merge_distance // 2))
        dilated = cv2.dilate(binary, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        blocks = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                blocks.append({
                    'bbox': [x, y, w, h],
                    'area': area,
                    'aspect_ratio': w / h if h > 0 else 0
                })
        
        # Sort by position (top to bottom, left to right)
        blocks.sort(key=lambda b: (b['bbox'][1], b['bbox'][0]))
        
        return blocks


if __name__ == '__main__':
    # Example usage
    extractor = DocumentExtractor(backend='trocr')
    
    result = extractor.extract('document.jpg')
    print(f"Extracted text:\n{result['text']}")
    print(f"Confidence: {result['confidence']}")
