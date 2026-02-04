# OCR Document Extractor

Intelligent document text extraction using deep learning OCR models (TrOCR, EasyOCR) with OpenCV preprocessing.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- 📄 Document text extraction with high accuracy
- 🔍 Multiple OCR backends (TrOCR, EasyOCR, Tesseract)
- 🖼️ Advanced image preprocessing pipeline
- 📐 Automatic document alignment and deskewing
- 🧾 Receipt and invoice parsing
- 📊 Structured data extraction (tables, forms)
- 🌍 Multi-language support

## Installation

```bash
git clone https://github.com/jay-ogene/ocr-document-extractor.git
cd ocr-document-extractor
pip install -r requirements.txt
```

## Quick Start

### Basic Text Extraction

```python
from src.extractor import DocumentExtractor

extractor = DocumentExtractor(backend='trocr')
result = extractor.extract('document.jpg')
print(result['text'])
```

### With Preprocessing

```python
from src.extractor import DocumentExtractor
from src.preprocessing import DocumentPreprocessor

preprocessor = DocumentPreprocessor()
processed = preprocessor.process('document.jpg')

extractor = DocumentExtractor()
result = extractor.extract(processed)
```

### Batch Processing

```python
results = extractor.batch_extract(['doc1.pdf', 'doc2.jpg', 'doc3.png'])
```

## Project Structure

```
ocr-document-extractor/
├── src/
│   ├── extractor.py       # Main OCR extraction
│   ├── preprocessing.py   # Image preprocessing
│   ├── parsers.py         # Document type parsers
│   └── utils.py           # Helper functions
├── models/                # OCR model weights
├── examples/              # Example documents
└── requirements.txt
```

## Preprocessing Pipeline

1. **Grayscale Conversion** - Reduce complexity
2. **Noise Reduction** - Gaussian/bilateral filtering
3. **Binarization** - Adaptive thresholding
4. **Deskewing** - Hough transform rotation
5. **Border Removal** - Edge detection
6. **Enhancement** - Contrast adjustment

## Supported Document Types

- 📑 General documents
- 🧾 Receipts and invoices
- 🆔 ID cards and licenses
- 📋 Forms and applications
- 📊 Tables and spreadsheets
- ✉️ Handwritten notes

## Backends Comparison

| Backend | Speed | Accuracy | Languages | GPU |
|---------|-------|----------|-----------|-----|
| TrOCR | Medium | High | EN | Yes |
| EasyOCR | Fast | Good | 80+ | Yes |
| Tesseract | Fast | Good | 100+ | No |

## Technologies

- **OCR Models:** TrOCR (Transformer), EasyOCR
- **Preprocessing:** OpenCV, scikit-image
- **Deep Learning:** PyTorch, Transformers
- **PDF Processing:** PyMuPDF

## Author

**Jude Ogene** - Computer Vision & Deep Learning Engineer

- LinkedIn: [ogene-jude-ng](https://www.linkedin.com/in/ogene-jude-ng/)
- GitHub: [jay-ogene](https://github.com/jay-ogene)

## License

MIT License - see [LICENSE](LICENSE) for details.
