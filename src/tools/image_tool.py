from src.yolo.detector import YOLODetector
from src.ocr.extractor import OCRExtractor
from typing import Dict, List
from agno.tools import tool


yolo_detector = YOLODetector()
ocr_extractor = OCRExtractor()

@tool
def analyze_scene(image_path: str) -> Dict:
    """
    REQUIRED TOOL for all image analysis.
    
    Performs a comprehensive forensic analysis on a crime scene image.

    Scans for physical artifacts and recovers legible text from surfaces, documents, and screens.

    ANALYSIS PHASES:
    1. OBJECT DETECTION (YOLO):
       - Scans for physical artifacts.
       - Utilizes a dual-model approach: General Object Recognition + Forensic Fine-Tuning.
       
    2. TEXTUAL EXTRACTION (OCR):
       - Recovers legible characters from surfaces, documents, and screens.
       - Consolidates all visual text into a single evidentiary string.

    ARGS:
        image_path (str): The file system path to the image targeted for analysis.

    RETURNS:
        Dict: A structured forensic report containing:
            - evidence (List[Dict]): A collection of detected objects and text strings.

    USAGE POLICIES:
        - Use when visual or textual data is critical to establishing motive.
        - Provides factual, non-speculative data for investigative leads.
    """

    evidence: List[Dict] = []

    evidence.extend(yolo_detector.detect(image_path))

    evidence.extend(ocr_extractor.extract(image_path))

    return {
        "evidence": evidence,
    }
