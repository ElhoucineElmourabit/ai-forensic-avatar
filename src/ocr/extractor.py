import easyocr
from typing import List, Dict
from datetime import datetime
import os
import warnings
import cv2

warnings.filterwarnings("ignore", category=UserWarning)

class OCRExtractor:
    def __init__(self, languages=['en', 'fr'], use_gpu=False):
        """
        Initializes the EasyOCR reader.
        :param languages: List of language codes to support.
        :param use_gpu: Set to True if you have CUDA installed and want faster inference.
        """
        self.reader = easyocr.Reader(languages, gpu=use_gpu, verbose=False)

    def extract(self, image_path: str) -> List[Dict]:
        if not os.path.exists(image_path):
            return []

        img = cv2.imread(image_path)
        if img is None:
            return []
        
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        results = self.reader.readtext(gray_img, detail=0)

        if not results:
            return []

        return [{
            "content": " ".join(results)
        }]


 