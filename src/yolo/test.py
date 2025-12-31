from src.yolo.detector import YOLODetector

def test_detector_execution():
    detector = YOLODetector()

    image_path = "image.png"

    evidence = detector.detect(image_path)

    for entry in evidence:
        print(f"\nType: {entry['type']}")
        print(f"Content: {entry['content']}")

if __name__ == "__main__":
    test_detector_execution()