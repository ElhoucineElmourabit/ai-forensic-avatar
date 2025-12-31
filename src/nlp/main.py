import json
from core import run_forensic_pipeline, State
from voice import VoiceGenerator
import os


voiceGenerator = VoiceGenerator(
    api_key=os.getenv("ELEVEN_LABS"),
    default_voice_id="rNCpBDykmtbS99HIj7Ku"
)

def build_state_from_yolo_ocr() -> State:
    """
    Example adapter: YOLO + OCR → State
    """
    return {
        "evidence": [
            {
                "type": "image",
                "content": "Person detected holding an object near the desk",
                "timestamp": "2025-12-17T06:20:00Z"
            },
            {
                "type": "ocr",
                "content": "Email subject: Urgent transfer tonight",
                "timestamp": "2025-12-17T06:22:00Z"
            }
        ],
        "facts": [],
        "inconsistencies": [],
        "questions": [],
        "hypotheses": [],
        "reanalysis_count": 0,
        "conversation_history": []
    }

if __name__ == "__main__":
    initial_state = build_state_from_yolo_ocr()

    result = run_forensic_pipeline(
        state=initial_state,
        provider="groq",
        max_reanalysis=1
    )

    print("\nTop Hypotheses:")
    for h in result["hypotheses"][:3]:
        print(f"- {h['hypothesis']} (Confidence: {h['confidence']:.2f})")
        voiceGenerator.play_text(h["hypothesis"])

    with open("response.json", "w") as f:
        json.dump(result, f, indent=4)

    print("Result saved to response.json")
