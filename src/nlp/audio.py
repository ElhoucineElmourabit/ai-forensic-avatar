import os
import uuid
from typing import List
from src.nlp.voice import VoiceGenerator
from dotenv import load_dotenv

load_dotenv()

AUDIO_DIR = "audio"
os.makedirs(AUDIO_DIR, exist_ok=True)

ELEVEN_LABS = os.getenv("ELEVEN_LABS")

voiceGenerator : VoiceGenerator = VoiceGenerator(api_key=ELEVEN_LABS, default_voice_id="rNCpBDykmtbS99HIj7Ku")

def texts_to_audio_urls(texts: List[str]) -> List[str]:
    audio_urls = []

    for text in texts:
        audio_id = str(uuid.uuid4())
        file_path = os.path.join(AUDIO_DIR, f"{audio_id}.mp3")

        voiceGenerator.save_to_file(
            text=text,
            filename=file_path
        )

        audio_urls.append(f"/audio/{audio_id}.mp3")

    return audio_urls
