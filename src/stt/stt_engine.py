import os
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv

load_dotenv()

def transcribe_audio_file(file_path: str):
    client = ElevenLabs(api_key=os.getenv("ELEVEN_LABS"))

    try:
        with open(file_path, "rb") as audio_file:
            # Utilisation du modèle 'scribe_v1'
            transcription = client.speech_to_text.convert(
                file=audio_file,
                model_id="scribe_v1", 
            )
        
        return transcription.text
    except Exception as e:
        print(f"Erreur STT : {e}")
        return None