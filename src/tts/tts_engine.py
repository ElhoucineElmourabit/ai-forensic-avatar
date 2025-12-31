import os
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv

load_dotenv()

def generate_tts_file(text, filename, voice_id="rNCpBDykmtbS99HIj7Ku"):
    api_key = os.getenv("ELEVEN_LABS")
    client = ElevenLabs(api_key=api_key)

    try:
        # The correct path in the new SDK is client.text_to_speech.convert
        # This returns an iterator of bytes
        response = client.text_to_speech.convert(
            voice_id=voice_id,
            output_format="mp3_44100_128",
            text=text,
            model_id="eleven_multilingual_v2"
        )

        # Write the byte generator to a file
        with open(filename, "wb") as f:
            for chunk in response:
                if chunk:
                    f.write(chunk)

        print(f"File saved successfully as {filename}")
        return filename

    except Exception as e:
        print(f"Error generating TTS: {e}")
        return None