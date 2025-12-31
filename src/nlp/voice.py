import os
from typing import Optional
from elevenlabs.client import ElevenLabs
from elevenlabs.play import play


class VoiceGenerator:
    """
    A simple class to generate speech audio using ElevenLabs Text-to-Speech.
    """

    def __init__(self, api_key: str, default_voice_id: Optional[str] = None):
        """
        :param api_key: Your ElevenLabs API key.
        :param default_voice_id: A default voice ID to use (optional).
        """
        self.client = ElevenLabs(api_key=api_key)
        self.default_voice_id = default_voice_id

    def generate_audio_bytes(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
        output_format: str = "mp3_44100_128",
    ) -> bytes:
        """
        Generate speech as raw audio bytes.
        """
        _voice_id = voice_id or self.default_voice_id
        if not _voice_id:
            raise ValueError("No voice_id provided and no default_voice_id set.")

        audio_bytes = self.client.text_to_speech.convert(
            text=text,
            voice_id=_voice_id,
            model_id=model_id,
            output_format=output_format,
        )

        return audio_bytes

    def save_to_file(
        self,
        text: str,
        filename: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
        output_format: str = "mp3_44100_128",
    ) -> str:
        """
        Generate speech and save it to a file.
        """
        audio_generator = self.generate_audio_bytes(
            text=text,
            voice_id=voice_id,
            model_id=model_id,
            output_format=output_format,
        )

        audio_bytes = (
            b"".join(audio_generator)
            if hasattr(audio_generator, "__iter__")
            else audio_generator
        )

        with open(filename, "wb") as f:
            f.write(audio_bytes)

        return filename

    def play_text(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
    ) -> None:
        """
        Generate and play the speech audio immediately.
        """
        audio_bytes = self.generate_audio_bytes(
            text=text,
            voice_id=voice_id,
            model_id=model_id,
        )
        play(audio_bytes)
