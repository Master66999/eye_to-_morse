from typing import Optional

import pyttsx3


class TTS:
    """Thin wrapper around pyttsx3 for offline TTS."""

    def __init__(self, voice_name: Optional[str] = None, rate: int = 170):
        self.engine = pyttsx3.init()
        if rate:
            self.engine.setProperty("rate", rate)
        if voice_name:
            for voice in self.engine.getProperty("voices"):
                if voice_name.lower() in voice.name.lower():
                    self.engine.setProperty("voice", voice.id)
                    break

    def say(self, text: str, wait: bool = True) -> None:
        if not text:
            return
        self.engine.say(text)
        if wait:
            self.engine.runAndWait()


