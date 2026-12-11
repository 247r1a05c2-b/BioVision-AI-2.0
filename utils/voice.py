"""Optional local text-to-speech helper."""
import threading
try:
    import pyttsx3
except Exception:
    pyttsx3=None
class VoiceAssistant:
    def __init__(self): self.enabled=False
    def speak(self,text):
        if not self.enabled or pyttsx3 is None: return
        def run():
            try:
                engine=pyttsx3.init(); engine.setProperty('rate',145); engine.say(str(text)[:1200]); engine.runAndWait(); engine.stop()
            except Exception: pass
        threading.Thread(target=run,daemon=True).start()
_assistant=None
def get_assistant():
    global _assistant
    if _assistant is None: _assistant=VoiceAssistant()
    return _assistant
