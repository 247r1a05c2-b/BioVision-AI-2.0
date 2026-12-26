"""Voice guidance using browser speech synthesis, with optional local TTS."""
import json
import threading
import streamlit.components.v1 as components

try:
    import pyttsx3
except Exception:
    pyttsx3 = None


class VoiceAssistant:
    def __init__(self):
        self.enabled = False

    def speak(self, text):
        if not self.enabled or pyttsx3 is None:
            return
        def run():
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 145)
                engine.say(str(text)[:1200])
                engine.runAndWait()
                engine.stop()
            except Exception:
                pass
        threading.Thread(target=run, daemon=True).start()


def render_voice_controls(text, key="voice_guide"):
    """Render Speak/Stop controls using the browser's built-in speech engine."""
    safe_text = json.dumps(str(text)[:4000], ensure_ascii=True)
    safe_text = safe_text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = f"""
    <div style="font-family:Arial,sans-serif;background:#0d2038;border:1px solid #24527d;border-radius:12px;padding:12px;color:#e8f2ff">
      <div style="font-weight:700;margin-bottom:8px">🔊 AI voice assistance</div>
      <label for="voiceLang" style="font-size:13px;color:#b5c9e2">Spoken language</label>
      <select id="voiceLang" style="margin:0 8px 8px 4px;padding:6px;border-radius:6px;background:#102944;color:#fff;border:1px solid #397de5">
        <option value="en-IN">English (India)</option><option value="hi-IN">Hindi</option><option value="te-IN">Telugu</option>
      </select>
      <button id="speakBtn" style="padding:8px 14px;border-radius:8px;background:#167fc1;color:white;border:0;cursor:pointer">▶ Speak instructions</button>
      <button id="stopBtn" style="padding:8px 14px;border-radius:8px;background:#263e59;color:white;border:1px solid #47719a;cursor:pointer">■ Stop</button>
      <span id="voiceStatus" style="font-size:12px;color:#9bb3cf;margin-left:8px"></span>
    </div>
    <script>
      const guideText = {safe_text};
      document.getElementById("speakBtn").addEventListener("click", () => {{
        if (!("speechSynthesis" in window)) {{ document.getElementById("voiceStatus").textContent = "Speech synthesis is not supported."; return; }}
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(guideText);
        utterance.lang = document.getElementById("voiceLang").value;
        utterance.rate = 0.92;
        utterance.onstart = () => document.getElementById("voiceStatus").textContent = "Speaking…";
        utterance.onend = () => document.getElementById("voiceStatus").textContent = "Finished";
        utterance.onerror = () => document.getElementById("voiceStatus").textContent = "Playback unavailable";
        window.speechSynthesis.speak(utterance);
      }});
      document.getElementById("stopBtn").addEventListener("click", () => {{
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
        document.getElementById("voiceStatus").textContent = "Stopped";
      }});
    </script>
    """
    components.html(html, height=112, scrolling=False)


_assistant = None


def get_assistant():
    global _assistant
    if _assistant is None:
        _assistant = VoiceAssistant()
    return _assistant
