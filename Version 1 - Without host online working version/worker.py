import io
import ollama
from faster_whisper import WhisperModel
from gtts import gTTS

# Load a fast, lightweight local Whisper model (downloads ~150MB once on startup)
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

def watsonx_process_message(user_message):
    prompt = f"""
    Translate the following English sentence into Spanish. 
    Reply ONLY with the translation, no explanations, no formatting, no extra text.

    English: {user_message}
    Spanish:
    """
    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
    )
    response_text = response["message"]["content"]
    print("Local LLM response:", response_text)
    return response_text.strip()

def speech_to_text(audio_binary):
    audio_file = io.BytesIO(audio_binary)
    segments, _ = whisper_model.transcribe(audio_file, language="en")
    text = " ".join([segment.text for segment in segments]).strip()
    print("Recognized text:", text)
    return text if text else "Could not understand audio"

def text_to_speech(text, voice=""):
    # Map Watson voice names from the UI dropdown to gTTS regional accents
    tld = "com"
    if "es-ES" in voice:
        tld = "es"       # Castilian Spanish accent
    elif "es-LA" in voice or "es-MX" in voice:
        tld = "com.mx"   # Latin American / Mexican Spanish accent

    tts = gTTS(text=text, lang="es", tld=tld)
    audio_fp = io.BytesIO()
    tts.write_to_fp(audio_fp)
    audio_fp.seek(0)
    return audio_fp.read()

