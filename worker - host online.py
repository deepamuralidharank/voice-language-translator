import io
import os
from groq import Groq
from gtts import gTTS

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def watsonx_process_message(user_message):
    prompt = f"""
    Translate the following English sentence into Spanish. 
    Reply ONLY with the translation, no explanations, no formatting, no extra text.

    English: {user_message}
    Spanish:
    """
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.1-8b-instant",
        temperature=0,
    )
    response_text = chat_completion.choices[0].message.content
    print("LLM response:", response_text)
    return response_text.strip()

def speech_to_text(audio_binary):
    # Browser MediaRecorder sends WebM audio; naming it .webm lets Groq decode it natively
    audio_file = ("audio.webm", io.BytesIO(audio_binary))
    transcription = client.audio.transcriptions.create(
        file=audio_file,
        model="whisper-large-v3-turbo",
        language="en",
    )
    print("Recognized text:", transcription.text)
    return transcription.text.strip()

def text_to_speech(text, voice=""):
    tts = gTTS(text=text, lang="es")
    audio_fp = io.BytesIO()
    tts.write_to_fp(audio_fp)
    audio_fp.seek(0)
    return audio_fp.read()
