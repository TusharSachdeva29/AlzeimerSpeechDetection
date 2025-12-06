import config, os, speech_recognition as sr
f = os.path.join(config.DATA_DIR, "adrso002.wav")
print("Testing file:", f)
r = sr.Recognizer()
with sr.AudioFile(f) as s:
    r.adjust_for_ambient_noise(s, duration=0.5)
    audio = r.record(s)
try:
    print("Transcription:", r.recognize_google(audio, language="en-US"))
except Exception as e:
    print("Transcription error:", type(e).__name__, str(e))
