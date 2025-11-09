import cv2
import tensorflow as tf
import numpy as np
import json
import time
import threading
import os
from collections import deque
import requests
from gtts import gTTS
from playsound import playsound

# === CONFIGURATION ===
MODEL_PATH = "best_isl_model.keras"
CLASS_INDICES_PATH = "class_indices.json"
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.85        # Confidence required to accept a sign
SILENCE_TIMEOUT = 2.5        # Seconds of silence before speaking sentence
WINDOW_SIZE = 10             # Number of frames for smoothing predictions

# --- API CONFIG (YOU MUST FILL THIS IN) ---
# Get a free key here: https://aistudio.google.com/app/apikey
GEMINI_API_KEY = "PASTE_YOUR_API_KEY_HERE"

GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"

# --- SYSTEM PROMPT FOR GRAMMAR CORRECTION ---
GRAMMAR_PROMPT = (
    "You are an intelligent Indian Sign Language (ISL) interpreter. "
    "Convert the following sequence of raw sign words (pidgin) into a "
    "natural, grammatically correct English sentence. "
    "Keep it concise. Do not add commentary. "
    "Example Input: 'I work today' -> Output: 'I am working today.'"
)
# =====================

# 1. Load Brain (Model & Labels)
print("\n🚀 STARTING SIGNSPEAK V2...")
print("⏳ Loading Keras model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded.")
except Exception as e:
    print(f"❌ CRITICAL: Could not load model. {e}")
    exit()

try:
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    # Invert dictionary to look up by index: {0: 'afraid', 1: 'agree'...}
    labels = {int(v): k for k, v in class_indices.items()}
    print(f"✅ Loaded {len(labels)} classes.")
except Exception as e:
    print(f"❌ CRITICAL: Could not load class_indices.json. {e}")
    exit()

# 2. Speech Engine (Threaded & Smart)
tts_lock = threading.Lock()

def smart_speak(raw_text, lang='en'):
    """
    1. Sends raw text to Gemini for grammar correction.
    2. Converts corrected text to speech using Google TTS.
    3. Plays audio without freezing video.
    """
    def _run():
        with tts_lock:
            # --- Step A: Grammar Correction ---
            corrected_text = raw_text
            if len(raw_text.split()) > 1: # Only correct if it's more than 1 word
                try:
                    payload = {
                        "contents": [{
                            "parts": [{"text": GRAMMAR_PROMPT + f"\nInput: '{raw_text}'\nOutput:"}]
                        }]
                    }
                    response = requests.post(GEMINI_URL, json=payload, headers={'Content-Type': 'application/json'})
                    if response.status_code == 200:
                        corrected_text = response.json()['candidates'][0]['content']['parts'][0]['text'].strip()
                        print(f"🧠 Gemini corrected: '{raw_text}' -> '{corrected_text}'")
                    else:
                        print(f"⚠️ Gemini API Error: {response.status_code}")
                except Exception as e:
                    print(f"⚠️ API Call Failed: {e}")

            # --- Step B: Text-to-Speech ---
            try:
                print(f"🔊 Speaking ({lang}): {corrected_text}")
                tts = gTTS(text=corrected_text, lang=lang, slow=False)
                filename = f"temp_speech_{int(time.time())}.mp3"
                tts.save(filename)
                playsound(filename)
                os.remove(filename)
            except Exception as e:
                print(f"❌ TTS Error: {e}")

    # Run in separate thread to prevent camera freeze
    thread = threading.Thread(target=_run)
    thread.daemon = True
    thread.start()

# 3. Preprocessing (MUST MATCH TRAINING EXACTLY)
def preprocess(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    img_array = resized.astype(np.float32)
    # MobileNetV2 specific scaler [-1, 1]
    return tf.keras.applications.mobilenet_v2.preprocess_input(np.expand_dims(img_array, axis=0))

# 4. Main Loop
cap = cv2.VideoCapture(0)
recent_preds = deque(maxlen=WINDOW_SIZE)
sentence = []
last_pred = "..."
last_sign_time = time.time()
current_lang = 'en'
LANG_MAP = {'en': 'English', 'hi': 'Hindi', 'kn': 'Kannada'}

print("\n✅ SYSTEM READY.")
print("👉 CONTROLS: [Q]uit | [R]eset Sentence | [1] English | [2] Hindi | [3] Kannada")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    # Mirror & Setup ROI
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    box_len = 300
    x1, y1 = (w - box_len)//2, (h - box_len)//2
    x2, y2 = x1 + box_len, y1 + box_len
    roi = frame[y1:y2, x1:x2]

    if roi.size > 0:
        # Inference
        preds = model.predict(preprocess(roi), verbose=0)[0]
        top_idx = np.argmax(preds)
        conf = preds[top_idx]
        
        # Smoothing & Sentence Building Logic
        if conf >= CONF_THRESHOLD:
            recent_preds.append(labels[top_idx])
            # Get most common prediction in recent window
            stable = max(set(recent_preds), key=recent_preds.count)
            
            # If stable prediction changed, add to sentence
            if stable != last_pred and recent_preds.count(stable) > (WINDOW_SIZE * 0.6):
                sentence.append(stable)
                print(f"➕ Added: {stable}")
                last_pred = stable
                last_sign_time = time.time()
        else:
            # Reset last_pred if confident fails, allows repeating same word
            if time.time() - last_sign_time > 1.0:
                 last_pred = "..."

    # Check for silence timeout to speak sentence
    if len(sentence) > 0 and (time.time() - last_sign_time > SILENCE_TIMEOUT):
        raw_sentence = " ".join(sentence)
        smart_speak(raw_sentence, current_lang)
        sentence = [] # Clear after speaking
    
    # --- DRAWING UI ---
    # ROI Box
    color = (0, 255, 0) if conf >= CONF_THRESHOLD else (0, 165, 255)
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    
    # Current Prediction
    pred_text = f"{labels[top_idx].upper()} {conf:.0%}"
    cv2.putText(frame, pred_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Sentence Buffer
    buffer_text = "Sentence: " + " ".join(sentence)
    cv2.rectangle(frame, (0, h-80), (w, h), (0,0,0), -1) # Bottom HUD
    cv2.putText(frame, buffer_text, (20, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    
    # Language Status
    lang_text = f"Output: {LANG_MAP[current_lang]} (Press 1-3 to change)"
    cv2.putText(frame, lang_text, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    cv2.imshow('SignSpeak V2', frame)

    # Controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    elif key == ord('r'): sentence = []; print("🔁 Reset.")
    elif key == ord('1'): current_lang = 'en'; print("🌐 Lang: English")
    elif key == ord('2'): current_lang = 'hi'; print("🌐 Lang: Hindi")
    elif key == ord('3'): current_lang = 'kn'; print("🌐 Lang: Kannada")

cap.release()
cv2.destroyAllWindows()