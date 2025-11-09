# 🧠 SignSpeak V2 – Real-time Indian Sign Language Interpreter

**SignSpeak V2** is an AI-powered system that recognizes **Indian Sign Language (ISL)** gestures in real-time, converts them into grammatically correct English sentences using **Google Gemini AI**, and speaks them aloud in multiple languages.  
It provides a smooth, real-time communication bridge between sign language users and non-signers.

---

## 🚀 Features

- ✋ **Real-time ISL Gesture Recognition** – Uses TensorFlow and MobileNetV2.  
- 🧠 **Grammar Correction** – Refines raw ISL word sequences into fluent English sentences using Gemini AI.  
- 🔊 **Multilingual Speech Output** – Speaks the interpreted text in English, Hindi, or Kannada.  
- ⚡ **Non-blocking Voice Engine** – Real-time, lag-free experience using threaded TTS.  
- 🎯 **Smoothing Logic** – Stable prediction through temporal averaging of frames.  
- 🖼️ **Clean ROI Interface** – Focused region for hand gesture recognition.

---

## 🧱 Tech Stack

| Component | Technology |
|------------|-------------|
| Model Architecture | MobileNetV2 (TensorFlow/Keras) |
| Video Processing | OpenCV |
| AI Grammar Correction | Gemini API |
| Text-to-Speech | Google gTTS |
| Language Support | English, Hindi, Kannada |
| Scripting | Python 3.x |

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/SignSpeak.git
cd SignSpeak
2️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt
3️⃣ Add Your Gemini API Key
Edit the app.py file and replace:

python
Copy code
GEMINI_API_KEY = "PASTE_YOUR_API_KEY_HERE"
with your actual API key from
👉 https://aistudio.google.com/app/apikey

🎬 Execution
Run the App
bash
Copy code
python app.py
Controls
Key	Action
q	Quit the application
r	Reset the current sentence
1	Speak in English
2	Speak in Hindi
3	Speak in Kannada

🧩 How It Works
Frame Capture:
The webcam continuously captures video frames.

Region of Interest (ROI):
A centered box isolates the area where the user performs hand signs.

Model Inference:
Each frame’s ROI is preprocessed using MobileNetV2’s scaling ([-1, 1])
and passed through the trained model (best_isl_model.keras) to predict the most likely sign.

Smoothing and Stability:
A moving window averages recent predictions to ensure stable output and avoid flickering.

Sentence Formation:
Once a new stable prediction is detected, it’s added to the ongoing sentence buffer.

Grammar Correction (Gemini API):
When no new signs are detected for a short period, the system sends the raw sentence (e.g.,
“I go school today”) to Gemini AI for grammar refinement → “I am going to school today.”

Speech Output (gTTS):
The corrected sentence is converted to speech using Google’s Text-to-Speech and played in the selected language.

🧾 Example Output
Input (Signs):
👉 I → GO → SCHOOL → (pause)

Raw Sentence:

css
Copy code
I GO SCHOOL
Gemini Correction:

css
Copy code
I am going to school.
Speech Output:
🔊 “I am going to school.”

🗂️ Folder Structure
bash
Copy code
SignSpeak/
│
├── app.py                   # Main real-time inference script
├── best_isl_model.keras     # Trained model for ISL recognition
├── class_indices.json       # Class label mappings
├── requirements.txt         # Python dependencies
├── README.md                # Documentation
└── samples/                 # (Optional) Demo images or videos
📦 requirements.txt
makefile
Copy code
tensorflow
opencv-python
numpy
requests
gTTS
playsound==1.2.2
💡 Tips
Use a clean background and good lighting for best accuracy.

Keep your hand inside the ROI box at all times.

Internet connection is required for Gemini API and gTTS.

If you only want offline recognition, comment out the Gemini + gTTS calls.

🧠 Future Improvements
Support for continuous two-hand gestures.

Offline TTS fallback for low-connectivity scenarios.

Dataset expansion with more ISL vocabulary.

Web-based interface using Streamlit or React.

📜 License
This project is released under the MIT License.
You are free to use, modify, and distribute with attribution.

🌟 Acknowledgements
Indian Sign Language Dataset (custom curated and augmented)

TensorFlow / Keras for training and model deployment

Google Gemini for grammar refinement

gTTS for text-to-speech synthesis

SignSpeak V2 — Bridging the gap between gestures and speech through AI 🤖