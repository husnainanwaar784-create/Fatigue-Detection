# 🎙️ Voice Fatigue Detection Project (Desktop Version)

An end-to-end Machine Learning based application that predicts human fatigue in real-time by analyzing your spoken audio. Initially conceived as a web utility, the project has evolved into a fully functional, highly optimized standalone **Desktop GUI Application** equipped with live visualizations and real-time metric extractions.

---

## ✨ Key Features

1. **Standalone Desktop Application:** Does not require browsers, internet connections, or a backend Flask server. Powered entirely by Python's `tkinter` natively.
2. **Live Waveform Visualizer (Real-time):** Contains a sleek, high-refresh-rate oscilloscope animated display. The line dynamically oscillates and changes frequency/colors based on how loud or soft your voice is while actively recording.
3. **Neon Vibrant Dark Theme:** Custom styled dark purplish-indigo theme with neon UI button accents designed to provide an unparalleled aesthetic.
4. **Extracted Voice Metrics On-Screen:** Instantly shows you the core AI parameters used to determine fatigue right under your result:
   - **Pitch (Hz):** The average underlying frequency tone of your voice.
   - **Energy (RMS):** The mathematical loudness (shiddat) metric of the spoken sentence.
   - **Avg MFCC:** The mean of the first 13 Mel-frequency Cepstral Coefficients that capture vocal tract shape.
5. **Customizable Record Options:** The user can pick how long they want the application to listen (3 seconds, 4 seconds, 5 seconds, or 10 seconds).
6. **Log Saving System:** Click "Save Log" after a prediction to permanently save your historical prediction data locally inside the `fatigue_logs.txt` file.

---

## 🏗️ System Architecture & File Structure

```text
/e/project/
│
├── desktop_app.py               # 🌟 THE MAIN APPLICATION (Run this to start the software)
├── create_shortcut.ps1          # Script to generate a clickable Desktop shortcut safely
├── fatigue_logs.txt             # (Generated) Saves all logged history predictions
│
├── models/                      # Pickled, pre-trained ML models ensuring privacy
│    ├── rf_fatigue_model.pkl    # Pre-trained core predictive Random Forest
│    └── scaler.pkl              # Normalization parameters 
│
├── src/                         
│    ├── data_processing.py      # Core librosa integrations for Metric Extractions
│    ├── generate_data.py        
│    └── train_model.py          # Machine learning pipeline training orchestrator
```

## 🛠️ Requirements & Audio Handling
- `sounddevice` and `numpy`: Handle the raw chunks of active microphone input synchronously enabling the 'Real-time Waveform'.
- `librosa`: Evaluates standard PCM arrays saving temporary outputs.

---

## 🚀 How to Open / Use

### Method 1: Desktop Shortcut (Simplest)
If the shortcut was generated successfully, simply navigate to your Desktop screen, and double click the **"Voice Fatigue Detector"** icon. The app will launch smoothly without opening any clunky coding environments.

### Method 2: Command Line
Open your Command Prompt / Terminal, ensure your python environment is activated and you are in the directory `e:\project`. Run:
```bash
python desktop_app.py
```

### General Steps Once Opened
1. Allow any microphone permission prompts if they arrive.
2. Ensure you are in a fairly quiet room.
3. Hit the bold red **🔴 START RECORDING** button. 
4. The moment it turns orange and the wave starts bouncing, **say a short sentence clearly**.
5. Once the timer reaches your specified duration, the system automatically analyzes the audio structure and states definitively if you are **Fatigued ⚠️** or **Not Fatigued ✅**.
6. View your `Pitch` and `Energy` properties in the bottom panel. Hit **Clear** to try again!
