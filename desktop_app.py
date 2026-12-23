import tkinter as tk
from tkinter import messagebox, ttk
import sounddevice as sd
from scipy.io.wavfile import write
import os
import pickle
import threading
import sys
import datetime
import numpy as np
import time

# Add src to path for importing data_processing
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_processing import extract_features

class FatigueApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fatigue Detection - Colorful Waveform Edit")
        self.root.geometry("500x620")
        
        # Colourful Vibrant Dark Theme Constants
        self.bg_color = "#1E1B4B" # Deep purple/indigo background
        self.fg_color = "#38BDF8" # Light neon blue text
        self.panel_bg = "#312E81" # Indigo panels
        self.root.configure(bg=self.bg_color)
        
        # Styles for basic widgets
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TCombobox", fieldbackground=self.panel_bg, background=self.panel_bg, foreground="white")
        style.configure("TButton", font=("Helvetica", 11, "bold"), background="#A855F7", foreground="white")
        style.map('TButton', background=[('active', '#9333EA')])
        
        # App Header
        self.label = tk.Label(root, text="🎙️ Voice Fatigue Detector", font=("Helvetica", 20, "bold"), bg=self.bg_color, fg="#F472B6")
        self.label.pack(pady=15)
        
        # Live Waveform Visualizer Canvas (Black background for contrast)
        self.canvas_bg = "#000000"
        self.canvas = tk.Canvas(root, bg=self.canvas_bg, width=450, height=120, highlightthickness=2, highlightbackground="#F472B6")
        self.canvas.pack(pady=10)
        
        # Pre-create the single continuous smooth waveform line
        self.wave_id = self.canvas.create_line(0, 60, 450, 60, fill="#00FFCC", width=2, smooth=True)
        
        # Controls Frame (Duration selection)
        controls_frame = tk.Frame(root, bg=self.bg_color)
        controls_frame.pack(pady=5)
        
        tk.Label(controls_frame, text="Record Duration:", bg=self.bg_color, fg=self.fg_color, font=("Helvetica", 11)).grid(row=0, column=0, padx=5)
        self.duration_var = tk.StringVar(value="4 seconds")
        self.duration_dropdown = ttk.Combobox(controls_frame, textvariable=self.duration_var, values=["3 seconds", "4 seconds", "5 seconds", "10 seconds"], width=10, state="readonly")
        self.duration_dropdown.grid(row=0, column=1, padx=5)

        # Status text
        self.status_label = tk.Label(root, text="Ready to record...", font=("Helvetica", 12), bg=self.bg_color, fg="#A78BFA")
        self.status_label.pack(pady=5)
        
        # Record Button
        self.record_btn = tk.Button(root, text="🔴 START RECORDING", font=("Helvetica", 15, "bold"), command=self.start_recording, bg="#EF4444", fg="white", activebackground="#DC2626", activeforeground="white", width=20, pady=6, bd=0)
        self.record_btn.pack(pady=10)
        
        # Result Label
        self.result_label = tk.Label(root, text="", font=("Helvetica", 22, "bold"), bg=self.bg_color)
        self.result_label.pack(pady=5)

        # Metrics Frame (styled)
        self.metrics_frame = tk.Frame(root, bg=self.panel_bg, bd=2, relief="groove")
        self.metrics_frame.pack(pady=5, ipadx=10, ipady=10)
        self.pitch_label = tk.Label(self.metrics_frame, text="Pitch: --", font=("Helvetica", 11, "bold"), bg=self.panel_bg, fg="#34D399")
        self.pitch_label.grid(row=0, column=0, padx=15)
        self.energy_label = tk.Label(self.metrics_frame, text="Energy: --", font=("Helvetica", 11, "bold"), bg=self.panel_bg, fg="#FBBF24")
        self.energy_label.grid(row=0, column=1, padx=15)
        self.mfcc_label = tk.Label(self.metrics_frame, text="Avg MFCC: --", font=("Helvetica", 11, "bold"), bg=self.panel_bg, fg="#60A5FA")
        self.mfcc_label.grid(row=1, column=0, columnspan=2, pady=8)

        # Bottom Buttons
        btn_frame = tk.Frame(root, bg=self.bg_color)
        btn_frame.pack(pady=15)
        
        self.save_btn = ttk.Button(btn_frame, text="💾 Save Log", command=self.save_log, state=tk.DISABLED)
        self.save_btn.grid(row=0, column=0, padx=10)
        
        self.clear_btn = ttk.Button(btn_frame, text="🔄 Clear", command=self.clear_ui)
        self.clear_btn.grid(row=0, column=1, padx=10)
        
        self.help_btn = ttk.Button(btn_frame, text="❓ Help", command=self.show_help)
        self.help_btn.grid(row=0, column=2, padx=10)

        # App state vars
        self.model = None
        self.scaler = None
        self.fs = 22050
        self.last_prediction = None
        
        # Audio streaming configs
        self.is_recording = False
        self.audio_chunks = []
        
        self.num_points = 150 # Number of line segments for waveform
        self.waveform_data = np.zeros(self.num_points)
        
        self.load_models()
        self.update_visualizer() # Start recursive drawing loop
        
    def load_models(self):
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'rf_fatigue_model.pkl')
        scaler_path = os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')
        try:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
            else:
                self.status_label.config(text="⚠️ Model not found. Please train first.", fg="#FBBF24")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")

    def audio_callback(self, indata, frames, time_info, status):
        """Called for each audio block by sounddevice."""
        if self.is_recording:
            chunk = indata[:, 0].copy()
            self.audio_chunks.append(chunk)

            # Oscilloscope view extraction
            step = max(1, len(chunk) // 30) # Extract fewer samples for smooth drawing
            samples = chunk[::step] * 250 # Scale amplitude to fit canvas
            
            num_samples = len(samples)
            if num_samples > 0:
                # Add micro-jitter so pure silence still shows character
                samples += np.random.normal(0, 0.4, size=num_samples)
                
                # Shift buffer left and inject new audio wave data
                self.waveform_data = np.roll(self.waveform_data, -num_samples)
                self.waveform_data[-num_samples:] = samples

    def update_visualizer(self):
        """Draws the live continuous smooth waveform."""
        if self.is_recording:
            coords = []
            x_step = 450 / (self.num_points - 1)
            
            # Real-time Color Reactivity based on Intensity Peak
            max_amp = np.max(np.abs(self.waveform_data))
            if max_amp > 50:
                color = "#FF3366" # Neon Pink for Loud!
            elif max_amp > 15:
                color = "#FFCC00" # Warning Yellow for Med
            else:
                color = "#00FFCC" # Cyan for Low/Normal
                
            for i, val in enumerate(self.waveform_data):
                x = i * x_step
                y = 60 - val
                y = max(5, min(115, y)) # Ensure wave doesn't draw outside canvas box!
                coords.extend([x, y])
                
            self.canvas.itemconfig(self.wave_id, fill=color)
            self.canvas.coords(self.wave_id, *coords)
            
            # Artificial Decaying to prevent frozen wave forms if silence happens suddenly
            self.waveform_data *= 0.7 
        else:
            # Idle smooth continuous micro wave pulsing (Screensaver effect)
            coords = []
            x_step = 450 / (self.num_points - 1)
            for i in range(self.num_points):
                x = i * x_step
                y = 60 + np.sin(time.time() * 5 + i * 0.1) * 2 # sine wave pulsing
                coords.extend([x, y])
                
            self.canvas.itemconfig(self.wave_id, fill="#00FFCC")
            self.canvas.coords(self.wave_id, *coords)
                
        # Call this roughly ~33 FPS
        self.root.after(30, self.update_visualizer)

    def show_help(self):
        help_text = (
            "How to use this Colorful Desktop App:\n\n"
            "1. Select your preferred recording duration.\n"
            "2. Click the 'START RECORDING' button.\n"
            "3. Speak clearly - watch the REAL WAVE oscillating.\n"
            "4. Wait a moment for the AI to analyze your audio features.\n"
            "5. View your fatigue status.\n"
            "6. Click 'Save Log' to create/append the result to a text file history."
        )
        messagebox.showinfo("Instructions", help_text)

    def clear_ui(self):
        self.result_label.config(text="")
        self.pitch_label.config(text="Pitch: --")
        self.energy_label.config(text="Energy: --")
        self.mfcc_label.config(text="Avg MFCC: --")
        self.status_label.config(text="Ready to record...", fg="#A78BFA")
        self.save_btn.config(state=tk.DISABLED)
        self.duration_var.set("4 seconds")
        self.last_prediction = None
        self.waveform_data = np.zeros(self.num_points)

    def save_log(self):
        if self.last_prediction:
            try:
                log_file = os.path.join(os.path.dirname(__file__), "fatigue_logs.txt")
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(log_file, "a") as f:
                    f.write(f"[{timestamp}] - Result: {self.last_prediction}\n")
                messagebox.showinfo("Success", f"Your result was saved to: {log_file}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save log: {e}")

    def start_recording(self):
        if self.model is None or self.scaler is None:
            messagebox.showerror("Error", "Model is not loaded. Train your model first.")
            return
            
        self.record_btn.config(state=tk.DISABLED, text="Recording...", bg="#f59e0b")
        self.status_label.config(text="🎙️ Speak now! Watch the Live Wave...", fg="#FCA5A5")
        self.result_label.config(text="")
        self.pitch_label.config(text="Pitch: Extracting...")
        self.energy_label.config(text="Energy: Extracting...")
        self.mfcc_label.config(text="Avg MFCC: Extracting...")
        self.save_btn.config(state=tk.DISABLED)
        self.last_prediction = None
        
        self.audio_chunks = []
        self.waveform_data = np.zeros(self.num_points)
        
        # Run in thread so UI doesn't freeze
        t = threading.Thread(target=self.record_and_predict, daemon=True)
        t.start()

    def record_and_predict(self):
        try:
            seconds = int(self.duration_var.get().split()[0])
            self.is_recording = True
            
            # Start Live Audio Streaming for Oscilloscope effect
            with sd.InputStream(samplerate=self.fs, channels=1, callback=self.audio_callback):
                time.sleep(seconds)
                
            self.is_recording = False
            
            self.root.after(0, lambda: self.status_label.config(text="⚙️ Processing Analysis...", fg="#60A5FA"))
            self.root.after(0, lambda: self.record_btn.config(text="Please wait...", bg="gray"))
            
            if len(self.audio_chunks) == 0:
                raise ValueError("No audio recorded")
            myrecording = np.concatenate(self.audio_chunks, axis=0)
            
            temp_path = os.path.join(os.path.dirname(__file__), 'temp_audio.wav')
            write(temp_path, self.fs, myrecording)
            
            # Predict
            features = extract_features(temp_path)
            if features is None:
                self.root.after(0, lambda: messagebox.showerror("Error", "The audio wasn't recognizable. Speak louder!"))
            else:
                features_scaled = self.scaler.transform(features.reshape(1, -1))
                prediction_num = self.model.predict(features_scaled)[0]
                
                if prediction_num == 1:
                    result = "Fatigued ⚠️"
                    color = "#EF4444"
                    self.last_prediction = "Fatigued"
                else:
                    result = "Not Fatigued ✅"
                    color = "#34D399"
                    self.last_prediction = "Not Fatigued"
                
                # Extract Metrics
                pitch_val = features[13]
                energy_val = features[14]
                mfcc_mean = features[0:13].mean()
                
                def update_labels():
                    self.result_label.config(text=result, fg=color)
                    self.pitch_label.config(text=f"Pitch: {pitch_val:.2f} Hz")
                    self.energy_label.config(text=f"Energy: {energy_val:.4f} RMS")
                    self.mfcc_label.config(text=f"Avg MFCC: {mfcc_mean:.2f}")
                    self.save_btn.config(state=tk.NORMAL)
                    
                self.root.after(0, update_labels)
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"An error occurred: {str(e)}"))
        finally:
            self.is_recording = False
            self.root.after(0, self.reset_ui)

    def reset_ui(self):
        self.status_label.config(text="Ready to record...", fg="#A78BFA")
        self.record_btn.config(state=tk.NORMAL, text="🔴 START RECORDING", bg="#EF4444", fg="white")

if __name__ == "__main__":
    root = tk.Tk()
    app = FatigueApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (root.destroy(), os._exit(0))) 
    root.mainloop()
