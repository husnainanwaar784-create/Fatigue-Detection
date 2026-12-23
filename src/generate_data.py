import numpy as np
from scipy.io import wavfile
import os

def generate_tone(freq, duration, sample_rate=22050):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # Generate a sine wave
    wave = 0.5 * np.sin(2 * np.pi * freq * t)
    # Add some noise
    noise = np.random.normal(0, 0.05, wave.shape)
    return wave + noise

def save_wav(filename, data, sample_rate=22050):
    # scale to 16-bit integers
    scaled = np.int16(data / np.max(np.abs(data)) * 32767)
    wavfile.write(filename, sample_rate, scaled)

def main():
    np.random.seed(42)
    # Generate fatigued (lower freq, lower energy generally - simulated by our freq choice)
    # Generate not_fatigued (higher freq)
    
    os.makedirs(r'e:\project\dataset\fatigued', exist_ok=True)
    os.makedirs(r'e:\project\dataset\not_fatigued', exist_ok=True)
    
    for i in range(20):
        # Fatigued: base frequencies 100-150 Hz
        freq = np.random.uniform(100, 150)
        data = generate_tone(freq, 2.0)
        save_wav(fr'e:\project\dataset\fatigued\fatigued_{i}.wav', data)

    for i in range(20):
        # Not Fatigued: base frequencies 200-250 Hz
        freq = np.random.uniform(200, 250)
        data = generate_tone(freq, 2.0)
        save_wav(fr'e:\project\dataset\not_fatigued\not_fatigued_{i}.wav', data)

    # Generate a siren sound for the frontend
    # Alternating high and low frequencies
    sample_rate = 44100
    duration = 0.5 # sec per tone
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    high_tone = 0.8 * np.sin(2 * np.pi * 800 * t)
    low_tone = 0.8 * np.sin(2 * np.pi * 600 * t)
    siren = np.concatenate([high_tone, low_tone] * 3) # 3 seconds total
    
    os.makedirs(r'e:\project\app\static\audio', exist_ok=True)
    save_wav(r'e:\project\app\static\audio\siren.wav', siren, sample_rate)
    
    print("Dummy dataset and siren generated.")

if __name__ == "__main__":
    main()
