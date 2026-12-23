import librosa
import numpy as np

def extract_features(file_path):
    """
    Extracts MFCC, pitch, and energy features from an audio file.
    Returns a numpy array of the extracted features.
    """
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=None)
        
        # 1. Extract MFCCs (13 coefficients usually suffices, we'll take mean across time)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        # 2. Extract Pitch (Fundamental Frequency)
        # Using piptrack to estimate pitch
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        
        # Get the mean pitch across time, filtering out zero/unvoiced frames
        pitch_list = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_list.append(pitch)
                
        if len(pitch_list) > 0:
            pitch_mean = np.mean(pitch_list)
        else:
            # Handle edge case: missing pitch values (unvoiced audio)
            pitch_mean = 0.0
            
        # 3. Extract Energy (Root Mean Square energy)
        rms = librosa.feature.rms(y=y)
        energy_mean = np.mean(rms)
        
        # Combine all features into a single array
        # Features: [MFCC1, MFCC2, ..., MFCC13, pitch, energy]
        features = np.hstack((mfccs_mean, pitch_mean, energy_mean))
        
        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None
