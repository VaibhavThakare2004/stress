import librosa
import numpy as np
import joblib

# Load trained artifacts
model = joblib.load("confidence_classifier.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

# -------- Feature Extraction --------
def extract_features(audio, sr):
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    mfccs_mean = np.mean(mfccs, axis=1)
    mfccs_std = np.std(mfccs, axis=1)

    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
    pitch_std = np.std(pitches[pitches > 0]) if np.any(pitches > 0) else 0

    rms = librosa.feature.rms(y=audio)
    energy_mean = np.mean(rms)
    energy_std = np.std(rms)

    features = np.hstack([mfccs_mean, mfccs_std, pitch_mean, pitch_std, energy_mean, energy_std])
    return features

# -------- Segment-wise Prediction --------
def predict_segments(file_path, segment_length=10):
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    total_duration = librosa.get_duration(y=audio, sr=sr)
    
    predictions = []
    
    for start in range(0, int(total_duration), segment_length):
        end = start + segment_length
        start_sample = int(start * sr)
        end_sample = int(min(end * sr, len(audio)))
        
        segment = audio[start_sample:end_sample]
        if len(segment) < 1:
            continue
        
        feat = extract_features(segment, sr)
        feat_scaled = scaler.transform([feat])
        pred = model.predict(feat_scaled)
        pred_label = le.inverse_transform(pred)[0]
        
        predictions.append((start, end, pred_label))
    
    return predictions

# Example usage
if __name__ == "__main__":
    results = predict_segments("sumit.wav", segment_length=10)
    for start, end, label in results:
        print(f"{start:02d}s–{end:02d}s → {label}")
