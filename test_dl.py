import librosa
import numpy as np
import tensorflow as tf
import joblib

# -------- Load Model & LabelEncoder --------
model = tf.keras.models.load_model("confidence_classifier.h5")
le = joblib.load("label_encoder.pkl")

# -------- Feature Extraction (same as training) --------
def extract_mel_spectrogram(audio, sr, max_len=400):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad/Trim to fixed length
    if mel_db.shape[1] > max_len:
        mel_db = mel_db[:, :max_len]
    else:
        mel_db = np.pad(mel_db, ((0,0), (0, max_len - mel_db.shape[1])), mode="constant")
    return mel_db

# -------- Prediction Function --------
def predict_intervals(file_path, interval=10):
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    duration = librosa.get_duration(y=audio, sr=sr)

    results = []
    for start in range(0, int(duration), interval):
        end = min(start + interval, int(duration))
        chunk = audio[start*sr:end*sr]

        if len(chunk) == 0:
            continue

        feat = extract_mel_spectrogram(chunk, sr)
        feat = feat[np.newaxis, ..., np.newaxis]  # (1,128,400,1)

        pred = model.predict(feat, verbose=0)
        label = le.inverse_transform([np.argmax(pred)])[0]

        results.append((start, end, label))

    return results

# -------- Run on Test File --------
if __name__ == "__main__":
    test_file = "sumit.wav"  # 🔹 Replace with your input file
    predictions = predict_intervals(test_file)

    for start, end, label in predictions:
        print(f"{start:02d}-{end:02d} sec → {label}")
