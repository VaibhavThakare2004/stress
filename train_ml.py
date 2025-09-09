import os
import librosa
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# -------- Feature Extraction --------
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=16000, mono=True)

        # MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)

        # Pitch
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        pitch_std = np.std(pitches[pitches > 0]) if np.any(pitches > 0) else 0

        # Energy
        rms = librosa.feature.rms(y=audio)
        energy_mean = np.mean(rms)
        energy_std = np.std(rms)

        # Combine all features
        features = np.hstack([
            mfccs_mean, mfccs_std,
            pitch_mean, pitch_std,
            energy_mean, energy_std
        ])
        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


# -------- Load Dataset --------
dataset_path = r"D:\final_year_project_audio\train_audio\audio"   # Your dataset folder
features, labels = [], []

for label in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, label)
    if not os.path.isdir(class_path):
        continue
    for file in os.listdir(class_path):
        if file.endswith(".wav"):
            file_path = os.path.join(class_path, file)
            feat = extract_features(file_path)
            if feat is not None:
                features.append(feat)
                labels.append(label)

X = np.array(features)
y = np.array(labels)

# Encode labels (Confident=0, Neutral=1, UnderConfident=2 for example)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# -------- Train Model --------
model = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
model.fit(X_train, y_train)

# -------- Evaluation --------
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------- Save Model & Scaler --------
joblib.dump(model, "confidence_classifier.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("✅ Model, Scaler, and Label Encoder saved successfully!")
