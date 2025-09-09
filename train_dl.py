import os
import librosa
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import joblib

# ------------------ Feature Extraction ------------------
def extract_mel_spectrogram(file_path, max_len=400):
    try:
        audio, sr = librosa.load(file_path, sr=16000, mono=True)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Pad/Trim along time axis
        if mel_db.shape[1] > max_len:
            mel_db = mel_db[:, :max_len]
        else:
            mel_db = np.pad(mel_db, ((0,0), (0, max_len - mel_db.shape[1])), mode="constant")

        return mel_db
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ------------------ Load Dataset ------------------
dataset_path = "audio"   # <-- change if different
labels = []
features = []

for label in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, label)
    if not os.path.isdir(class_path):
        continue
    for file in os.listdir(class_path):
        if not file.endswith(".wav"):
            continue
        file_path = os.path.join(class_path, file)
        feat = extract_mel_spectrogram(file_path)
        if feat is not None:
            features.append(feat)
            labels.append(label)

X = np.array(features)
y = np.array(labels)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Reshape for CNN: (samples, height, width, channels)
X = X[..., np.newaxis]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# ------------------ Build CNN + BiLSTM Model ------------------
model = tf.keras.Sequential([
    # CNN feature extractor
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(128, 400, 1)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu", padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(128, (3,3), activation="relu", padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2,2)),

    # Convert CNN output -> sequence for LSTM
    tf.keras.layers.Permute((2, 1, 3)),   # (time, freq, channels)
    tf.keras.layers.Reshape((-1, 128)),   # (time_steps, features)

    # BiLSTM layers
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),

    # Dense layers
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(le.classes_), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ------------------ Train Model ------------------
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ------------------ Evaluate ------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\n✅ Test Accuracy: {test_acc:.2f}")

# ------------------ Save Model + LabelEncoder ------------------
model.save("confidence_classifier.h5")
joblib.dump(le, "label_encoder.pkl")
print("\n Model and LabelEncoder saved!")

# ------------------ Plot Training Curves ------------------
plt.figure(figsize=(10,4))

# Accuracy plot
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Training vs Validation Accuracy")

# Loss plot
plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training vs Validation Loss")

plt.tight_layout()
plt.show()
