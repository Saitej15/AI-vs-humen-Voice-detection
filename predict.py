import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_curve, auc

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import joblib
from utils import *

# Constants are now imported from utils.py

# extract_mfcc is now imported from utils.py
DATASET_PATH = "for-2seconds" # Correcting the dataset path

def load_mfcc_data(split):
    X, y = [], []
    split_path = os.path.join(DATASET_PATH, split)

    for label, cls in enumerate(["real", "fake"]):
        cls_path = os.path.join(split_path, cls)
        files = os.listdir(cls_path)
        print(f"Loading {split}/{cls} ({len(files)} files)...")
        for i, file in enumerate(files):
            if i % 100 == 0:
                print(f"  Processed {i}/{len(files)}", end="\r")
            X.append(extract_mfcc(os.path.join(cls_path, file)))
            y.append(label)
        print(f"  Finished {split}/{cls}            ")


    return np.array(X), np.array(y)

X_train_mfcc, y_train = load_mfcc_data("training") # Changed 'train' to 'training'
X_test_mfcc, y_test = load_mfcc_data("testing")   # Changed 'test' to 'testing'

print("MFCC Train shape:", X_train_mfcc.shape)

svm_model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", probability=True)
)

svm_model.fit(X_train_mfcc, y_train)

# Save SVM model
joblib.dump(svm_model, "svm_model.pkl")
print("SVM model saved as svm_model.pkl")

svm_pred = svm_model.predict(X_test_mfcc)
svm_prob = svm_model.predict_proba(X_test_mfcc)[:,1]

svm_acc = accuracy_score(y_test, svm_pred)
print("SVM Accuracy:", svm_acc)

print(classification_report(y_test, svm_pred))

cm = confusion_matrix(y_test, svm_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Real","Fake"],
            yticklabels=["Real","Fake"])
plt.title("Confusion Matrix - SVM + MFCC")
plt.xlabel("Predicted")
plt.ylabel("Actual")
# plt.show()

fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_prob)
auc_svm = auc(fpr_svm, tpr_svm)

plt.plot(fpr_svm, tpr_svm, label=f"SVM (AUC = {auc_svm:.2f})")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - SVM + MFCC")
plt.legend()
# plt.show()

# extract_mel is now imported from utils.py
def load_cnn_data(split):
    X, y = [], []
    split_path = os.path.join(DATASET_PATH, split)

    for label, cls in enumerate(["real", "fake"]):
        cls_path = os.path.join(split_path, cls)
        files = os.listdir(cls_path)
        print(f"Loading CNN {split}/{cls} ({len(files)} files)...")
        for i, file in enumerate(files):
            if i % 100 == 0:
                print(f"  Processed {i}/{len(files)}", end="\r")
            X.append(extract_mel(os.path.join(cls_path, file)))
            y.append(label)
        print(f"  Finished CNN {split}/{cls}            ")


    X = np.array(X)[..., np.newaxis] / 255.0
    y = to_categorical(np.array(y), 2)
    return X, y

X_train_cnn, y_train_cnn = load_cnn_data("training") # Changed 'train' to 'training'
X_test_cnn, y_test_cnn = load_cnn_data("testing")   # Changed 'test' to 'testing'

cnn = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(N_MELS, IMG_WIDTH, 1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')
])

cnn.compile(
    optimizer=Adam(0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

cnn.fit(X_train_cnn, y_train_cnn, epochs=10, batch_size=16)

# Save CNN model
cnn.save("cnn_model.h5")
print("CNN model saved as cnn_model.h5")

_, cnn_acc = cnn.evaluate(X_test_cnn, y_test_cnn)
print("CNN Accuracy:", cnn_acc)

cnn_prob = cnn.predict(X_test_cnn)[:,1]
y_true_cnn = np.argmax(y_test_cnn, axis=1)

fpr_cnn, tpr_cnn, _ = roc_curve(y_true_cnn, cnn_prob)
auc_cnn = auc(fpr_cnn, tpr_cnn)

plt.plot(fpr_cnn, tpr_cnn, label=f"CNN (AUC = {auc_cnn:.2f})")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - CNN + Mel-Spectrogram")
plt.legend()
# plt.show()

models = ["CNN + Mel", "SVM + MFCC"]
accuracies = [cnn_acc*100, svm_acc*100]

plt.bar(models, accuracies)
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.ylim(70,100)

for i, acc in enumerate(accuracies):
    plt.text(i, acc+1, f"{acc:.2f}%", ha='center')

# plt.show()

def predict_audio(file_path):
    feat = extract_mfcc(file_path).reshape(1, -1)
    pred = svm_model.predict(feat)[0]
    prob = svm_model.predict_proba(feat)[0]

    label = "FAKE (AI Voice)" if pred == 0 else "REAL (Human Voice)"
    print(f"\nFile: {file_path}")
    print("Prediction:", label)
    print("Confidence:", prob)

# Example:
# predict_audio("my_voice.wav")
# predict_audio("ai_voice.wav")
