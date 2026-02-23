import gradio as gr
import numpy as np
import joblib
import os
from utils import extract_mfcc, extract_mel, N_MELS, IMG_WIDTH

try:
    import tensorflow as tensorflow
    TF_AVAILABLE = True
except ImportError:
    print("Warning: TensorFlow not found. CNN model will be unavailable.")
    TF_AVAILABLE = False

# Load models
SVM_MODEL_PATH = "svm_model.pkl"
CNN_MODEL_PATH = "cnn_model.h5"

svm_model = None
cnn_model = None

try:
    if os.path.exists(SVM_MODEL_PATH):
        svm_model = joblib.load(SVM_MODEL_PATH)
        print(f"Loaded SVM model from {SVM_MODEL_PATH}")
    else:
        print(f"Warning: {SVM_MODEL_PATH} not found. SVM prediction will be unavailable.")

    if TF_AVAILABLE and os.path.exists(CNN_MODEL_PATH):
        cnn_model = tensorflow.keras.models.load_model(CNN_MODEL_PATH)
        print(f"Loaded CNN model from {CNN_MODEL_PATH}")
    else:
        if not TF_AVAILABLE:
            print("CNN model skipped (TensorFlow missing).")
        else:
            print(f"Warning: {CNN_MODEL_PATH} not found. CNN prediction will be unavailable.")
except Exception as e:
    print(f"Error loading models: {e}")

def predict_voice(audio_path):
    if audio_path is None:
        return "Please provide an audio file.", "N/A"
    
    results = []
    
    # SVM Prediction
    if svm_model:
        try:
            mfcc_feat = extract_mfcc(audio_path).reshape(1, -1)
            svm_pred = svm_model.predict(mfcc_feat)[0]
            svm_prob = svm_model.predict_proba(mfcc_feat)[0]
            confidence = max(svm_prob)
            label = "FAKE (AI)" if svm_pred == 0 else "REAL (Human)"
            results.append(f"SVM Model: {label} (Confidence: {confidence:.2f})")
        except Exception as e:
            results.append(f"SVM Error: {e}")
    else:
        results.append("SVM Model not loaded.")

    # CNN Prediction
    if cnn_model:
        try:
            mel_feat = extract_mel(audio_path)
            # Add batch and channel dimensions: (1, N_MELS, IMG_WIDTH, 1)
            mel_feat = mel_feat[np.newaxis, ..., np.newaxis] 
            # Normalize as in training
            mel_feat = mel_feat / 255.0 
            
            cnn_prob_vec = cnn_model.predict(mel_feat)[0]
            cnn_pred = np.argmax(cnn_prob_vec)
            cnn_confidence = cnn_prob_vec[cnn_pred]
            
            label = "FAKE (AI)" if cnn_pred == 0 else "REAL (Human)"
            results.append(f"CNN Model: {label} (Confidence: {cnn_confidence:.2f})")
        except Exception as e:
            results.append(f"CNN Error: {e}")
        
    return "\n".join(results)

# Create Gradio Interface
iface = gr.Interface(
    fn=predict_voice,
    inputs=gr.Audio(type="filepath", label="Upload or Record Audio"),
    outputs="text",
    title="AI vs Human Voice Detection",
    description="Upload an audio file to classify it as Real (Human) or Fake (AI). Models must be trained first using predict.py."
)

if __name__ == "__main__":
    if not (svm_model or cnn_model):
        print("No models loaded. Please run 'predict.py' first to train and save models.")
    iface.launch()
