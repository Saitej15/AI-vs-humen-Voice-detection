# 🎙️ AI vs Human Voice Detection

A machine learning project that detects whether a given voice/audio clip is **Real (Human)** or **Fake (AI-generated)** using two models — an **SVM** trained on MFCC features and a **CNN** trained on Mel-Spectrogram features. Comes with an interactive **Gradio** web interface for easy use.

---

## 🚀 Demo

Upload any `.wav` audio file through the web interface and instantly get:
- **SVM Model** prediction + confidence score
- **CNN Model** prediction + confidence score

---

## 📁 Project Structure

```
AI vs Human Voice Detection/
│
├── app.py              # Gradio web interface (loads models & runs predictions)
├── predict.py          # Model training script (SVM + CNN)
├── utils.py            # Shared feature extraction utilities (MFCC, Mel-Spectrogram)
│
├── svm_model.pkl       # Pre-trained SVM model
├── cnn_model.h5        # Pre-trained CNN model
│
├── requirements.txt    # Python dependencies
├── run.bat             # Script to train models
├── run_interface.bat   # Script to launch the web interface
└── .gitignore
```

---

## 🧠 How It Works

### Feature Extraction
| Feature | Used By | Description |
|---------|---------|-------------|
| **MFCC** (Mel-Frequency Cepstral Coefficients) | SVM | Captures timbral/textural properties of audio |
| **Mel-Spectrogram** | CNN | 2D image-like representation of audio frequency over time |

### Models
| Model | Input | Architecture |
|-------|-------|-------------|
| **SVM** | MFCC features | RBF kernel SVM with StandardScaler |
| **CNN** | Mel-Spectrogram | 2× Conv2D → MaxPool → Flatten → Dense layers |

### Classification
- **Label 0** → `FAKE (AI Voice)`
- **Label 1** → `REAL (Human Voice)`

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Saitej15/AI-vs-humen-Voice-detection.git
cd AI-vs-humen-Voice-detection
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Models

> ⚠️ Requires the **for-2seconds** dataset placed in the project root. Dataset structure:
> ```
> for-2seconds/
> ├── training/
> │   ├── real/   (real human voice .wav files)
> │   └── fake/   (AI-generated voice .wav files)
> └── testing/
>     ├── real/
>     └── fake/
> ```

Run the training script:
```bash
python predict.py
# OR on Windows:
run.bat
```

This will:
- Extract MFCC features → train & save `svm_model.pkl`
- Extract Mel-Spectrograms → train & save `cnn_model.h5`
- Print accuracy scores and generate evaluation plots

---

## 🖥️ Running the Web Interface

```bash
python app.py
# OR on Windows:
run_interface.bat
```

Then open your browser and go to: **http://127.0.0.1:7860**

The interface lets you:
- 📁 **Upload** an audio file
- 🎙️ **Record** audio directly in the browser
- 🔍 See predictions from **both models** with confidence scores

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `librosa` | Audio feature extraction |
| `numpy` | Numerical computations |
| `scikit-learn` | SVM model |
| `tensorflow` | CNN model |
| `gradio` | Web interface |
| `joblib` | Model serialization |
| `matplotlib` / `seaborn` | Evaluation plots |

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📊 Evaluation

After training, the script generates:
- **Confusion Matrix** — SVM predictions vs actual labels
- **ROC Curve** — AUC scores for both SVM and CNN
- **Accuracy Comparison Bar Chart** — SVM vs CNN accuracy

---

## 👤 Author

**Saitej** — [@Saitej15](https://github.com/Saitej15)
