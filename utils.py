import librosa
import numpy as np

SAMPLE_RATE = 8000
DURATION = 2
SAMPLES = SAMPLE_RATE * DURATION
N_MFCC = 13
N_MELS = 128
IMG_WIDTH = 128

def extract_mfcc(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

        if len(audio) < SAMPLES:
            audio = np.pad(audio, (0, SAMPLES - len(audio)))
        else:
            audio = audio[:SAMPLES]

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        return np.mean(mfcc, axis=1)
    except Exception as e:
        print(f"Error extracting MFCC from {file_path}: {e}")
        return None

def extract_mel(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

        if len(audio) < SAMPLES:
            audio = np.pad(audio, (0, SAMPLES - len(audio)))
        else:
            audio = audio[:SAMPLES]

        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = librosa.util.fix_length(mel_db, size=IMG_WIDTH, axis=1)

        return mel_db
    except Exception as e:
        print(f"Error extracting Mel spectrogram from {file_path}: {e}")
        return None
