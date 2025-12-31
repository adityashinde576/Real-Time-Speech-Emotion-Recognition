
# Real-Time Speech Emotion Recognition using GRU & LSTM

## Project Overview

This project implements an end-to-end **Real-Time Speech Emotion Recognition (SER)** system using **GRU and LSTM neural networks**.
The system automatically downloads the dataset, extracts MFCC features, trains deep learning models, evaluates their performance, and predicts emotions from speech signals.

The project is designed to be **industry-ready**, **interview-oriented**, and suitable for **AI/ML portfolios**.

---

## Key Features

* Automatic dataset download and extraction
* GPU / CPU auto-detection
* MFCC feature extraction from audio signals
* Sequence padding and train-test split
* GRU model implementation
* LSTM model implementation
* Training and validation pipeline
* Model evaluation
* Confusion matrix and classification report
* Emotion prediction from audio input
* Clean and modular notebook structure

---

## Emotions Supported

The system classifies speech into the following emotions:

* Neutral
* Calm
* Happy
* Sad
* Angry
* Fearful
* Disgust
* Surprised

---

## Project Pipeline

```
Audio Dataset
     ↓
MFCC Feature Extraction
     ↓
Sequence Padding
     ↓
Train / Test Split
     ↓
GRU / LSTM Model Training
     ↓
Model Evaluation
     ↓
Emotion Prediction
```

---

## Technologies Used

* Python
* PyTorch
* Librosa
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Jupyter Notebook

---

## GPU / CPU Support

The project automatically detects available hardware:

* Uses GPU (CUDA) if available
* Falls back to CPU if GPU is not present

This ensures portability across different systems.

---

## Model Architecture

### Input

* MFCC feature sequences (time-series data)

### GRU / LSTM Layers

* Recurrent layers for learning temporal dependencies in speech

### Fully Connected Layer

* Maps learned features to emotion classes

### Output

* Softmax probability distribution over emotion categories

---

## Model Evaluation

The model performance is evaluated using:

* Training and validation accuracy
* Training and validation loss
* Confusion matrix for class-wise analysis
* Classification report including precision, recall, and F1-score

This allows detailed per-emotion performance analysis rather than relying only on overall accuracy.

---

## Sample Results

* GRU provides faster training with competitive accuracy
* LSTM captures long-term dependencies more effectively
* Confusion matrix shows strong diagonal dominance, indicating good classification performance

(You can add screenshots of confusion matrices and plots here.)

---

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/speech-emotion-recognition.git
cd speech-emotion-recognition
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the Notebook

```bash
jupyter notebook
```

Open the notebook and run all cells sequentially.

---

## Future Improvements

* Real-time microphone input support
* GUI or web-based interface using Streamlit or Tkinter
* Data augmentation techniques (noise addition, pitch shifting, time stretching)
* Model export using ONNX or TorchScript
* Deployment on mobile or edge devices
* Feature comparison (MFCC vs Mel Spectrogram vs Chroma features)

---

## Author

Aditya Shinde

