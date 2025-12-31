"""
Project: Real-Time Speech Emotion Recognition
Models: GRU vs LSTM
Dataset: RAVDESS
Framework: PyTorch
"""


# Dataset Auto Download & Unzip


```python
import os, zipfile
os.makedirs("data", exist_ok=True)
!kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio -p data
zip_path = "data/ravdess-emotional-speech-audio.zip"
extract_path = "data/ravdess"
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("Dataset downloaded and extracted")

```

    Dataset URL: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
    License(s): CC-BY-NC-SA-4.0
    ravdess-emotional-speech-audio.zip: Skipping, found more recently modified local copy (use --force to force download)
    Dataset downloaded and extracted
    

# GPU / CPU Auto Detection


```python
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

```

    Using device: cpu
    

# Configuration 


```python
CONFIG = {
    "DATA_PATH": "data/ravdess",
    "SAMPLE_RATE": 22050,
    "N_MFCC": 40,
    "EPOCHS": 55,
    "BATCH_SIZE": 32,
    "LR": 0.001,
    "HIDDEN_SIZE": 256,
    "NUM_CLASSES": 8
}

```

# Import Libraries


```python
import librosa
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

```

# MFCC Feature Extraction


```python
def extract_mfcc(file_path, config):
    audio, sr = librosa.load(
        file_path,
        sr=config["SAMPLE_RATE"],
        duration=3,
        offset=0.5
    )
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=config["N_MFCC"]
    )
    return mfcc.T

```

# Load Dataset Automatically


```python
import os

emotion_map = {
    "01": 0,  # neutral
    "02": 1,  # calm
    "03": 2,  # happy
    "04": 3,  # sad
    "05": 4,  # angry
    "06": 5,  # fearful
    "07": 6,  # disgust
    "08": 7   # surprised
}
X, y = [], []

for root, _, files in os.walk(CONFIG["DATA_PATH"]):
    for file in files:
        if file.endswith(".wav"):
            emotion = file.split("-")[2]
            features = extract_mfcc(os.path.join(root, file), CONFIG)
            X.append(features)
            y.append(emotion_map[emotion])

print("Total samples:", len(X))

```

    Total samples: 2880
    

# Padding & Train-Test Split


```python
X = pad_sequences(X, padding="post", dtype="float32")
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train).to(device)
X_test  = torch.tensor(X_test).to(device)
y_train = torch.tensor(y_train).to(device)
y_test  = torch.tensor(y_test).to(device)

```

# GRU Model


```python
import torch.nn as nn

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        return self.fc(out)

```

# LSTM Model


```python
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

```

# Training Function


```python
def train_model(model, X_train, y_train, config):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["LR"])

    for epoch in range(config["EPOCHS"]):
        model.train()

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch [{epoch+1}/{config['EPOCHS']}], Loss: {loss.item():.4f}")

```

# Train GRU Model


```python
model = GRUModel(
    input_size=CONFIG["N_MFCC"],
    hidden_size=CONFIG["HIDDEN_SIZE"],
    num_classes=CONFIG["NUM_CLASSES"]
)

train_model(model, X_train, y_train, CONFIG)

```

    Epoch [1/55], Loss: 2.1094
    Epoch [2/55], Loss: 2.0190
    Epoch [3/55], Loss: 1.9697
    Epoch [4/55], Loss: 1.9386
    Epoch [5/55], Loss: 1.9107
    Epoch [6/55], Loss: 1.8821
    Epoch [7/55], Loss: 1.8542
    Epoch [8/55], Loss: 1.8297
    Epoch [9/55], Loss: 1.8079
    Epoch [10/55], Loss: 1.7851
    Epoch [11/55], Loss: 1.7608
    Epoch [12/55], Loss: 1.7367
    Epoch [13/55], Loss: 1.7144
    Epoch [14/55], Loss: 1.6948
    Epoch [15/55], Loss: 1.6760
    Epoch [16/55], Loss: 1.6550
    Epoch [17/55], Loss: 1.6341
    Epoch [18/55], Loss: 1.6133
    Epoch [19/55], Loss: 1.5912
    Epoch [20/55], Loss: 1.5675
    Epoch [21/55], Loss: 1.5436
    Epoch [22/55], Loss: 1.5182
    Epoch [23/55], Loss: 1.4929
    Epoch [24/55], Loss: 1.4682
    Epoch [25/55], Loss: 1.4448
    Epoch [26/55], Loss: 1.4231
    Epoch [27/55], Loss: 1.4018
    Epoch [28/55], Loss: 1.3813
    Epoch [29/55], Loss: 1.3609
    Epoch [30/55], Loss: 1.3394
    Epoch [31/55], Loss: 1.3178
    Epoch [32/55], Loss: 1.2947
    Epoch [33/55], Loss: 1.2741
    Epoch [34/55], Loss: 1.2563
    Epoch [35/55], Loss: 1.2291
    Epoch [36/55], Loss: 1.2156
    Epoch [37/55], Loss: 1.1863
    Epoch [38/55], Loss: 1.1713
    Epoch [39/55], Loss: 1.1435
    Epoch [40/55], Loss: 1.1259
    Epoch [41/55], Loss: 1.0999
    Epoch [42/55], Loss: 1.0790
    Epoch [43/55], Loss: 1.0562
    Epoch [44/55], Loss: 1.0331
    Epoch [45/55], Loss: 1.0094
    Epoch [46/55], Loss: 0.9886
    Epoch [47/55], Loss: 0.9619
    Epoch [48/55], Loss: 0.9436
    Epoch [49/55], Loss: 0.9227
    Epoch [50/55], Loss: 0.8921
    Epoch [51/55], Loss: 0.8773
    Epoch [52/55], Loss: 0.8638
    Epoch [53/55], Loss: 0.8253
    Epoch [54/55], Loss: 0.8156
    Epoch [55/55], Loss: 0.7921
    

# Model Evaluation


```python
model.eval()
with torch.no_grad():
    preds = model(X_test)
    predicted = torch.argmax(preds, dim=1)

accuracy = (predicted == y_test).float().mean()
print("Test Accuracy:", accuracy.item())

```

    Test Accuracy: 0.7430555820465088
    

# Emotion Prediction Function


```python
def predict_emotion(file_path, model):
    mfcc = extract_mfcc(file_path, CONFIG)
    mfcc = pad_sequences([mfcc], maxlen=X.shape[1], padding="post")
    mfcc = torch.tensor(mfcc).to(device)

    model.eval()
    with torch.no_grad():
        output = model(mfcc)
        emotion_id = output.argmax().item()

    emotion_labels = list(emotion_map.keys())
    return emotion_id

```

# Confusion Matrix + Classification Report


```python
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

preds = model(X_test)
pred_labels = torch.argmax(preds, dim=1).cpu().numpy()
true_labels = y_test.cpu().numpy()

cm = confusion_matrix(true_labels, pred_labels)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

print(classification_report(true_labels, pred_labels))

```


    
![png](output_28_0.png)
    


                  precision    recall  f1-score   support
    
               0       0.59      0.40      0.48        42
               1       0.59      0.91      0.72        69
               2       0.77      0.76      0.76        82
               3       0.50      0.44      0.47        61
               4       0.90      0.80      0.85        79
               5       0.85      0.78      0.81        80
               6       0.74      0.82      0.78        84
               7       0.93      0.82      0.87        79
    
        accuracy                           0.74       576
       macro avg       0.73      0.72      0.72       576
    weighted avg       0.75      0.74      0.74       576
    
    


```python

```


```python

```
