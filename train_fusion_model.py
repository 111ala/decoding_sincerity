import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter

df = pd.read_csv('final_fusion_data_3000.csv')

face_cols = [c for c in df.columns if c.startswith('face_')]
df_pure = df[df[face_cols].sum(axis=1) > 0].copy()

print(f"Training on {len(df_pure)} multimodal samples...")

text_features = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
face_features = ['face_angry', 'face_disgust', 'face_fear', 'face_happy', 'face_neutral', 'face_sad', 'face_surprise']

X = torch.FloatTensor(df_pure[text_features + face_features].values.copy())
le = LabelEncoder()
y = le.fit_transform(df_pure['Emotion'])
y_torch = torch.LongTensor(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_torch, test_size=0.2, random_state=42)


counts = Counter(y_train.numpy())
total_samples = len(y_train)


weights = []
for i in range(len(le.classes_)):
    count = counts.get(i, 0)
    weight = total_samples / (count + 1)
    weights.append(weight)

class_weights = torch.FloatTensor(weights)
print(f"\nClass Distribution: {dict(counts)}")
print(f"Computed Weights: {class_weights}\n")


class MultimodalFusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(14, 128), 
            nn.ReLU(),
            nn.Dropout(0.2),    
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 7) 
        )
    def forward(self, x): return self.network(x)

model = MultimodalFusionMLP()

criterion = nn.CrossEntropyLoss(weight=class_weights) 
optimizer = optim.Adam(model.parameters(), lr=0.005)

print("Fine-tuning the Fusion Layer with Class Balancing...")
for epoch in range(200): 
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

import os

base_path = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(base_path, 'fusion_brain_v2.pth')

torch.save(model.state_dict(), save_path)
print(f"--- SUCCESS ---")
print(f"Brain saved exactly at: {save_path}")

print("\n" + "="*70)
print("SOCIAL INTELLIGENCE REPORT: MODALITY BREAKDOWN")
print("="*70)

model.eval()
with torch.no_grad():
    test_samples = X_test[:9]
    test_outputs = model(test_samples)
    fusion_probs = torch.softmax(test_outputs, dim=1)
    
    text_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
    face_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    for i in range(9):
        text_vec = test_samples[i][:7]
        face_vec = test_samples[i][7:]
    
        similarity = F.cosine_similarity(text_vec.unsqueeze(0), face_vec.unsqueeze(0)).item()
        
        alignment_score = similarity * 100
        mismatch_score = (1.0 - similarity) * 100

        text_conf, text_idx = torch.max(text_vec, 0)
        face_conf, face_idx = torch.max(face_vec, 0)
        fusion_conf, fusion_idx = torch.max(fusion_probs[i], 0)
        
        print(f"SAMPLE {i+1}:")
        print(f"   [👂 TEXT]: {text_labels[text_idx.item()].upper()} ({text_conf*100:.1f}%)")
        print(f"   [👁️  FACE]: {face_labels[face_idx.item()].upper()} ({face_conf*100:.1f}%)")
        print(f"   [🧠 FINAL]: {le.classes_[fusion_idx.item()].upper()} ({fusion_conf*100:.1f}%)")
        
        if similarity < 0.7:
            print(f"   [!] STATUS: MISMATCHED (Certainty: {mismatch_score:.1f}%)")
        else:
            print(f"   [+] STATUS: ALIGNED (Certainty: {alignment_score:.1f}%)")
        print("-" * 60)

preds = torch.argmax(model(X_test), dim=1)
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
plt.ylabel('Actual Emotion')
plt.xlabel('Predicted Emotion')
plt.savefig('confusion_matrix.png')
print("Project Complete. Results saved with weighted balance.")