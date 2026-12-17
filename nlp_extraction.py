import pandas as pd
import os
import whisper
from transformers import pipeline
from tqdm import tqdm
import torch
import sys

base_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(base_path)

os.environ["PATH"] += os.pathsep + base_path

csv_path = os.path.join(base_path, 'train_sent_emo.csv')
video_folder = os.path.join(base_path, 'train', 'train_splits')

if not os.path.exists(csv_path):
    print(f"ERROR: Cannot find CSV at: {csv_path}")
    exit()
if not os.path.exists(video_folder):
    print(f"ERROR: Video folder not found at: {video_folder}")
    exit()
if not os.path.exists("ffmpeg.exe"):
    print(f"CRITICAL: Put ffmpeg.exe in this folder: {base_path}")
    exit()

print("Loading Whisper (Signal) and RoBERTa (NLP)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
asr_model = whisper.load_model("base", device=device)
classifier = pipeline("text-classification", 
                      model="j-hartmann/emotion-english-distilroberta-base", 
                      device=0 if device=="cuda" else -1)


df = pd.read_csv(csv_path).head(3000) 
text_features = []

print(f"Listening to 3000 videos on {device.upper()}...")

for index, row in tqdm(df.iterrows(), total=len(df)):
    video_name = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
    video_path = os.path.join(video_folder, video_name)
    
    heard_text = ""
    scores = {l: 0.0 for l in ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']}
    
    if os.path.exists(video_path):
        try:
            audio_result = asr_model.transcribe(video_path, language="en")
            heard_text = audio_result['text'].strip()
            
            if heard_text:
                results = classifier(heard_text, top_k=None)
                data = results[0] if isinstance(results[0], list) else results
                for item in data:
                    scores[item['label']] = item['score']
        except Exception as e:
            pass

    combined_row = {**row.to_dict(), 'Whisper_Transcript': heard_text, **scores}
    text_features.append(combined_row)

final_df = pd.DataFrame(text_features)
final_df.to_csv("text_features_3000.csv", index=False)
print("\nSUCCESS! Signal + NLP features saved for 3000 samples.")