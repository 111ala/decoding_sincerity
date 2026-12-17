import pandas as pd
import os
import cv2
from PIL import Image
from transformers import pipeline
from tqdm import tqdm


base_path = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(base_path, 'text_features_3000.csv')
video_folder = os.path.join(base_path, 'train', 'train_splits')

if not os.path.exists(csv_path):
    print(f"ERROR: Cannot find CSV at: {csv_path}")
    exit()

if not os.path.exists(video_folder):
    print(f"ERROR: Video folder not found at: {video_folder}")
    print("Check if you have a folder named 'train' and inside it 'train_splits'")
    exit()

df = pd.read_csv(csv_path)

print("Loading Robust Vision Transformer (trpakov)...")
pipe = pipeline("image-classification", model="trpakov/vit-face-expression")


face_data = []
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print(f"Extracting features for {len(df)} videos...")

for index, row in tqdm(df.iterrows(), total=len(df)):
    video_name = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
    video_path = os.path.join(video_folder, video_name)
    
    acc_scores = {f"face_{l}": 0.0 for l in emotion_labels}
    valid_frames = 0
    
    if os.path.exists(video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            for timestamp in [0.25, 0.50, 0.75]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * timestamp))
                ret, frame = cap.read()
                
                if ret:
                    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img)
                    results = pipe(pil_img)
                    
                    for item in results:
                        label = item['label'].lower()
                        key = f"face_{label}"
                        if key in acc_scores:
                            acc_scores[key] += item['score']
                    valid_frames += 1
            cap.release()
        except:
            pass
            
    final_row_scores = {k: (v / max(valid_frames, 1)) for k, v in acc_scores.items()}
    face_data.append(final_row_scores)

face_df = pd.DataFrame(face_data)
final_df = pd.concat([df.reset_index(drop=True), face_df], axis=1)
final_df.to_csv("final_fusion_data_3000.csv", index=False)

print("\nSUCCESS! High-accuracy data is ready.")