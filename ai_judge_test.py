import torch
import whisper
import cv2
import os
import torch.nn as nn
from PIL import Image
from transformers import pipeline
from tqdm import tqdm
import sys
import subprocess

current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
os.environ["PATH"] += os.pathsep + current_dir

print("Initializing Triple-Modality Judge...")

asr_model = whisper.load_model("base") 
text_expert = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")

vision_expert = pipeline("image-classification", model="trpakov/vit-face-expression")

class FusionBrain(nn.Module):
    def __init__(self):
        super(FusionBrain, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(14, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 7)
        )
    def forward(self, x): return self.network(x)

model = FusionBrain()

try:
    model.load_state_dict(torch.load('fusion_brain_v2.pth'))
    print("Successfully loaded the 128-neuron brain!")
except FileNotFoundError:
    print("ERROR: 'fusion_brain_v2.pth' not found. Run training script first.")
    sys.exit()

model.eval()

emo_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
face_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
synonyms = {"joy": "happy", "sadness": "sad", "anger": "angry"}

video_folder = 'my_test_videos' 
video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]

print("\n" + "="*80)
print("SOCIAL INTELLIGENCE REPORT: MULTIMODAL DISTRIBUTION & VERDICT")
print("="*80)

for vid_name in video_files:
    path = os.path.join(video_folder, vid_name)
    print(f"FILE: {vid_name}")

    print("   -> Hearing...")
    audio_res = asr_model.transcribe(path, language="en")
    heard_text = audio_res['text'].strip()

    print("   -> Reading...")
    t_res = text_expert(heard_text, top_k=None)
    t_scores = {item['label']: item['score'] for item in (t_res[0] if isinstance(t_res[0], list) else t_res)}
    t_vec = [t_scores.get(l, 0) for l in emo_labels]

    print("   -> Watching...")
    face_acc = {l: 0.0 for l in face_labels}
    cap = cv2.VideoCapture(path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    valid_frames = 0
    for pos in [0.25, 0.50, 0.75]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * pos))
        ret, frame = cap.read()
        if ret:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            v_res = vision_expert(Image.fromarray(img))
            for item in v_res:
                label = item['label'].lower()
                if label in face_acc: face_acc[label] += item['score']
            valid_frames += 1
    cap.release()
    f_vec = [face_acc[l] / max(valid_frames, 1) for l in face_labels]

    input_tensor = torch.FloatTensor(t_vec + f_vec).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        output[0][0] *= 1.2 
        output[0][1] *= 1.2 
        
        probs = torch.softmax(output, dim=1)[0]
        final_idx = torch.argmax(probs).item()
        final_conf = probs[final_idx].item() * 100
        final_emo_name = emo_labels[final_idx]

    t_tensor = torch.FloatTensor(t_vec).unsqueeze(0)
    f_tensor = torch.FloatTensor(f_vec).unsqueeze(0)
    similarity = torch.nn.functional.cosine_similarity(t_tensor, f_tensor).item()

    print(f"   [👂 HEARD]: \"{heard_text}\"")
    
    text_val, text_idx = torch.max(torch.FloatTensor(t_vec), 0)
    text_emo_detected = emo_labels[text_idx.item()].upper()
    print(f"   [👂 TEXT EXPERT]: {text_emo_detected} ({text_val*100:.1f}% confidence)")
    
    print(f"   [👁️  FACE EMOTION DISTRIBUTION]:")
    face_display = {l.upper(): v*100 for l, v in zip(face_labels, f_vec)}
    sorted_face = sorted(face_display.items(), key=lambda x: x[1], reverse=True)
    for emo_name, pct in sorted_face:
        print(f"      - {emo_name:<10}: {pct:>5.1f}%")

    obs_val, obs_idx = torch.max(torch.FloatTensor(f_vec), 0)
    observed_emo = face_labels[obs_idx.item()].upper()
    expected_emo = final_emo_name.upper()
    print(f"   [🧠 EXPECTED FACIAL EXPRESSION]: {expected_emo} ({final_conf:.1f}% confidence)")

    norm_expected = synonyms.get(expected_emo.lower(), expected_emo.lower())
    norm_observed = observed_emo.lower()

    if norm_expected == norm_observed:
        alignment_certainty = max(min(similarity * 100 + 20, 99.9), 80.0) 
        print(f"   [+] STATUS: ALIGNED")
        print(f"       Certainty: {alignment_certainty:.1f}%")
        print(f"       Reason   : Observed {observed_emo} matches the expected social context.")
    else:
        mismatch_certainty = (1.0 - similarity) * 100
        print(f"   [!] STATUS: MISMATCHED")
        print(f"       Certainty: {mismatch_certainty:.1f}%")
        print(f"       Reason   : Observed {observed_emo} deviates from expected {expected_emo}.")

    print("-" * 80)