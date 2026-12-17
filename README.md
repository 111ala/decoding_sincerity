# Decoding Sincerity: Multimodal Emotion Recognition & Alignment System

A triple-modality AI pipeline that assesses the coherence between verbal sentiment and facial expressions to detect emotional alignment or discrepancies (such as sarcasm). Built on the **MELD** (*Multimodal Multi-Party Dataset for Emotion Recognition in Conversation*) featuring dialogues from the TV series *Friends*.

📄 **Technical Report:** See [`Decoding_Sincerity-(Paper).pdf`](./Decoding_Sincerity-(Paper).pdf) for full methodology, confusion matrix analysis, and future work (e.g., transitioning to feature-level fusion).

---

## Pipeline Architecture
1. **Speech-to-Text & NLP (`extract_text_features.py`):** Transcribes audio using **OpenAI Whisper (`base`)** and classifies the text across 7 emotions using **DistilRoBERTa** (`j-hartmann/emotion-english-distilroberta-base`), GPU-accelerated via CUDA.
2. **Computer Vision (`extract_face_features.py`):** Uses **OpenCV** with temporal multi-frame sampling (25%, 50%, 75% marks) to avoid blink/occlusion noise, averaging 7-class facial expression probabilities from a **Vision Transformer** (`trpakov/vit-face-expression`).
3. **Multimodal Fusion (`train_fusion_model.py`):** Concatenates the text and face vectors (14 features total) into a PyTorch MLP (`14 → 128 → 64 → 7`). Applies **inverse-frequency class-weighted Cross-Entropy Loss** and dropout regularization to combat class imbalance (e.g., *neutral* vs. *disgust*).
4. **Inference & Sincerity Scoring (`inference.py`):** Normalizes cross-model labels (e.g., mapping `joy` ↔ `happy`) and computes **cosine similarity** between text and face vectors against a `0.7` threshold to output `ALIGNED` or `MISMATCHED` verdicts.

---

## Results Summary
* Trained and aligned on **3,000 multimodal samples** from the MELD dataset.
* Evaluated on **10 custom-recorded test videos** containing both genuine matches and intentional mismatches, achieving **60% exact accuracy** with detailed error analysis documented in the report.

---

## Tech Stack
* **Languages & Data:** Python, Pandas, Scikit-Learn
* **Deep Learning & CV:** PyTorch, OpenAI Whisper, Hugging Face Transformers, OpenCV, Pillow
* **Evaluation:** Matplotlib, Seaborn (`confusion_matrix.png`)

---

## Expected Folder Structure & Dataset Note
The MELD video files, generated `.csv` dumps, and `ffmpeg.exe` are omitted from this repository due to file size limits. To run the scripts locally, place the files in the following layout alongside the scripts:

```text
├── train/
│   └── train_splits/        # MELD .mp4 video clips
├── train_sent_emo.csv       # MELD metadata CSV
├── my_test_videos/          # Custom .mp4 clips for inference
├── ffmpeg.exe               # Required locally by Whisper
├── nlp_extraction.py
├── face_extraction.py
├── train_fusion_model.py
└── ai_judge_test.py
