# Training Custom `hey_jarvis` openWakeWord Model on Google Colab

Use the official openWakeWord repository's [`notebooks/automatic_model_training.ipynb`](https://github.com/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb) on Google Colab (**Runtime -> Change runtime type -> T4 GPU**).

---

## Important Note About the Stock Colab Notebook

The stock `notebooks/automatic_model_training.ipynb` YAML config **has native slots for:**
- `target_phrase` (`"hey jarvis"`) -> generates Piper TTS synthetic positives
- `custom_negative_phrases` -> generates Piper TTS adversarial negatives
- `background_paths` -> mixes real ambient/traffic noise clips during augmentation

However, **the stock notebook has no built-in YAML config slot for extra custom positive/negative `.wav` recordings** (`--generate_clips` only calls Piper TTS).
- You can run **Synthetic + Noise Only** using the stock cells below first, **OR** run the **Extra Custom WAV Cell (Step 3B)** right after `--augment_clips` to inject your recorded `wake_training_data.zip` positives and negatives directly into the training feature arrays before `--train_model` (or upload our pre-wired [`tools/train_hey_jarvis_colab.ipynb`](tools/train_hey_jarvis_colab.ipynb)).

---

## Exact Cells to Run in Order

### 1. Open Notebook & Select T4 GPU
Open in Colab:
`https://colab.research.google.com/github/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb`

### 2. Upload and Unzip `wake_training_data.zip`
Insert and run a new code cell at the top of the notebook (upload `wake_training_data.zip` from `Jarvis/wake_training_data.zip`):
```python
import os, json, zipfile
from google.colab import files

uploaded = files.upload()  # select wake_training_data.zip
os.makedirs("/content/wake_training_data", exist_ok=True)
with zipfile.ZipFile("wake_training_data.zip", "r") as zf:
    zf.extractall("/content/wake_training_data")

manifest = json.load(open("/content/wake_training_data/manifest.json"))
print("Extracted entries:", len(manifest))
for lbl in ("positive", "negative", "noise"):
    print(f"  {lbl}: {sum(1 for r in manifest if r['label'] == lbl)} clips")
```

### 3. Run the Notebook Setup / Install / Download Cells in Order
Run these cells sequentially from `automatic_model_training.ipynb`:
1. **Environment Setup & `piper-sample-generator` clone/install cell**
2. **Download MIT RIRs, AudioSet/FMA background clips, and ACAV100M negative features cell**

### 4. Configure Parameters & Run Step 1 + Step 2
In the **Define Training Configuration** cell (`my_model.yaml`), set:
- `target_phrase`: `["hey jarvis"]`
- `model_name`: `"hey_jarvis_custom"`
- `n_samples`: `5000` (or `10000` for larger synthetic diversity; `n_samples_val`: `1000`)
- `custom_negative_phrases`: `["hey harvey", "jarvis", "hey", "hey javis", "hey charlie"]`
- `background_paths`: include `"/content/wake_training_data/background_noise"` alongside `"./audioset_16k"` / `"./fma"` (if you haven't recorded `background_noise/` yet, omit `"/content/wake_training_data/background_noise"` so it uses AudioSet/FMA)

Then run in order:
1. **Step 1 (`--generate_clips`)**:
   ```python
   !{sys.executable} openwakeword/openwakeword/train.py --training_config my_model.yaml --generate_clips
   ```
2. **Step 2 (`--augment_clips`)**:
   ```python
   !{sys.executable} openwakeword/openwakeword/train.py --training_config my_model.yaml --augment_clips
   ```

### 5. Step 3B — Inject Your Custom Recorded Positives & Negatives (Recommended)
*Skip this cell only if you want to test synthetic-only first.* Insert and run before `--train_model`:
```python
import json, wave, numpy as np
from pathlib import Path
from openwakeword.utils import AudioFeatures

def load_16k(path):
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

root = Path("/content/wake_training_data")
manifest = json.load(open(root / "manifest.json"))
pos_paths = [root / r["file"] for r in manifest if r["label"] == "positive"]
neg_paths = [root / r["file"] for r in manifest if r["label"] == "negative"]
noise_paths = [root / r["file"] for r in manifest if r["label"] == "noise"]
noise_pool = [load_16k(p).astype(np.float32) for p in noise_paths]

def build_augmented_clips(paths, copies=25):
    target_len = 16000 * 3
    rng = np.random.default_rng(42)
    clips = []
    for p in paths:
        sig = load_16k(p).astype(np.float32)
        for _ in range(copies):
            buf = np.zeros(target_len, dtype=np.float32)
            start = int(rng.integers(0, max(1, target_len - len(sig))))
            seg = sig[: min(len(sig), target_len - start)] * rng.uniform(0.6, 1.3)
            buf[start : start + len(seg)] += seg
            if noise_pool:
                nz = noise_pool[int(rng.integers(0, len(noise_pool)))]
                nz_seg = nz[int(rng.integers(0, max(1, len(nz) - target_len + 1))) :][:target_len] if len(nz) >= target_len else np.resize(nz, target_len)
                buf += nz_seg * rng.uniform(0.05, 0.35)
            clips.append(np.clip(buf, -32768, 32767).astype(np.int16))
    return np.stack(clips) if clips else np.empty((0, target_len), dtype=np.int16)

F = AudioFeatures()
feat_dir = Path("my_custom_model/hey_jarvis_custom")

if pos_paths:
    pos_feats = F.embed_clips(build_augmented_clips(pos_paths, copies=25), batch_size=64)
    base_pos = np.load(feat_dir / "positive_features_train.npy", mmap_mode="r")
    np.save(feat_dir / "positive_features_train.npy", np.concatenate([np.array(base_pos), pos_feats], axis=0))
    print("Added real positives:", len(pos_feats))

if neg_paths:
    neg_feats = F.embed_clips(build_augmented_clips(neg_paths, copies=15), batch_size=64)
    base_neg = np.load(feat_dir / "negative_features_train.npy", mmap_mode="r")
    np.save(feat_dir / "negative_features_train.npy", np.concatenate([np.array(base_neg), neg_feats], axis=0))
    print("Added real negatives:", len(neg_feats))
```

### 6. Step 3 (`--train_model`) & Download ONNX
Run the notebook's training cell:
```python
!{sys.executable} openwakeword/openwakeword/train.py --training_config my_model.yaml --train_model
```
Download the exported `.onnx` model from `my_custom_model/hey_jarvis_custom.onnx` (via Colab Files sidebar or `files.download("my_custom_model/hey_jarvis_custom.onnx")`), and save it locally to:

```text
models/wake/hey_jarvis_custom.onnx
```

### 7. Evaluate Locally Against Held-Out Clips
Run:
```bash
python tools/record_wake_samples.py --eval
```
Pass target: **Hold-out positives >= 8/10 at 0.5** and **Negatives 0/10 at 0.5**.
