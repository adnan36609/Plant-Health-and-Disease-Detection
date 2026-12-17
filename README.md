# Plant Health Detection System

A comparative deep learning project for plant disease classification using **MobileNetV2 (transfer learning)** vs a **Custom CNN (trained from scratch)** on the PlantVillage dataset (39 classes). Includes a Flask web application for real-time inference with disease cause/cure information.

---

## 1. Overview

**Problem:** Automated detection of plant diseases from leaf images to assist farmers and agronomists.

**Pipeline:**
1. **Dataset** — PlantVillage (augmented) from Mendeley: 39 classes across 14 plant species (healthy + diseased)
2. **Preprocessing** — 80/10/10 train/val/test split, resize to 160×160, batch size 32, augmentation (horizontal flip + rotation)
3. **Models** — Two architectures trained and evaluated on identical splits:
   - **MobileNetV2** — ImageNet-pretrained, frozen base (2 epochs) → fine-tuned top layers (3 epochs, RMSprop lr=1e-4)
   - **Custom CNN** — 4-block conv net (32→64→128→256 filters), BatchNorm + Dropout, trained from scratch (up to 10 epochs with ReduceLROnPlateau + EarlyStopping)
4. **Evaluation** — Weighted Accuracy, Precision, Recall, F1, per-class classification report, confusion matrices
5. **Deployment** — Flask web app (`app.py`) loads both `.keras` models, serves predictions with top-3 confidence + disease metadata (cause/cure from `plant_disease.json`)

---

## 2. Model & Pipeline Architecture

| Component | MobileNetV2 | Custom CNN |
|-----------|-------------|------------|
| **Type** | Transfer learning (ImageNet) | From scratch |
| **Input** | 160×160×3 | 160×160×3 |
| **Base** | MobileNetV2 (`include_top=False`, frozen → fine-tune from layer 100) | 4 conv blocks: Conv2D×2 + BatchNorm + MaxPool + Dropout per block |
| **Head** | GlobalAvgPool → Dropout(0.2) → Dense(39, softmax) | GlobalAvgPool → Dense(512, relu) + BatchNorm + Dropout(0.5) → Dense(39, softmax) |
| **Preprocessing** | `mobilenet_v2.preprocess_input` | Built-in `Rescaling(1./255)` layer |
| **Augmentation** | RandomFlip + RandomRotation (via Sequential layer) | Same |
| **Optimizer** | Adam (phase 1) → RMSprop(lr=1e-4) (phase 2) | Adam(lr=1e-3) |
| **Loss** | SparseCategoricalCrossentropy | SparseCategoricalCrossentropy |
| **Callbacks** | — | ReduceLROnPlateau(patience=2), EarlyStopping(patience=4, restore_best_weights) |
| **Epochs** | 2 (frozen) + 3 (fine-tune) = 5 total | Up to 10 (early stopping) |

**Supported Classes (39):**  
`Apple___Apple_scab`, `Apple___Black_rot`, `Apple___Cedar_apple_rust`, `Apple___healthy`, `Background_without_leaves`, `Blueberry___healthy`, `Cherry___Powdery_mildew`, `Cherry___healthy`, `Corn___Cercospora_leaf_spot Gray_leaf_spot`, `Corn___Common_rust`, `Corn___Northern_Leaf_Blight`, `Corn___healthy`, `Grape___Black_rot`, `Grape___Esca_(Black_Measles)`, `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`, `Grape___healthy`, `Orange___Haunglongbing_(Citrus_greening)`, `Peach___Bacterial_spot`, `Peach___healthy`, `Pepper,_bell___Bacterial_spot`, `Pepper,_bell___healthy`, `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`, `Raspberry___healthy`, `Soybean___healthy`, `Squash___Powdery_mildew`, `Strawberry___Leaf_scorch`, `Strawberry___healthy`, `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Septoria_leaf_spot`, `Tomato___Spider_mites Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy`

*(See `rejected/class_names.txt` or `plant_disease.json` for full list with cause/cure metadata.)*

---

## 3. Project Structure

```
Minor Project/
├── Group 37 - Minor Project Code/
│   ├── plant_health_detection.ipynb      # Main training notebook (Colab)
│   ├── README.md                         # Original model setup instructions
│   └── Web Application Code/
│       ├── app.py                        # Flask inference server
│       ├── plant_disease.json            # Disease cause/cure lookup (39 entries)
│       ├── commands.txt                  # Minimal install: Flask, tensorflow, numpy
│       ├── templates/home.html           # Frontend template
│       ├── static/css/, static/js/       # Bootstrap assets
│       └── uploadimages/                 # Temporary upload storage
├── accepted/
│   ├── plant_health_detection_final.py   # Exported .py from Colab notebook
│   ├── plant_health_detection_final (1).ipynb  # Duplicate notebook
│   ├── plant_disease_detection_pipeline.svg    # Architecture diagram
│   └── ... (PDF reports, presentations)
├── rejected/
│   ├── class_names.txt                   # 39 class names (one per line)
│   ├── plant_health_mobilenetv2_model.keras    # Trained model (not in repo)
│   ├── plant_health_cnn_model.keras            # Trained model (not in repo)
│   ├── plant_health_detection_1.ipynb          # Earlier notebook version
│   └── ... (other model checkpoints, reports)
├── Web Application Code/                 # Duplicate of Group 37/.../Web Application Code/
└── ringki_das/                          # Unrelated sentiment analysis project
```

**Key files for reproduction:**
- Training: `Group 37 - Minor Project Code/plant_health_detection.ipynb` or `accepted/plant_health_detection_final (1).ipynb`
- Inference server: `Web Application Code/app.py` (or `Group 37 - Minor Project Code/Web Application Code/app.py`)
- Class names: `rejected/class_names.txt`
- Disease metadata: `Web Application Code/plant_disease.json`

---

## 4. Setup & Usage

### Prerequisites
- Python 3.8+
- TensorFlow 2.x
- Flask, NumPy, scikit-learn, seaborn, matplotlib, split-folders (for training notebook)

### Training (Colab / Local GPU)
```bash
# In notebook: run all cells sequentially
# 1. Downloads PlantVillage dataset from Mendeley (~2.5 GB)
# 2. Splits via split-folders (80/10/10)
# 3. Trains MobileNetV2 (5 epochs total)
# 4. Trains Custom CNN (up to 10 epochs with early stopping)
# 5. Evaluates both, prints comparison table, confusion matrices
# 6. Saves: plant_health_mobilenetv2_model.keras, plant_health_cnn_model.keras, class_names.txt
```

> **Note:** The notebook uses Colab-specific commands (`!wget`, `files.download`, Google Drive mount). For local execution, replace dataset download with manual download from [Mendeley](https://data.mendeley.com/datasets/tywbtsjrjv/1) and adjust paths.

### Inference (Flask Web App)

1. **Place model files** in `Web Application Code/models/`:
   ```
   Web Application Code/
   ├── models/
   │   ├── plant_health_mobilenetv2_model.keras
   │   ├── plant_health_cnn_model.keras
   │   └── class_names.txt
   ├── app.py
   └── plant_disease.json
   ```

2. **Install dependencies:**
   ```bash
   pip install Flask tensorflow numpy
   ```

3. **Run server:**
   ```bash
   cd "Web Application Code"
   python app.py
   ```

4. **Open browser** at `http://127.0.0.1:5000/`
   - Upload leaf image (PNG/JPG, ≤10 MB)
   - Select model: MobileNetV2 or Custom CNN
   - View: status (HEALTHY/DISEASED/UNRECOGNIZED), plant, condition, confidence, top-3 predictions, cause & cure

### Gradio Demo (in Notebook)
Run the last cell of the notebook (`demo.launch(share=True)`) for a shareable Gradio interface.

---

## 5. Limitations & Future Scope

| Area | Status |
|------|--------|
| **Dataset path** | Notebook downloads from Mendeley at runtime; no local copy in repo. Manual download required for offline/local training. |
| **Requirements file** | No `requirements.txt` or `environment.yml` — only `commands.txt` with 3 packages. Add `scikit-learn`, `seaborn`, `matplotlib`, `split-folders`, `gradio` for full notebook execution. |
| **Model weights** | `.keras` files not committed (too large). Must be re-trained or downloaded from external source (original README references a Google Drive link). |
| **Execution environment** | Notebook written for Google Colab (magic commands, `files.download`, Drive paths). Local scripts need path adjustments. |
| **Class imbalance** | Metrics use weighted averages; per-class performance varies (see confusion matrices in notebook). |
| **Background class** | `Background_without_leaves` included — web app handles it as "UNRECOGNIZED". |
| **MobileNetV2 vs CNN conclusion** | Differs between notebook versions: `Group 37/.../plant_health_detection.ipynb` claims **Custom CNN outperforms**; `accepted/plant_health_detection_final (1).ipynb` claims **MobileNetV2 outperforms**. Verify by re-running evaluation. |
| **Web app model loading** | `app.py` loads models at module import — will crash if `models/` missing. Add graceful fallback or health check endpoint. |

**Suggested improvements:**
- Add `requirements.txt` + `environment.yml` for reproducibility
- Provide a `download_models.py` script or document the Google Drive source
- Convert notebook to a modular `train.py` with CLI args (epochs, model choice, data path)
- Add validation for missing `models/` directory in Flask app
- Containerize with Docker for consistent deployment
- Extend to object detection (localize disease regions) or severity estimation

---

*Generated from repository inspection. No external metrics or features inferred.*
