# Enhanced Disease Prediction System

Multi-modal deep learning for **symptom-based disease prediction**. Four complementary feature branches (contrastive encoder, graph attention network, hierarchical attention, structured symptoms) are fused by a neural network to classify **41 diseases** from patient-reported symptoms.

> **v2 of** [Predicting-Human-Diseases-from-Symptoms-Attention-Graph-Embeddings-and-Deep-Learning](https://github.com/Chaitali2004/Predicting-Human-Diseases-from-Symptoms-Attention-Graph-Embeddings-and-Deep-Learning), the baseline that used attention-weighted embeddings and SVD graph features with a dense network.

> ⚠️ **Disclaimer:** This is an academic project. It is **not** a medical device and must not be used for real diagnosis.

---

## Table of Contents

1. [Highlights](#highlights)
2. [Dataset](#dataset)
3. [Architecture](#architecture)
4. [Results](#results)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Outputs](#outputs)
8. [Project Structure](#project-structure)
9. [Limitations](#limitations)
10. [Future Work](#future-work)
11. [Author](#author)

---

## Highlights

- **Label-guided contrastive pre-training** (NT-Xent loss) of a symptom encoder with multi-head attention, trained on the training split only
- **Symptom graph + Graph Attention Network (3-layer GAT, 4 heads)** built from semantic similarity, body-system relations and co-occurrence
- **Hierarchical attention** at symptom level and symptom-pair ("phrase") level, weighted by symptom severity
- **Multi-modal fusion** with residual connections and top-k prediction
- **Explainability:** attention heatmaps, top predictive symptoms per disease, t-SNE of patient embeddings
- **Ablation study** that removes one branch at a time
- Train/test split is done **before** any feature, severity or graph fitting

---

## Dataset

| Property | Value |
|---|---|
| File | `DiseaseAndSymptoms.csv` |
| Records | 4,920 |
| Classes | 41 diseases |
| Columns | `Disease`, `Symptom_1` … `Symptom_17` |
| Split | 70% train (3,444) / 30% test (1,476), stratified, `random_state=42` |

The dataset is **not included** in this repository. It is the public Kaggle *Disease Symptom Prediction* dataset. Download it and place `DiseaseAndSymptoms.csv` somewhere on your machine, then set `DATA_PATH` (see [Usage](#usage)).

**Preprocessing:** missing symptoms are filled with `none`, then each patient becomes a list of symptoms. Symptom severity is derived from symptom frequency in the training set (quantile-binned into 1–5). It is **not** a clinical severity score.

---

## Architecture

```
Symptom list
   ├── Contrastive encoder (MLP + multi-head attention) ──► 64-d
   ├── Symptom graph → 3-layer GAT (4 heads) ───────────► 128-d
   ├── Hierarchical attention (symptom + pair level) ────► 100-d
   └── Structured top symptoms (multi-hot) ──────────────► 50-d
                         │
                  concat → 342-d
                         │
        Fusion network with residual connections
                         │
              Softmax over 41 diseases
```

| Branch | Output dim | What it does |
|---|---|---|
| Contrastive | 64 | Encoder pre-trained for 30 epochs with NT-Xent loss using disease labels from the training set, so same-disease patients cluster together |
| GNN | 128 | Symptom nodes (GloVe 50d) connected by a weighted graph; GAT propagates information between related symptoms. Patient vector is built from their symptom nodes. |
| Attention | 100 | Word-level and phrase-level attention over GloVe vectors, scaled by severity |
| Structured | 50 | Multi-hot encoding of the 50 most informative symptoms |

**Note on the GNN branch:** the GAT is used as a graph feature extractor with fixed (not separately trained) weights. The classifier on top is trained end to end on the fused features. Training the GAT jointly with the classifier is listed under [Future Work](#future-work).

**Training:** up to 100 epochs, Adam, early stopping and learning-rate reduction on plateau. Total parameters: **342,785** (see `performance_summary.txt`).

---

## Results

Evaluated on the held-out 30% test set (1,476 samples):

| Metric | Score |
|---|---|
| Test accuracy | **98.58%** |
| Top-3 accuracy | 99.80% |
| Top-5 accuracy | 99.80% |
| Weighted precision | 98.76% |
| Weighted recall | 98.58% |
| Weighted F1 | 98.60% |

Full numbers are in [`performance_summary.txt`](performance_summary.txt).

> **Please read:** this dataset is synthetic-style and contains many repeated symptom combinations, so identical records can appear in both train and test. High accuracy on this dataset does not imply real-world clinical performance.
> <!-- TODO: run `df.duplicated().sum()`, then re-evaluate after dropping duplicates and report that number here. -->

### Ablation study

Each row removes one branch and retrains.

| Model | Test accuracy |
|---|---|
| Full model | 98.58% |
| − Contrastive | _fill from your run_ |
| − GNN | _fill from your run_ |
| − Attention | _fill from your run_ |
| − Structured | _fill from your run_ |

### Visualizations

**Confusion matrix**

<img width="800" alt="Confusion matrix" src="https://github.com/user-attachments/assets/5c357267-e96b-49f2-baba-8a15cff79e69" />

**Attention heatmap**: which symptoms the model attends to for individual patients

<img width="800" alt="Attention heatmap" src="https://github.com/user-attachments/assets/c7e44ccb-34ee-4abe-88b6-4308d576c0d4" />

**t-SNE of patient embeddings**: patients colored by disease

<img width="800" alt="t-SNE visualization" src="https://github.com/user-attachments/assets/e828eac5-76c5-4dcc-9b6d-39b3d66cff19" />

**Top predictive symptoms per disease** (examples: AIDS, Tuberculosis)

<img width="400" alt="AIDS symptoms" src="https://github.com/user-attachments/assets/9c24b920-08ba-4959-958e-f991e08845bd" />
<img width="400" alt="Tuberculosis symptoms" src="https://github.com/user-attachments/assets/0a8c5885-3a25-4abe-9bec-a7d49bba11ed" />

---

## Installation

Requires **Python 3.9+**.

```bash
git clone https://github.com/Chaitali2004/Enhanced-Disease-Prediction-System-.git
cd Enhanced-Disease-Prediction-System-

python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

pip install pandas numpy matplotlib seaborn scikit-learn gensim tensorflow torch torch-geometric
```

The first run downloads the `glove-wiki-gigaword-50` embeddings (about 66 MB) through `gensim`.

---

## Usage

**1. Point the script to your data.** Open `code.py` and edit the paths at the top:

```python
DATA_PATH  = r"path/to/DiseaseAndSymptoms.csv"
TRAIN_PATH = r"path/to/DiseaseAndSymptoms_train.csv"   # created by the script
TEST_PATH  = r"path/to/DiseaseAndSymptoms_test.csv"    # created by the script
```

**2. Run the full pipeline** (preprocessing, pre-training, training, evaluation, plots, ablation):

```bash
python code.py
```

**3. Predict from new symptoms** (after the pipeline has run in the same session):

```python
predict_disease(["high_fever", "cough", "fatigue"], top_k=3)
```

Symptom names must match the dataset's spelling (for example `high_fever`, `skin_rash`).

---

## Outputs

Running the pipeline writes these files to the working directory:

| File | Description |
|---|---|
| `performance_summary.txt` | Dataset stats, parameters, final metrics |
| `1_training_accuracy.png`, `2_training_loss.png` | Training curves |
| `3_topk_accuracy.png` | Top-k accuracy |
| `4_confusion_matrix.png`, `4_confusion_matrix_full.png` | Confusion matrices |
| `5_perclass_performance.png` | Per-disease precision / recall / F1 |
| `6_tsne_visualization.png` | t-SNE of patient embeddings |
| `7_attention_heatmap.png` | Attention heatmap |
| `8_*_symptoms.png` | Top symptoms per disease |

---

## Project Structure

```
.
├── code.py                    # Full pipeline
├── performance_summary.txt    # Metrics from the reported run
└── README.md
```

---

## Limitations

- The dataset is small and contains repeated records, so accuracy is likely optimistic.
- "Severity" is estimated from symptom frequency, not from clinical data.
- The GAT branch uses fixed weights; it is not trained jointly with the classifier.
- Body-system relations in the graph are hand-defined.
- No validation on real patient or clinical data.

---

## Future Work

- Train the GAT jointly with the classifier
- Remove duplicate records and report de-duplicated results
- Validate on a larger, real-world dataset
- Add temporal symptom progression
- Package as a small web app (Streamlit / Flask)

---

## Author

**Chaitali Jain**, B.Tech student, AI & Data Science
Major Project

## License

MIT License © 2025 Chaitali Jain. See `LICENSE`.
