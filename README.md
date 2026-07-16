# Deep Learning Classification Projects — Image & Text

This repository contains two end-to-end deep learning projects built with **TensorFlow/Keras** on **Google Colab (GPU)**:

1. **Image Classification** — Sign Language Detection across 38 classes using CNNs and transfer learning (MobileNetV2).
2. **Text Classification** — SMS Spam vs Ham detection using RNN/LSTM models with trainable and pretrained (GloVe) embeddings, plus a Gradio GUI for real-time predictions.

**Author:** Bishant Rajbanshi (Student ID: 2418795)

---

## Repository Structure

| File | Description |
|------|-------------|
| `2418795_BishantRajbanshi_Code_Image_Classification.ipynb` | Sign language image classification — baseline CNN, deeper regularized CNN, and fine-tuned MobileNetV2 |
| `2418795_BishantRajbanshi_Code_Text_Classification.ipynb` | SMS spam detection — SimpleRNN, stacked LSTM, and LSTM with pretrained GloVe embeddings + Gradio app |

---

## 📷 Notebook 1 — Image Classification (Sign Language Detection)

### Dataset
- **Sign Language Detection** dataset (loaded from Google Drive as a zip archive).
- **38 classes**, ~**10,792 valid images** after removing corrupt files.
- **80/20 train–validation split** (8,648 train / 2,144 validation images).

### Workflow
1. **Data loading & cleaning** — mount Google Drive, extract the dataset, detect and delete corrupt images with PIL verification.
2. **Exploratory analysis** — per-class image counts and distribution plots, sample image grids for all 38 classes.
3. **Preprocessing & augmentation** — `ImageDataGenerator` with rescaling to [0, 1], random rotations (±20°), and zoom (±20%).
4. **Part A: Training from scratch**
   - **Baseline CNN** — 3 convolutional blocks (32→64→128 filters) + dense layers (512→256→128) + softmax. ~13.1M parameters.
   - **Deeper CNN** — doubled conv layers per block with **BatchNormalization**, **Dropout**, and **L2 regularization** to combat overfitting; trained with EarlyStopping and ReduceLROnPlateau.
   - **Optimizer comparison** — Adam vs SGD on the deeper architecture (SGD: 83.1% vs Adam: 82.7% final val accuracy).
   - **Ablation study** — removing Dropout dropped validation accuracy from 83.2% to 80% and created an 18% train/val gap, confirming its role in controlling overfitting.
5. **Part B: Transfer learning (MobileNetV2)**
   - Two-phase training: **Phase 1** feature extraction (frozen ImageNet base, custom classification head), **Phase 2** fine-tuning (top 30 layers unfrozen at learning rate 1e-5 to avoid catastrophic forgetting).
6. **Evaluation** — classification reports, confusion matrices, training curves, and side-by-side comparison of all three models.

### Results

| Model | Validation Accuracy | Training Time |
|-------|--------------------:|--------------:|
| Baseline CNN (Part A) | 65.3% | ~1,176 s |
| Deeper CNN + Regularization (Part A) | 83.0% | ~1,890 s |
| **MobileNetV2 Fine-Tuned (Part B)** | **85.3%** | ~4,932 s |

**Key takeaways:** The baseline overfits badly (89% train vs 64% val). Depth alone doesn't help — regularization (BatchNorm + Dropout + L2) is what makes the deeper model generalize. Transfer learning wins overall because ImageNet features transfer well to hand-gesture recognition on a moderately sized dataset.

---

## 💬 Notebook 2 — Text Classification (SMS Spam Detection)

### Dataset
- **SMS Spam Collection** (`spamvsham.csv`, loaded from Google Drive) — binary labels: `ham` (0) / `spam` (1).
- **80/20 stratified train–test split** (1,115 test messages; class imbalance ~87% ham / ~13% spam).

### Workflow
1. **Text preprocessing** — contraction expansion, lowercasing, URL/mention/hashtag removal, special character removal, stopword removal, and lemmatization (NLTK).
2. **Exploratory analysis** — class distribution plots, word clouds and top-20 word frequencies for ham vs spam, message length distributions.
3. **Tokenization & padding** — Keras `Tokenizer` (vocab size 10,000, OOV token), sequence padding to the 95th-percentile message length.
4. **Three model architectures**
   - **Model 1: SimpleRNN** + trainable embedding (baseline).
   - **Model 2: Stacked LSTM** (64→32 units) + trainable embedding.
   - **Model 3: Stacked LSTM + pretrained GloVe Twitter-200 embeddings** (fine-tuned; chosen for its informal-language corpus, a good match for SMS text).
5. **Training** — binary cross-entropy + Adam, EarlyStopping and ReduceLROnPlateau callbacks.
6. **Evaluation & error analysis** — accuracy, classification reports, confusion matrices, and inspection of false positives/negatives with model confidence scores.
7. **Deployment** — an interactive **Gradio GUI** for real-time SMS classification with selectable model backends.

### Results

| Model | Parameters | Test Accuracy | Training Time |
|-------|-----------:|--------------:|--------------:|
| Model 1 — SimpleRNN | 650,369 | 97.22% | 9.77 s |
| Model 2 — Stacked LSTM | 686,529 | 98.30% | 5.97 s |
| **Model 3 — LSTM + GloVe** | 2,081,345 | **98.39%** | 4.23 s |

**Key takeaways:** Stacked LSTMs outperform SimpleRNN thanks to better long-range dependency handling. Pretrained GloVe Twitter embeddings edge out trainable embeddings, especially on spam recall (0.93 vs 0.88). Remaining errors occur mostly on borderline messages with ambiguous or deceptive language.

---

## 🚀 How to Run

Both notebooks are designed for **Google Colab** with GPU acceleration (T4 recommended):

1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. Enable GPU: `Runtime → Change runtime type → T4 GPU`.
3. Upload the datasets to your Google Drive:
   - Image notebook: `MyDrive/Dataset/Sign Language Detection.zip`
   - Text notebook: `MyDrive/Dataset/spamvsham.csv`
4. Run all cells (`Runtime → Run all`). The notebooks mount your Drive and handle extraction/loading automatically.

### Dependencies

Most libraries come preinstalled on Colab. The text notebook installs its extras in the first cell:

```bash
pip install gradio contractions wordcloud gensim nltk
```

Core stack: `tensorflow`, `keras`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `Pillow`.

---

## 🔮 Future Work

- Fine-tune transformer models (DistilBERT / RoBERTa) for the spam classifier.
- Address class imbalance with SMOTE or class weighting.
- Deploy the models as a REST API (FastAPI) or lightweight mobile app (the MobileNetV2 model is well suited for on-device inference).
