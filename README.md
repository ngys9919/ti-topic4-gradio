<div align="center">

# 🌿 ViT Beans Trainer

**Fine-tune a Vision Transformer on the Beans dataset to detect leaf diseases — interactively**

[![Gradio](https://img.shields.io/badge/Built%20with-Gradio-ff7c00?logo=gradio&logoColor=white)](https://gradio.app)
[![HuggingFace Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers)
[![PyTorch](https://img.shields.io/badge/Backend-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/ngys9919/vit-beans-trainer)
[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<br />

[**Try the Live Demo →**](https://huggingface.co/spaces/ngys9919/vit-beans-trainer)

</div>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎛️ **Hyperparameter Tuning** | Adjust learning rate, epochs, batch sizes, warmup ratio, and weight decay via intuitive sliders |
| 📊 **Rich Visualizations** | Training curves, confusion matrix, and a 2×4 sample predictions grid with confidence scores |
| 🤗 **HuggingFace Ecosystem** | Uses `Trainer` API, `AutoImageProcessor`, and `AutoModelForImageClassification` for seamless fine-tuning |
| 📈 **Real-Time Progress** | Live progress bar that updates at every training step |
| 🔬 **Test-Set Evaluation** | Automatic evaluation on the held-out test set with per-class accuracy breakdown |
| 🚀 **One-Click Deployment** | Deploy to Hugging Face Spaces with a single script |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Gradio Frontend                       │
│  ┌──────────────┐            ┌─────────────────────────┐ │
│  │ Config Panel  │           │     Results Panel        │ │
│  │ • LR          │  Click    │ • Training Curves        │ │
│  │ • Epochs      │ ────────▶ │ • Confusion Matrix       │ │
│  │ • Batch Sizes │           │ • Sample Predictions     │ │
│  │ • Warmup      │           │ • Training Summary       │ │
│  │ • Weight Decay│           │                          │ │
│  └──────────────┘            └─────────────────────────┘ │
├──────────────────────────────────────────────────────────┤
│           HuggingFace Transformers + Trainer API         │
│  ┌──────────────────────────────────────────────────┐    │
│  │  google/vit-base-patch16-224                      │    │
│  │  ViT Encoder (12 layers) → Classification Head    │    │
│  │  Pre-trained on ImageNet → Fine-tuned on Beans    │    │
│  └──────────────────────────────────────────────────┘    │
├──────────────────────────────────────────────────────────┤
│                    Beans Dataset                         │
│     3 Classes: angular_leaf_spot · bean_rust · healthy   │
│          ~1,000 images (train / val / test)              │
└──────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.14+ (or compatible version)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
# Clone the repository
git clone https://github.com/ngys9919/ti-topic4-gradio.git
cd ti-topic4-gradio

# Install dependencies with uv (recommended)
uv pip install -r requirements.txt

# Or with pip
pip install -r requirements.txt
```

### Run Locally

```bash
# Using uv
uv run vit-beans-trainer.py

# Or with Python directly
python vit-beans-trainer.py
```

Then open **http://127.0.0.1:7860** in your browser.

---

## 🎛️ Configurable Hyperparameters

| Parameter | Range | Default | Effect |
|-----------|-------|---------|--------|
| **Learning Rate** | 1e-6 – 1e-3 | 2e-5 | Controls step size during optimization |
| **Number of Epochs** | 1 – 10 | 3 | Total passes through the training data |
| **Train Batch Size** | 4 – 32 | 16 | Samples per training step |
| **Eval Batch Size** | 4 – 32 | 16 | Samples per evaluation step |
| **Warmup Ratio** | 0.0 – 0.3 | 0.1 | Fraction of total steps for LR warmup |
| **Weight Decay** | 0.0 – 0.3 | 0.01 | L2 regularization strength |

---

## 🧪 Suggested Experiments

| Experiment | Settings | What to Observe |
|------------|----------|-----------------|
| **Quick test** | 1 epoch, lr=2e-5, batch=16 | Fast training, decent accuracy |
| **Standard** | 3 epochs, lr=2e-5, batch=16 | Good accuracy (~95%+) |
| **Higher LR** | 3 epochs, lr=1e-4, batch=16 | May overshoot or converge faster |
| **Small batch** | 3 epochs, lr=2e-5, batch=4 | Slower, more gradient noise |
| **More regularization** | 3 epochs, lr=2e-5, decay=0.1, warmup=0.2 | More stable training |

---

## 📊 Visualizations

After training, the app generates three visualizations:

- **Training Curves** — Validation accuracy per epoch and training/validation loss over time
- **Confusion Matrix** — 3×3 matrix showing model performance across all bean leaf classes
- **Sample Predictions** — A 2×4 grid of test images with predicted vs true labels, color-coded (🟢 correct, 🔴 incorrect) with confidence scores

A detailed **Training Summary** is also displayed, including model info, final metrics, and per-class accuracy.

---

## 📁 Project Structure

```
ti-topic4-gradio/
├── vit-beans-trainer.py        # Main application (Gradio UI + training logic)
├── main.py                     # Entry point stub
├── deploy_to_hf.py             # Hugging Face Spaces deployment script
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project metadata
├── VIT-BEANS-TRAINER-GUIDE.md  # Step-by-step vibe coding guide
└── walkthrough.md              # Development walkthrough
```

---

## ☁️ Deploy to Hugging Face Spaces

1. **Get a Hugging Face token** with **Write** permissions from [Settings → Tokens](https://huggingface.co/settings/tokens)

2. **Update the token** in `deploy_to_hf.py`:
   ```python
   token = "hf_YOUR_TOKEN_HERE"
   ```

3. **Run the deployment script**:
   ```bash
   python deploy_to_hf.py
   ```

4. **Wait 3–5 minutes** for Hugging Face to build and serve the app.

> [!TIP]
> You can also deploy via the Hugging Face CLI:
> ```bash
> huggingface-cli login --token hf_YOUR_TOKEN_HERE
> huggingface-cli repo create vit-beans-trainer --type space --space-sdk gradio
> ```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | [Gradio](https://gradio.app) |
| **Deep Learning** | [HuggingFace Transformers](https://huggingface.co/docs/transformers) (Trainer API) |
| **Base Model** | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224) (pre-trained on ImageNet) |
| **Compute Backend** | [PyTorch](https://pytorch.org) |
| **Dataset** | [Beans](https://huggingface.co/datasets/beans) (HuggingFace Datasets) |
| **Visualization** | [Matplotlib](https://matplotlib.org) |
| **Metrics** | [scikit-learn](https://scikit-learn.org) (accuracy, confusion matrix) |
| **Hosting** | [Hugging Face Spaces](https://huggingface.co/spaces) |

---

## 📖 How It Was Built

This project was built using **vibe coding** — describing the desired application to an AI assistant and iteratively refining the output. See the full walkthrough in [`VIT-BEANS-TRAINER-GUIDE.md`](VIT-BEANS-TRAINER-GUIDE.md).

---

## 💡 Key Takeaways

1. **Transfer learning is powerful** — a pre-trained ViT achieves 95%+ accuracy on Beans with just 3 epochs of fine-tuning
2. **HuggingFace Trainer simplifies training** — handles the training loop, evaluation, checkpointing, and mixed precision automatically
3. **AutoImageProcessor ensures correct preprocessing** — each model expects specific image sizes, normalization values, and transforms
4. **Small datasets benefit most from fine-tuning** — the Beans dataset has only ~1,000 images, but pre-trained features make it work
5. **Vibe coding** lets you build sophisticated fine-tuning pipelines by describing what you want and iterating on the result

---

## 🤝 Contributing

Contributions are welcome! Here are some ideas:

- 🔒 Add a checkbox to **freeze the ViT backbone** and only train the classification head
- 🎨 Add **data augmentation** (random flip, color jitter)
- 🔍 Visualize **attention maps** from the last transformer layer
- 🔄 Add a dropdown to **switch between models** (vit-base, vit-small, deit-small)
- 📈 Add a **cosine learning rate scheduler** and show the LR curve
- 💾 Add a button to **export the fine-tuned model** as `.safetensors`

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- [Beans Dataset](https://huggingface.co/datasets/beans) — Bean leaf disease classification
- [Vision Transformer (ViT)](https://huggingface.co/google/vit-base-patch16-224) — Google's pre-trained ViT model
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — State-of-the-art NLP & CV
- [Gradio](https://gradio.app/) — ML web interfaces
- [Hugging Face Spaces](https://huggingface.co/spaces) — Free ML app hosting

---

<p align="center">
  Built with ❤️ using <b>Vibe Coding</b> — describe what you want, iterate, ship.
</p>
