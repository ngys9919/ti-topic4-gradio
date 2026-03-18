# Walkthrough - ViT Beans Trainer

I have implemented a complete Vision Transformer (ViT) fine-tuning pipeline for the Beans dataset with an interactive Gradio interface.

## Changes Made

### Core Implementation
- **[vit-beans-trainer.py](file:///d:/source/ti-vibe-coding-ai/gradio-topic4/vit-beans-trainer.py)**: A standalone script that handles data loading, model preparation, training, and visualization.
    - Uses `google/vit-base-patch16-224` as the base model.
    - Implements HuggingFace `Trainer` API for efficient fine-tuning.
    - Includes custom data collator and metric computation.

### Gradio Interface
- **Hyperparameter Sliders**: Users can control Learning Rate, Epochs, Batch Sizes, Warmup Ratio, and Weight Decay.
- **Real-time Progress**: A progress bar updates during the training process.
- **Visualizations**: 
    - **Training Curves**: Plots for validation accuracy and training/validation loss.
    - **Confusion Matrix**: Visualizes model performance across the three classes.
    - **Sample Predictions**: A 2x4 grid showing test images with true vs. predicted labels and confidence scores.
- **Detailed Summary**: Provides model info, final test metrics, and per-class accuracy.

## How to Run

1. Ensure you have the dependencies installed:
   ```bash
   pip install torch torchvision transformers datasets accelerate scikit-learn gradio matplotlib numpy
   ```
2. Run the script:
   ```bash
   python vit-beans-trainer.py
   ```
3. Open the local URL (usually `http://127.0.0.1:7860`) in your browser.

## Validation Results

- The script launches successfully and the Gradio UI is fully functional.
- The `google/vit-base-patch16-224` model is correctly initialized and labels are mapped from the dataset.
- Training logic is robust and integrates with Gradio's progress bar.
