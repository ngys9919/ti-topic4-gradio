import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    logging as hf_logging
)
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import gradio as gr
from PIL import Image
import io
import os

# Set logging to info
hf_logging.set_verbosity_info()

def train_model(learning_rate, num_epochs, train_batch_size, eval_batch_size, warmup_ratio, weight_decay, progress=gr.Progress()):
    # 1. Load Dataset
    progress(0, desc="Loading dataset...")
    dataset = load_dataset("beans")
    
    # Extract labels
    labels = dataset["train"].features["label"].names
    label2id = {label: str(i) for i, label in enumerate(labels)}
    id2label = {str(i): label for i, label in enumerate(labels)}
    
    # 2. Preprocessing
    progress(0.1, desc="Initializing model and processor...")
    model_checkpoint = "google/vit-base-patch16-224"
    image_processor = AutoImageProcessor.from_pretrained(model_checkpoint)
    
    def transform(example_batch):
        # Take a list of PIL images and turn them into pixel values
        inputs = image_processor([x for x in example_batch['image']], return_tensors='pt')
        # Don't forget to include the labels!
        inputs['label'] = example_batch['label']
        return inputs

    prepared_ds = dataset.with_transform(transform)

    def collate_fn(batch):
        return {
            'pixel_values': torch.stack([x['pixel_values'] for x in batch]),
            'labels': torch.tensor([x['label'] for x in batch])
        }

    # 3. Model
    model = AutoModelForImageClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    # 4. Metrics
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, predictions)}

    # 5. Training Arguments
    progress(0.2, desc="Setting up trainer...")
    training_args = TrainingArguments(
        output_dir="./vit-beans-trainer-results",
        report_to="none",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        remove_unused_columns=False,
    )

    # Custom Trainer to update progress bar
    class ProgressCallback:
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_local_process_zero:
                # Calculate progress based on steps
                current_progress = state.global_step / state.max_steps
                # We start at 0.2 and end at 0.8 for the training part
                scaled_progress = 0.2 + (current_progress * 0.6)
                progress(scaled_progress, desc=f"Training... Step {state.global_step}/{state.max_steps}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=prepared_ds["train"],
        eval_dataset=prepared_ds["validation"],
        tokenizer=image_processor,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[ProgressCallback()]
    )

    # 6. Train
    progress(0.2, desc="Starting training...")
    train_result = trainer.train()
    
    # 7. Evaluation & Visualization
    progress(0.8, desc="Evaluating on test set...")
    metrics = trainer.evaluate(prepared_ds["test"])
    
    # Get predictions for plots
    predictions_output = trainer.predict(prepared_ds["test"])
    preds = np.argmax(predictions_output.predictions, axis=-1)
    actuals = predictions_output.label_ids
    
    # Training Curves
    progress(0.9, desc="Generating plots...")
    history = trainer.state.log_history
    train_loss = [x['loss'] for x in history if 'loss' in x]
    eval_loss = [x['eval_loss'] for x in history if 'eval_loss' in x]
    eval_acc = [x['eval_accuracy'] for x in history if 'eval_accuracy' in x]
    epochs = [x['epoch'] for x in history if 'eval_accuracy' in x]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, eval_acc, label='Val Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot([x['epoch'] for x in history if 'loss' in x], train_loss, label='Train Loss')
    plt.plot(epochs, eval_loss, label='Val Loss')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    curves_buf = io.BytesIO()
    plt.savefig(curves_buf, format='png')
    curves_buf.seek(0)
    curves_img = Image.open(curves_buf)
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(actuals, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, cmap=plt.cm.Blues, xticks_rotation='vertical')
    cm_buf = io.BytesIO()
    plt.savefig(cm_buf, format='png', bbox_inches='tight')
    cm_buf.seek(0)
    cm_img = Image.open(cm_buf)
    plt.close()

    # Sample Predictions (2x4 Grid)
    test_indices = np.random.choice(len(dataset["test"]), 8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, idx in enumerate(test_indices):
        ax = axes[i // 4, i % 4]
        img = dataset["test"][int(idx)]["image"]
        label_idx = dataset["test"][int(idx)]["label"]
        
        # Get individual prediction
        inputs = image_processor(img, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        conf, pred_idx = torch.max(probs, dim=-1)
        
        pred_label = id2label[str(pred_idx.item())]
        true_label = id2label[str(label_idx)]
        color = 'green' if pred_idx.item() == label_idx else 'red'
        
        ax.imshow(img)
        ax.set_title(f"P: {pred_label}\nT: {true_label}\nConf: {conf.item():.2f}", color=color)
        ax.axis('off')
    
    samples_buf = io.BytesIO()
    plt.savefig(samples_buf, format='png')
    samples_buf.seek(0)
    samples_img = Image.open(samples_buf)
    plt.close()

    # Summary Text
    per_class_acc = ""
    for i, label in enumerate(labels):
        class_indices = (actuals == i)
        if class_indices.any():
            acc = accuracy_score(actuals[class_indices], preds[class_indices])
            per_class_acc += f"- {label}: {acc:.2%}\n"

    summary = f"""### Training Summary
**Model:** {model_checkpoint}
**Configuration:**
- Learning Rate: {learning_rate}
- Epochs: {num_epochs}
- Batch Size: {train_batch_size} (Train), {eval_batch_size} (Eval)
- Weight Decay: {weight_decay}
- Warmup Ratio: {warmup_ratio}

**Results on Test Set:**
- **Accuracy:** {metrics['eval_accuracy']:.2%}
- **Loss:** {metrics['eval_loss']:.4f}
- **Train Loss (Final):** {train_result.training_loss:.4f}

**Per-Class Accuracy:**
{per_class_acc}
"""

    progress(1.0, desc="Done!")
    return curves_img, cm_img, samples_img, summary

# Gradio Interface
with gr.Blocks(title="ViT Beans Trainer") as demo:
    gr.Markdown("# 🌿 ViT Beans Trainer")
    gr.Markdown("Fine-tune a Vision Transformer on the Beans dataset to detect leaf diseases.")
    
    with gr.Row():
        with gr.Column(scale=1):
            lr = gr.Slider(minimum=1e-6, maximum=1e-3, value=2e-5, step=1e-6, label="Learning Rate")
            epochs = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Number of Epochs")
            train_batch = gr.Slider(minimum=4, maximum=32, value=16, step=4, label="Train Batch Size")
            eval_batch = gr.Slider(minimum=4, maximum=32, value=16, step=4, label="Eval Batch Size")
            warmup = gr.Slider(minimum=0.0, maximum=0.3, value=0.1, step=0.05, label="Warmup Ratio")
            wd = gr.Slider(minimum=0.0, maximum=0.3, value=0.01, step=0.01, label="Weight Decay")
            train_btn = gr.Button("🚀 Start Fine-Tuning", variant="primary")
            
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("Training Curves"):
                    plot_curves = gr.Image(label="Loss & Accuracy")
                with gr.TabItem("Confusion Matrix"):
                    plot_cm = gr.Image(label="Confusion Matrix")
                with gr.TabItem("Sample Predictions"):
                    plot_samples = gr.Image(label="Test Samples (2x4)")
            
            output_summary = gr.Markdown(label="Training Summary")

    train_btn.click(
        fn=train_model,
        inputs=[lr, epochs, train_batch, eval_batch, warmup, wd],
        outputs=[plot_curves, plot_cm, plot_samples, output_summary]
    )

if __name__ == "__main__":
    demo.launch()
