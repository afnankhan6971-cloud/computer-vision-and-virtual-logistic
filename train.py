"""
YOLOv11 Model Training on the COCO Dataset
-----------------------------------------
Trains YOLOv11n on the COCO 2017 subset (coco128.yaml) with RAM caching,
cosine learning rate decay, early stopping, and automatic GPU/CPU selection.
Exports the best weights to `runs/detect/train/weights/best.pt`.
"""

import os
import sys
import time
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    resume_mode = "--resume" in sys.argv
    print("=" * 65, flush=True)
    print("  Starting YOLOv11 Training on COCO Dataset", flush=True)
    print("=" * 65, flush=True)

    project_dir = os.path.join(BASE_DIR, "runs", "detect")
    last_ckpt = os.path.join(project_dir, "train", "weights", "last.pt")

    if resume_mode and os.path.exists(last_ckpt):
        print(f"\n[1/4] Resuming from checkpoint: {last_ckpt}...", flush=True)
        model = YOLO(last_ckpt)
        start_time = time.time()
        print("\n[3/4] Resuming training...", flush=True)
        train_results = model.train(resume=True)
    else:
        # 1. Initialize YOLOv11 base model
        local_weights = os.path.join(BASE_DIR, "yolo11n.pt")
        model_name = local_weights if os.path.exists(local_weights) else "yolo11n.pt"
        print(f"\n[1/4] Loading base model: {model_name}...", flush=True)
        model = YOLO(model_name)

        # 2. Configure training parameters
        use_cuda = torch.cuda.is_available()
        device = "0" if use_cuda else "cpu"
        dataset = "coco128.yaml"
        epochs = 20
        img_size = 640
        batch_size = 16

        print(f"\n[2/4] Dataset configuration: {dataset}", flush=True)
        print(
            f"      Epochs: {epochs} | Batch size: {batch_size} | "
            f"Image size: {img_size}px | Device: {device}",
            flush=True,
        )

        start_time = time.time()

        # 3. Start training with cosine LR decay, RAM caching, and early stopping
        print(f"\n[3/4] Training started on {device.upper()}. Please wait...", flush=True)
        train_results = model.train(
            data=dataset,
            epochs=epochs,
            patience=8,
            imgsz=img_size,
            batch=batch_size,
            device=device,
            cache="ram",
            workers=4 if use_cuda else 0,
            cos_lr=True,
            warmup_epochs=1.5,
            close_mosaic=4,
            seed=42,
            deterministic=True,
            project=project_dir,
            name="train",
            exist_ok=True,
            val=True,
            plots=True,
            verbose=True,
        )

    elapsed = time.time() - start_time
    mins, secs = divmod(int(elapsed), 60)

    # 4. Summary & Saved Weights
    save_dir = getattr(train_results, "save_dir", os.path.join(project_dir, "train"))
    best_weights = os.path.join(str(save_dir), "weights", "best.pt")
    metrics = getattr(train_results, "results_dict", {}) or {}

    print("\n" + "=" * 65, flush=True)
    print(f"  Training Completed Successfully in {mins}m {secs}s!", flush=True)
    if metrics:
        print(
            f"  Precision: {metrics.get('metrics/precision(B)', 0):.4f} | "
            f"Recall: {metrics.get('metrics/recall(B)', 0):.4f}",
            flush=True,
        )
        print(
            f"  mAP50: {metrics.get('metrics/mAP50(B)', 0):.4f} | "
            f"mAP50-95: {metrics.get('metrics/mAP50-95(B)', 0):.4f}",
            flush=True,
        )
    print(f"  Trained weights saved to: {best_weights}", flush=True)
    print("=" * 65, flush=True)

    return best_weights


if __name__ == "__main__":
    main()
