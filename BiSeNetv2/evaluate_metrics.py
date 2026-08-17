#!/usr/bin/env python3
"""BiSeNetV2 quantitative evaluation on KITTI-Semantic."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from model.BiseNetv2 import BiSeNetV2
from utils.label import labels

NUM_CLASSES = 19
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle",
    "bicycle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate BiSeNetV2 with mIoU and quantitative metrics."
    )
    parser.add_argument("--root", type=Path, default=Path("../data_semantics"))
    parser.add_argument(
        "--weights", type=Path, default=Path("checkpoints/BiseNetv2_150.pth")
    )
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("evaluation_results")
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def load_model(weights: Path, device: torch.device):
    if not weights.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    model = BiSeNetV2(NUM_CLASSES)
    checkpoint = torch.load(weights, map_location="cpu")

    if isinstance(checkpoint, dict) and "bisenetv2" in checkpoint:
        state_dict = checkpoint["bisenetv2"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError("Unsupported checkpoint format.")

    state_dict = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    result = model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()
    return model, list(result.missing_keys), list(result.unexpected_keys)


def make_train_id_lut() -> np.ndarray:
    lut = np.full(256, 255, dtype=np.uint8)
    for label in labels:
        if 0 <= label.id < 256:
            lut[label.id] = (
                label.trainId if 0 <= label.trainId < NUM_CLASSES else 255
            )
    return lut


def get_file_pairs(root: Path, split: str) -> List[Tuple[Path, Path]]:
    image_dir = root / "training" / "image_2"
    label_dir = root / "training" / "semantic"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    images = sorted(image_dir.glob("*.png"))
    labels_ = sorted(label_dir.glob("*.png"))
    if not images:
        raise RuntimeError(f"No PNG images found in {image_dir}")
    if len(images) != len(labels_):
        raise RuntimeError(
            f"Image/label count mismatch: {len(images)} vs {len(labels_)}"
        )

    pairs = list(zip(images, labels_))
    for image_path, label_path in pairs:
        if image_path.stem != label_path.stem:
            raise RuntimeError(
                f"Filename mismatch: {image_path.name} vs {label_path.name}"
            )

    if split == "train":
        return pairs[:180]
    if split == "val":
        return pairs[180:]
    return pairs


def read_sample(image_path: Path, label_path: Path, lut: np.ndarray):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    semantic = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    if semantic is None:
        raise RuntimeError(f"Could not read label: {label_path}")
    if semantic.ndim == 3:
        semantic = semantic[:, :, 0]

    image = cv2.resize(image, (1024, 512), interpolation=cv2.INTER_LINEAR)
    semantic = cv2.resize(semantic, (1024, 512), interpolation=cv2.INTER_NEAREST)
    semantic = lut[semantic.astype(np.uint8)]

    tensor = torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1))
    ).float().div_(255.0).unsqueeze(0)
    return tensor, semantic


def update_confusion(confusion: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> None:
    valid = (gt >= 0) & (gt < NUM_CLASSES) & (pred >= 0) & (pred < NUM_CLASSES)
    encoded = NUM_CLASSES * gt[valid].astype(np.int64) + pred[valid].astype(np.int64)
    confusion += np.bincount(
        encoded, minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def calculate_metrics(confusion: np.ndarray):
    tp = np.diag(confusion).astype(np.float64)
    gt_pixels = confusion.sum(axis=1).astype(np.float64)
    pred_pixels = confusion.sum(axis=0).astype(np.float64)
    total = float(confusion.sum())
    union = gt_pixels + pred_pixels - tp

    iou = np.full(NUM_CLASSES, np.nan, dtype=np.float64)
    np.divide(tp, union, out=iou, where=union > 0)
    precision = safe_divide(tp, pred_pixels)
    recall = safe_divide(tp, gt_pixels)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)

    present_gt = gt_pixels > 0
    present_union = union > 0
    frequency = gt_pixels / total if total > 0 else np.zeros(NUM_CLASSES)

    overall = {
        "pixel_accuracy": float(tp.sum() / total) if total > 0 else 0.0,
        "mean_accuracy": float(np.mean(recall[present_gt])) if np.any(present_gt) else 0.0,
        "miou": float(np.nanmean(iou[present_union])) if np.any(present_union) else 0.0,
        "frequency_weighted_iou": float(np.nansum(frequency[present_gt] * iou[present_gt])),
        "macro_precision": float(np.mean(precision[present_gt])) if np.any(present_gt) else 0.0,
        "macro_recall": float(np.mean(recall[present_gt])) if np.any(present_gt) else 0.0,
        "macro_f1_dice": float(np.mean(f1[present_gt])) if np.any(present_gt) else 0.0,
        "valid_pixels": int(total),
        "classes_present_in_gt": int(present_gt.sum()),
    }
    per_class = {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1_dice": f1,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
    }
    return overall, per_class


def pct(value: float) -> str:
    return "-" if np.isnan(value) else f"{value * 100.0:.2f}"


def save_results(
    output_dir: Path,
    overall: Dict,
    per_class: Dict,
    confusion: np.ndarray,
    runtime: Dict,
    metadata: Dict,
    create_plot: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "class_id", "class_name", "IoU_percent", "precision_percent",
            "recall_percent", "F1_Dice_percent", "GT_pixels", "predicted_pixels"
        ])
        for class_id, class_name in enumerate(CLASS_NAMES):
            writer.writerow([
                class_id,
                class_name,
                pct(per_class["iou"][class_id]),
                pct(per_class["precision"][class_id]),
                pct(per_class["recall"][class_id]),
                pct(per_class["f1_dice"][class_id]),
                int(per_class["gt_pixels"][class_id]),
                int(per_class["pred_pixels"][class_id]),
            ])

    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["GT\\Pred"] + CLASS_NAMES)
        for class_name, row in zip(CLASS_NAMES, confusion):
            writer.writerow([class_name] + row.astype(np.int64).tolist())

    summary = {**metadata, **overall, **runtime}
    with (output_dir / "summary_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    lines = [
        "PointPainting / BiSeNetV2 quantitative evaluation",
        "=" * 62,
        f"Split                     : {metadata['split']}",
        f"Number of images          : {metadata['num_images']}",
        f"Device                    : {metadata['device']}",
        "",
        "[Segmentation quality]",
        f"Pixel Accuracy             : {overall['pixel_accuracy'] * 100:.2f}%",
        f"Mean Accuracy              : {overall['mean_accuracy'] * 100:.2f}%",
        f"mIoU                       : {overall['miou'] * 100:.2f}%",
        f"Frequency Weighted IoU     : {overall['frequency_weighted_iou'] * 100:.2f}%",
        f"Macro Precision            : {overall['macro_precision'] * 100:.2f}%",
        f"Macro Recall               : {overall['macro_recall'] * 100:.2f}%",
        f"Macro F1 / Dice            : {overall['macro_f1_dice'] * 100:.2f}%",
        f"Valid evaluated pixels     : {overall['valid_pixels']:,}",
        f"GT-present classes         : {overall['classes_present_in_gt']}/{NUM_CLASSES}",
        "",
        "[Efficiency]",
        f"Parameters                 : {runtime['parameters_million']:.3f} M",
        f"Average inference latency  : {runtime['latency_ms_per_image']:.2f} ms/image",
        f"Throughput                 : {runtime['fps']:.2f} FPS",
        f"Peak CUDA memory           : {runtime['peak_cuda_memory_mb']:.2f} MB",
        "",
        "[Per-class metrics]",
        f"{'ID':>2}  {'Class':<15} {'IoU':>8} {'Prec.':>8} {'Recall':>8} {'F1/Dice':>9} {'GT pixels':>12}",
        "-" * 78,
    ]

    for class_id, class_name in enumerate(CLASS_NAMES):
        lines.append(
            f"{class_id:>2}  {class_name:<15} "
            f"{pct(per_class['iou'][class_id]):>7}% "
            f"{pct(per_class['precision'][class_id]):>7}% "
            f"{pct(per_class['recall'][class_id]):>7}% "
            f"{pct(per_class['f1_dice'][class_id]):>8}% "
            f"{int(per_class['gt_pixels'][class_id]):>12,}"
        )

    text = "\n".join(lines)
    (output_dir / "summary_metrics.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    if create_plot:
        try:
            import matplotlib.pyplot as plt

            row_sum = confusion.sum(axis=1, keepdims=True).astype(np.float64)
            normalized = np.divide(
                confusion,
                row_sum,
                out=np.zeros_like(confusion, dtype=np.float64),
                where=row_sum != 0,
            )
            fig, ax = plt.subplots(figsize=(14, 12))
            image = ax.imshow(normalized)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(np.arange(NUM_CLASSES))
            ax.set_yticks(np.arange(NUM_CLASSES))
            ax.set_xticklabels(CLASS_NAMES, rotation=60, ha="right")
            ax.set_yticklabels(CLASS_NAMES)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Ground-truth class")
            ax.set_title("Normalized confusion matrix")
            fig.tight_layout()
            fig.savefig(
                output_dir / "confusion_matrix_normalized.png",
                dpi=200,
                bbox_inches="tight",
            )
            plt.close(fig)
        except ImportError:
            print("[WARN] matplotlib not installed; PNG plot skipped.")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    root = args.root.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    pairs = get_file_pairs(root, args.split)
    if not pairs:
        raise RuntimeError(f"No images selected for split={args.split}")

    model, missing_keys, unexpected_keys = load_model(weights, device)
    lut = make_train_id_lut()

    print(f"Device     : {device}")
    print(f"Split      : {args.split}")
    print(f"Images     : {len(pairs)}")
    print(f"Checkpoint : {weights}")
    print(f"Output     : {output_dir}")

    if missing_keys:
        print(f"[WARN] Missing keys: {len(missing_keys)}; first: {missing_keys[:5]}")
    if unexpected_keys:
        print(f"[WARN] Unexpected keys: {len(unexpected_keys)}; first: {unexpected_keys[:5]}")

    first_input, _ = read_sample(pairs[0][0], pairs[0][1], lut)
    first_input = first_input.to(device, non_blocking=True)
    amp_enabled = bool(args.amp and device.type == "cuda")
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    with torch.inference_mode():
        for _ in range(max(args.warmup, 0)):
            with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
                _ = model(first_input)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_inference_seconds = 0.0

    with torch.inference_mode():
        for index, (image_path, label_path) in enumerate(pairs, start=1):
            input_tensor, gt = read_sample(image_path, label_path, lut)
            input_tensor = input_tensor.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()

            with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
                output = model(input_tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_inference_seconds += time.perf_counter() - started

            pred = output.argmax(dim=1).squeeze(0).cpu().numpy()
            update_confusion(confusion, gt, pred)
            print(
                f"\rEvaluating [{index:>3}/{len(pairs)}] {image_path.name}",
                end="",
                flush=True,
            )
    print()

    overall, per_class = calculate_metrics(confusion)
    num_images = len(pairs)
    latency_ms = total_inference_seconds / num_images * 1000.0
    fps = num_images / total_inference_seconds if total_inference_seconds > 0 else 0.0
    parameters = sum(parameter.numel() for parameter in model.parameters())
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda" else 0.0
    )

    runtime = {
        "parameters": int(parameters),
        "parameters_million": parameters / 1_000_000.0,
        "total_inference_seconds": total_inference_seconds,
        "latency_ms_per_image": latency_ms,
        "fps": fps,
        "peak_cuda_memory_mb": peak_memory_mb,
        "amp_enabled": amp_enabled,
    }
    metadata = {
        "split": args.split,
        "num_images": num_images,
        "device": str(device),
        "root": str(root),
        "weights": str(weights),
        "missing_checkpoint_keys": missing_keys,
        "unexpected_checkpoint_keys": unexpected_keys,
    }

    save_results(
        output_dir,
        overall,
        per_class,
        confusion,
        runtime,
        metadata,
        create_plot=not args.no_plot,
    )

    print("\nSaved files:")
    for path in sorted(output_dir.iterdir()):
        print(f" - {path}")


if __name__ == "__main__":
    main()
