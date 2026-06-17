"""
Run PPE detection on an image using the fine-tuned YOLOv8 model.

Model weights: https://huggingface.co/killuminati1/construction-ppe-yolov8

Usage:
    python inference.py --image path/to/image.jpg
    python inference.py --image path/to/image.jpg --output result.jpg --conf 0.4
"""

import argparse
from pathlib import Path

from ultralytics import YOLO
from huggingface_hub import hf_hub_download


MODEL_REPO = "killuminati1/construction-ppe-yolov8"
MODEL_FILE = "best.pt"


def load_model() -> YOLO:
    """Download (or use cached) weights from Hugging Face and load the model."""
    weights_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return YOLO(weights_path)


def run_inference(image_path: str, output_path: str, conf: float) -> None:
    model = load_model()
    results = model.predict(source=image_path, conf=conf)

    for result in results:
        annotated = result.plot()  # numpy array (BGR) with boxes drawn
        import cv2
        cv2.imwrite(output_path, annotated)

        print(f"Detections for {image_path}:")
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            confidence = float(box.conf[0])
            print(f"  {cls_name}: {confidence:.2f}")

    print(f"\nSaved annotated image to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PPE detection on an image.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--output", default="output.jpg", help="Path to save annotated output image"
    )
    parser.add_argument(
        "--conf", type=float, default=0.4, help="Confidence threshold (default: 0.4)"
    )
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    run_inference(args.image, args.output, args.conf)


if __name__ == "__main__":
    main()
