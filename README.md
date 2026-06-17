# PPE Detection — YOLOv8 (19 Classes)

A YOLOv8 object detection model fine-tuned to identify personal protective equipment (PPE) and safety-relevant objects on construction sites — covering both PPE presence (hard hats, vests, gloves) and PPE violations (no-helmet, no-vest, no-glove), plus site equipment like fire extinguishers and welding gear.

**Model weights & full training metrics:** [huggingface.co/killuminati1/construction-ppe-yolov8](https://huggingface.co/killuminati1/construction-ppe-yolov8)

## Why this exists

Most open PPE datasets cover 5–6 classes at most (hard hat, vest, person). None of the datasets I found covered the full range of PPE types and violation states needed for a real construction safety use case. So I combined multiple datasets (mostly from Roboflow, plus at least one other public source) into a single ~13,000-image training set spanning 19 classes, and fine-tuned YOLOv8 on the merged data.

## Classes

`Boots`, `Ear-Protection`, `Glass`, `Glove`, `Hard_hat`, `Mask`, `No-Boots`, `No-Ear-Protection`, `No-Glass`, `No-Glove`, `No-Helmet`, `No-Mask`, `No-Vest`, `Worker`, `Vest`, `Circular_Saw`, `Fire_Extinguisher`, `Fire_prevention_Net`, `Welding_Equipment`

## Results

| Metric | Value |
|---|---|
| mAP50 | ~0.76 |
| mAP50-95 | ~0.43 |
| Precision | ~0.81 |
| Recall | ~0.72 |

Trained for 60 epochs. Full curves, confusion matrices, and training config are on the [HuggingFace model page](https://huggingface.co/killuminati1/construction-ppe-yolov8).

**Known limitations:** Ear-Protection is underrepresented in the training data and underperforms relative to other classes. Some classes (Boots, No-Glove) show background false negatives rather than misclassification — the model occasionally misses detections rather than confusing them with another class. Training was stopped at 60 epochs while loss was still decreasing; more epochs on a larger/more balanced dataset would likely help.

## Example detections

![Example detection 1](examples/val_batch0_pred.jpg)
![Example detection 2](examples/val_batch1_pred.jpg)

## Usage

```bash
pip install -r requirements.txt
python inference.py --image path/to/your/image.jpg --output result.jpg
```

This downloads the weights from Hugging Face automatically (cached after first run) and saves an annotated copy of your image with bounding boxes and class labels.

```bash
python inference.py --image site_photo.jpg --conf 0.5
```

Adjust `--conf` to control the confidence threshold for detections (default 0.4).

## License

Apache 2.0.
