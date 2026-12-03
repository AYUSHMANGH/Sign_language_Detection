# Sign Language Detection (YOLO11)

Real-time sign language detection built with **Ultralytics YOLO11n** and **OpenCV**, trained to detect the signs **`please`** and **`yes`**.

## Project Structure

```text
.
├── dataset/
│   ├── data.yaml          # Dataset config (2 classes: please, yes)
│   ├── train/             # 320 training images & YOLO labels
│   ├── val/               # 40 validation images & YOLO labels
│   └── test/              # 40 test images & YOLO labels
├── runs/detect/train/     # Training outputs and weights (best.pt)
├── test_images/           # Sample images for inference
├── train_test.ipynb       # Notebook for model training and image inference
├── detect_camera.py       # Real-time webcam detection script
└── requirements.txt       # Python dependencies
```

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/AYUSHMANGH/Sign_language_Detection.git
   cd Sign_language_Detection
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Real-Time Webcam Detection
Run `detect_camera.py` using the trained weights at `runs/detect/train/weights/best.pt`:
```bash
python detect_camera.py
```
- Press **`q`** to close the detection window.
- If detections are missed under different lighting or camera framing, try adjusting `conf` in `detect_camera.py` or fine-tuning on images captured from your webcam.

### 2. Training & Image Inference
Open and run `train_test.ipynb`:
- **Cell 1** trains `yolo11n.pt` on `dataset/data.yaml` (`epochs=50`, `patience=15`, `imgsz=640`) and saves outputs to `runs/detect/train/`.
- **Cell 2** runs inference on a sample image from `test_images/`.

### 3. Evaluate on the Test Split
```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
metrics = model.val(data="dataset/data.yaml", split="test")
print(f"mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")
```
