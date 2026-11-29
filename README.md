# Surveillance & Computer Vision Toolkit

A modular Python-based Computer Vision Toolkit that combines four powerful computer vision workflows into one interactive application: **Image Processing, YOLO Object Detection, Video Motion & Tracking, and Optical Character Recognition (OCR).**

The toolkit provides both an interactive menu and command-line interface (CLI), allowing users to process images and videos, detect objects, analyze motion, and extract text. All processed results are automatically saved in the `outputs/` directory for further inspection.

---

## 🚀 Features

- **Image Processing Laboratory:** A 3×3 dashboard containing nine image-processing techniques, including grayscale conversion, histogram equalization, Canny edge detection, Otsu thresholding, connected components, HOG, LBP, and Haar Cascade face detection.
- **YOLO Object Detection:** Pretrained YOLO11-nano model for detecting objects in images with class labels and confidence scores.
- **Video Motion & Tracking:** Real-time video analysis using YOLO tracking, MOG2 background subtraction, foreground masking, and Farnebäck optical flow.
- **Optical Character Recognition (OCR):** Extracts printed text from images and videos using Tesseract OCR.
- **Headless Execution:** Supports server environments without a graphical display.
- **Dual Interface:** Provides an interactive numbered menu and command-line subcommands.
- **Automatic Output Management:** Saves processed images, videos, dashboards, and OCR text files in the `outputs/` folder.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Matplotlib | Image visualization and dashboards |
| Scikit-image | HOG and LBP feature extraction |
| Ultralytics YOLO11 | Object detection and tracking |
| PyTorch | Deep learning framework |
| Pytesseract | OCR integration |
| Pillow | Image handling |
| Tesseract OCR | Text recognition engine |

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd cvtool
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For CPU-only PyTorch installations:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install Tesseract OCR

Tesseract must be installed separately because Pytesseract is only its Python wrapper.

| Operating System | Installation |
|---|---|
| Windows | Install using the UB-Mannheim Tesseract installer |
| macOS | `brew install tesseract` |
| Ubuntu / Debian | `sudo apt install tesseract-ocr` |
| Fedora | `sudo dnf install tesseract` |

If necessary, configure the Tesseract executable using:

```bash
export TESSERACT_CMD=/usr/local/bin/tesseract
```

On Windows, configure the corresponding executable path.

---

## ▶️ How to Run

### Interactive Mode

Start the toolkit using:

```bash
python cvtool.py
```

The interactive menu provides four main modules:

```text
=== CV Toolkit ===

1. Image Laboratory
2. YOLO Detection
3. Video Motion / Tracking
4. OCR on Image
0. Exit

Select module:
```

### Command-Line Interface

**1. Image Processing**

```bash
python cvtool.py image path/to/photo.jpg
```

**2. YOLO Object Detection**

```bash
python cvtool.py detect path/to/photo.jpg
```

**3. Video Motion and Tracking**

```bash
python cvtool.py video sample.mp4 --tracking
```

**4. Webcam Processing with OCR**

```bash
python cvtool.py video 0 --tracking --ocr --headless
```

**5. OCR on an Image**

```bash
python cvtool.py ocr sign.png
```

For additional command options:

```bash
python cvtool.py --help
```

---

## 🔍 Project Modules

### 1. Image Processing Laboratory

Generates a 3×3 image-processing dashboard containing nine different computer vision techniques.

| Technique | Description |
|---|---|
| Resizing | Standardizes image dimensions to 640×480 |
| Grayscale | Converts BGR images into grayscale |
| Histogram Equalization | Improves image contrast |
| Canny Edge Detection | Identifies image boundaries |
| Otsu Thresholding | Performs automatic image binarization |
| Connected Components | Identifies and segments connected regions |
| HOG | Extracts Histogram of Oriented Gradients features |
| LBP | Analyzes Local Binary Pattern texture features |
| Haar Cascade | Detects human faces |

**Output:** `outputs/image_dashboard.png`

### 2. YOLO Object Detection

Uses the pretrained YOLO11-nano model to identify and classify objects in images.

**Key capabilities:**
- Object identification and localization.
- Bounding-box visualization.
- Class label generation.
- Confidence score reporting.

Example detection output:

```text
INFO  cat 0.91
INFO  sofa 0.44
```

**Output:** `outputs/objects.jpg`

The model weights (`yolo11n.pt`) are downloaded automatically by Ultralytics when required.

### 3. Video Motion Detection & Tracking

Combines multiple computer vision techniques into a 2×2 video-analysis dashboard.

| Technique | Purpose |
|---|---|
| YOLO Tracking | Object detection and persistent tracking IDs |
| MOG2 | Background subtraction and motion detection |
| Foreground Mask | Separates moving objects from the background |
| Farnebäck Optical Flow | Estimates dense motion between video frames |
| ByteTrack | Maintains object identities across frames |

Additional OCR functionality can extract text from every 30th video frame.

**Output files:**
- `outputs/processed_video.mp4`
- `outputs/video_ocr.txt`

### 4. Optical Character Recognition (OCR)

Extracts printed text from images using Tesseract OCR.

**Processing pipeline:**

1. Load the input image.
2. Convert the image into grayscale.
3. Apply Otsu thresholding.
4. Perform OCR using Tesseract.
5. Save extracted text into a `.txt` file.

The default OCR configuration uses page segmentation mode 11, suitable for sparse text.

**Output:** `outputs/ocr.txt`

---

## 📁 Project Structure

```text
cvtool/
│
├── cvtool.py
├── requirements.txt
├── README.md
│
├── inputs/
│   ├── astronaut.jpg
│   ├── cat.jpg
│   ├── ocr_sign.png
│   └── motion_demo.mp4
│
└── outputs/
    ├── image_dashboard.png
    ├── objects.jpg
    ├── processed_video.mp4
    ├── ocr.txt
    └── video_ocr.txt
```

The `inputs/` directory contains sample media, while `outputs/` stores generated results. Both directories can be created automatically by the application, but the required sample files must be provided.

---

## ⚙️ Configuration

The toolkit uses a centralized `Config` dataclass to manage its parameters.

```python
@dataclass
class Config:
    yolo_model: str = "yolo11n.pt"
    tracker_cfg: str = "bytetrack.yaml"
    process_size: tuple[int, int] = (640, 480)
    motion_min_area: int = 500
    mog_history: int = 500
    ocr_every_n_frames: int = 30
    ocr_psm: int = 11
```

These settings allow users to customize model selection, tracking, processing resolution, motion detection, and OCR frequency.

---

## ⚡ Performance Considerations

- YOLO inference performance depends on the CPU/GPU, image resolution, and hardware configuration.
- Optical flow is computationally intensive and may affect video processing speed.
- OCR processing can increase execution time, particularly for longer videos.
- Increasing the OCR frame interval can improve processing performance.
- MOG2 history can be adjusted depending on the video environment.

---

## 🛠️ Troubleshooting

| Problem | Possible Solution |
|---|---|
| Tesseract not found | Install Tesseract and configure its executable path |
| Cannot open image | Verify the image path and file format |
| Cannot open video | Check codec compatibility and video format |
| VideoWriter error | Try another supported codec such as MJPG |
| GUI errors on servers | Use the `--headless` option |
| Slow YOLO inference | Reduce resolution or use a suitable model |
| Dashboard appears distorted | Check the configured processing dimensions |

---

## 🔮 Future Improvements

Potential extensions include:

- Integration of additional YOLO models.
- Improved multi-object tracking.
- Real-time surveillance analytics.
- Face recognition capabilities.
- Advanced OCR and document understanding.
- Web-based dashboard for monitoring.
- Performance optimization for GPU and CPU environments.

---

## 📜 License

This project is licensed under the **MIT License**. You are free to use, modify, and distribute the project with appropriate attribution.

---

## 🙏 Acknowledgments

Special thanks to the developers and open-source communities behind:

- **OpenCV** – Image and video processing.
- **Ultralytics** – YOLO object detection and tracking.
- **PyTorch** – Deep learning framework.
- **Scikit-image** – Image feature extraction.
- **Tesseract OCR** – Optical character recognition.

---

**Developed as a Computer Vision project exploring image processing, object detection, motion analysis, tracking, and text recognition using Python.**

