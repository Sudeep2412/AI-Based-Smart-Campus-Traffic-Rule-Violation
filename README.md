# AI-Based Smart Campus Traffic Rule Violation Detection 🚦

This project is an AI-powered automated traffic monitoring system built for campus environments. It monitors video feeds, detects vehicles, tracks them to estimate speed, identifies overspeeding violations, detects lack of helmets (via custom models), runs Automatic Number Plate Recognition (ANPR), and logs all violations into an SQLite database for the campus dashboard.

## Folder Structure

```
Smart Campus Traffic Rule Violation Detection/
├── src/
│   ├── detector.py          # YOLOv8 integration for object detection & tracking
│   ├── tracker.py           # DeepSORT/BoT-SORT logic (built into detector)
│   ├── speed_estimator.py   # Centroid displacement logic for velocity
│   ├── anpr.py              # License plate text extraction (EasyOCR)
│   └── database.py          # SQLite interface
│
├── dashboard/
│   └── app.py               # Streamlit application
│
├── data/                    # Datasets and test videos (Not tracked in version control)
├── evidence/                # Violation image captures (Not tracked in version control)
├── models/                  # Custom trained models (Not tracked in version control)
├── runs/                    # Training output (Not tracked in version control)
├── download_datasets.py     # Script to prep datasets for training
├── generate_paper_assets.py # Script for generating paper figures/graphs
├── main.py                  # The main application pipeline
├── requirements.txt         # Dependencies
├── research_paper.tex       # LaTeX source code for the research paper
└── violations.db            # Local database generated at runtime (Not tracked)
```

## Getting Started

### 1. Prerequisites
Make sure you have Python 3.8+ installed. It's recommended to create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Datasets & Test Videos
Run the following script to download the necessary datasets and sample videos for testing. Note: You might need to configure `kaggle.json` if downloading Kaggle datasets.
```bash
python download_datasets.py
```

### 4. Running the Main Pipeline (Detection & Inference)
To start the tracking pipeline on the sample video and log violations into the database:
```bash
python main.py
```
This script will process the video, perform object detection, track vehicle speeds, capture evidence frames in the `evidence/` folder, and record violations in `violations.db`.

### 5. Running the Monitoring Dashboard
To view the logged infractions, visualizations, and overall statistics, start the Streamlit dashboard:
```bash
cd dashboard
streamlit run app.py
```
Open your browser at `http://localhost:8501` to view the application.

## 🧠 Training Custom Violation Models

For the final system, the YOLO base prototype needs a specialized model to detect *Helmet usage* and *License plates specifically*.

1. Head to [Roboflow Universe](https://universe.roboflow.com) or use standard datasets.
2. Download datasets for `Motorcycles with Helmets` and `Vehicle License Plates` in **YOLOv8** format.
3. Place them in the `data/` directory.
4. To train the model:
   ```bash
   yolo task=detect mode=train data=data/custom.yaml model=yolov8n.pt epochs=100 imgsz=640
   ```
5. Once trained, pass the generated `runs/train/weights/best.pt` file to `TrafficDetector(pt_model_path="...")` in `main.py`.

## Generating Assets for the Research Paper
If you are modifying the research paper and need to regenerate the plots and architecture diagrams:
```bash
python generate_paper_assets.py
```
This will output the new `.png` files into the `paper_assets/` directory, ready to be embedded into the LaTeX compilation.
