import os
import torch
import shutil
from ultralytics import YOLO

def verify_cuda():
    """ Verifies if CUDA is available and prints the GPU details. """
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        print(f"[INFO] CUDA is AVAILABLE! Utilizing GPU: {device_name}")
        print(f"[INFO] Total GPUs detected: {device_count}")
        return 0  # 0 is strictly the first GPU
    else:
        print("[WARNING] CUDA is NOT available! Training will fall back to CPU, which is extremely slow.")
        print("[WARNING] Please assure you have installed the correct PyTorch with CUDA support if you have an NVIDIA GPU.")
        return 'cpu'

def train_model(data_yaml_path="data/helmet_dataset/data.yaml", model_type="yolov8s.pt", project_name="campus_violations", run_name="helmet_detection"):
    """
    Trains a YOLOv8 model using CUDA with proper validation and early stopping.
    """
    if not os.path.exists(data_yaml_path):
        print(f"\n[ERROR] Dataset YAML file not found at: {data_yaml_path}\n")
        print(">> Action Required:")
        print("   1. Download the YOLOv8 dataset format from Roboflow.")
        print("   2. Extract it to the specific path matching the data_yaml_path input.")
        print("   3. Ensure the paths inside the data.yaml file point correctly to its train/val images.\n")
        return

    # Clear previous failed runs to prevent workspace bloat
    temp_run_path = os.path.join("runs", "detect", project_name, run_name)
    if os.path.exists(temp_run_path):
        print(f"[INFO] Removing previous run directory: {temp_run_path} to start fresh.")
        try:
            shutil.rmtree(temp_run_path)
        except Exception as e:
            print(f"[ERROR] Could not remove {temp_run_path}: {e}")

    # Set compute device
    device = verify_cuda()

    # Load a pretrained YOLOv8 model (Small version is recommended for real-time accuracy vs speed)
    print(f"\n[INFO] Loading Pretrained Model: {model_type}...")
    model = YOLO(model_type)

    # Start Training
    print(f"\n[INFO] Starting Robust Training on {device}...")
    try:
        results = model.train(
            data=data_yaml_path,        # Path to dataset definitions
            epochs=100,                 # Maximum epochs
            patience=20,                # Early stopping: stop if no improvement for 20 epochs
            batch=16,                   # Batch size (reduce to 8 or 4 if CUDA Out of Memory occurs)
            imgsz=640,                  # Image size
            device=device,              # Compute unit (CUDA GPU: 0 / CPU: 'cpu')
            val=True,                   # Validate during training
            save=True,                  # Save best weights
            save_period=10,             # Save checkpoints every 10 epochs
            project=project_name,       # Tensorboard/Results project directory
            name=run_name,              # Run name
            exist_ok=True,              # Overwrite existing if it exists
            optimizer='auto',           # Auto-select best optimizer (AdamW usually)
            verbose=True,
            amp=True                    # Automatic Mixed Precision for faster GPU training and less VRAM
        )
        print(f"\n✅ Training Completed Successfully!")
    except Exception as e:
        print(f"\n❌ [CRITICAL ERROR] Training Failed: {e}")
        return

    # Benchmark and Validation
    print("\n-----------------------------------------------------------")
    print("[INFO] Starting Validation Benchmarking using the Best Weights...")
    print("-----------------------------------------------------------")
    
    # Reload the Best weights to benchmark it exactly
    best_weights_path = os.path.join("runs", "detect", project_name, run_name, "weights", "best.pt")
    if os.path.exists(best_weights_path):
        print(f"[INFO] Found Best Weights File: {best_weights_path}")
        best_model = YOLO(best_weights_path)
        
        # Run Validation
        metrics = best_model.val(data=data_yaml_path, device=device)
        
        print("\n\n📊 ==== FINAL BENCHMARK METRICS ====")
        print(f"Mean Average Precision 50-95 (mAP@0.5:0.95): {metrics.box.map:.4f}")
        print(f"Mean Average Precision 50 (mAP@0.5): {metrics.box.map50:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
        print("======================================\n")
        
        print("\n🎉 Model is ready for deployment in main.py!")
        print(f"👉 You can use it by setting: TrafficDetector(pt_model_path='{best_weights_path}')")
    else:
        print(f"[ERROR] Could not locate the best weights file at: {best_weights_path}")

if __name__ == "__main__":
    print("Welcome to the Smart Campus Traffic Model Trainer!\n")
    print("Which model do you want to train?")
    print("1. Campus Helmet Violation Model")
    print("2. License Plate Extraction Model")
    print("3. Custom Vehicles Model")
    
    # For automated execution simplicity, we define the variables manually instead of raw_input
    # To use this, configure these parameters dynamically
    
    # ------------------ CONFIGURE ME ------------------
    DATASET_YAML_PATH = "data/helmet_dataset/data.yaml"
    MODEL_TYPE        = "yolov8s.pt" # yolov8n.pt (Nano), yolov8s.pt (Small), yolov8m.pt (Medium)
    PROJECT_NAME      = "campus_models"
    RUN_NAME          = "helmet_v1"
    # --------------------------------------------------
    
    train_model(data_yaml_path=DATASET_YAML_PATH, model_type=MODEL_TYPE, project_name=PROJECT_NAME, run_name=RUN_NAME)
