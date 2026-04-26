import sys
import os
import glob
from ultralytics import YOLO

def find_best_model():
    # Priority 1: Specifically named file from Colab
    if os.path.exists("best (1).pt"):
        return "best (1).pt"
    # Priority 2: Standard best.pt in current folder
    if os.path.exists("best.pt"):
        return "best.pt"
    # Priority 3: Any .pt files in the current folder (excluding base models)
    pt_files = [f for f in glob.glob("*.pt") if "yolo" not in f.lower()]
    if pt_files:
        return pt_files[0]
    # Priority 4: Search in runs folder
    runs_best = glob.glob("runs/pose/train/weights/best.pt")
    if runs_best:
        return runs_best[0]
    # Fallback to base model
    return "yolo11n-pose.pt"

def main(video_path):
    model_path = find_best_model()
    print(f"--> Using model: {model_path}")
    
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        return

    print(f"--> Running inference on: {video_path}")
    
    # GUI Safety Logic
    # We only try to show the popup if DISPLAY is set.
    # However, even if DISPLAY is set, it might SegFault if the X-Server isn't ready.
    show_popup = os.environ.get("DISPLAY") is not None
    
    if show_popup:
        print("--> Attempting to show pop-up (requires VcXsrv with 'Disable Access Control')")
    else:
        print("--> Starting headlessly (no DISPLAY found).")

    # save=True ensures we always get an output even if the GUI crashes
    try:
        results = model(video_path, stream=True, show=show_popup, save=True)
        # Process the generator
        for r in results:
            pass
    except Exception as e:
        print(f"Inference interrupted or GUI failed: {e}")
        print("Attempting fallback to headless mode...")
        # Fallback to headless
        results = model(video_path, stream=True, show=False, save=True)
        for r in results:
            pass
            
    print("\n[DONE] Inference completed.")
    print("Check the 'runs/pose/predict/' directory for the saved output video.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run YOLO inference safely")
    parser.add_argument("source", nargs="?", default="test.mp4", help="Path to video file")
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        print(f"Error: Video file not found: {args.source}")
        sys.exit(1)
        
    main(args.source)
