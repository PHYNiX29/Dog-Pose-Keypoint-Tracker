# Ultralytics Dog Pose Estimation

This repository contains the training and inference pipeline for a custom Dog Pose Estimation model based on the Ultralytics YOLO architecture. This project serves as **Approach 4** in our broader dog behavior detection research, exploring the feasibility of keypoint detection for granular action recognition.

## Files in this Repository
- **`Methodology_Report.md`**: A comprehensive academic overview of all the different approaches tested during the research phase (ST-GCN, Kinematics, MobileNet+LSTM, and this Pose model).
- **`dog.ipynb`**: The interactive Jupyter notebook used to initiate the training pipeline.
- **`inference.py`**: A robust, production-ready inference script that handles headless environments safely.

## Training Details

### Dataset
The model was trained using the `dog-pose` dataset provided by Ultralytics.
- **Content**: Natively annotated images of domestic dogs with labeled skeletal keypoints (head, spine, limbs).
- **Format**: Ultralytics YOLO Pose YAML format.

### Training Configuration
- **Base Architecture**: `yolo11n-pose.pt` (Nano variant for high-speed edge processing).
- **Epochs**: 50
- **Image Size**: 640px
- **Environment**: GPU-Accelerated Docker Container (PyTorch / CUDA 12.3).

## Running Inference

The provided `inference.py` script is designed to be highly robust, especially when running inside Docker containers on Windows hosts.

### Features:
1. **Auto-Model Detection**: It automatically searches the current directory for the best available weights (e.g., `best (1).pt`, `best.pt`, or the `runs/` directory) so you don't have to hardcode the path.
2. **GUI Safety**: `cv2.imshow` popups can cause Segmentation Faults in Docker if X11 isn't configured correctly. The script automatically detects the `DISPLAY` environment variable and falls back to headless mode to prevent crashes, ensuring a video is always saved.

### Usage
Run the inference script from your terminal:
```bash
python inference.py your_video_file.mp4
```
*If you are running this inside our Docker container and want to see the live pop-up, ensure VcXsrv is running with "Disable access control" checked, and pass `-e DISPLAY=host.docker.internal:0`.*

## Demo Output

You can view the processed inference result showing the tracked pose keypoints directly below:

[![Inference Result](https://img.shields.io/badge/View-Demo_Video-blue)](runs/pose/predict-4/test.avi)
*(Note: Video is in AVI format as outputted by OpenCV. Download to play if your browser does not support native playback).*
