# Methodology Report: Dog Behaviour and Threat Detection Pipeline

## 1. Project Overview
The objective was to build a robust, real-time "Dog Behaviour Detection" system capable of identifying emotional states (Happy, Sad, Angry, Relaxed) and aggressive "Threat" actions. The project evolved through multiple architectural approaches to overcome challenges regarding dataset availability, computational efficiency on edge devices, and detection granularity.

---

## 2. Approach 1: Keypoint-Based Action Recognition (ST-GCN)
### 2.1 Strategy
The initial approach utilized **Spatial-Temporal Graph Convolutional Networks (ST-GCN)**. This method modeled the dog's skeleton as a graph, where nodes represent keypoints (joints) and edges represent spatial connections, with a temporal dimension connecting the same joints across consecutive frames.
### 2.2 Model Architecture
- **Inference**: High-speed pose model for real-time keypoint extraction.
- **Temporal Analysis**: ST-GCN to classify sequences of keypoint skeletons into behavior categories.
### 2.3 Challenges & Transition Rationale
- **Dataset Requirements**: The primary reason for transitioning away from this approach was that ST-GCN requires a continuous, well-labelled *video frame dataset*, which was not readily available or sufficiently annotated for out-of-the-box training at the time.

---

## 3. Approach 2: Keypoint-Free Sequence Classification (MobileNetV3 + LSTM)
### 3.1 Strategy
To solve the video dataset annotation limitations of the ST-GCN approach, the project moved to a **CNN + LSTM** architecture. This allowed the system to operate directly on bounding box pixels across frames rather than relying on perfectly extracted skeleton sequences.
### 3.2 Model Architecture
- **Feature Extractor**: MobileNetV3 (Lightweight CNN) to extract visual features from each frame's cropped bounding box.
- **Temporal Modeling**: LSTM (Long Short-Term Memory) to process the sequence of features and classify the behavior (e.g., Angry vs. Relaxed) over time.

---

## 4. Approach 3: Bounding Box Kinematics (Zero-Training)
### 4.1 Strategy
To provide an immediate, training-free fallback specifically tailored for critical "Threat Detection," a kinematic-based approach was implemented based on raw physical movement.
### 4.2 Mathematical Heuristics
- **Tracking**: YOLOv11n (COCO) with persistent ID tracking.
- **Kinematics**: 
    - **Acceleration**: Triggered at **15.0 px/frame²** (detected via the last 10 frames of centroid history).
    - **Thrashing**: Detected via **Aspect Ratio Variance > 0.05**.
- **Spatial Logic**: Intersection of Dog and Person bounding boxes.

---

## 5. Approach 4: Custom Pose Estimation (Ultralytics YOLO Pose)
### 5.1 Strategy
To improve detection granularity and revisit the benefits of keypoints using a highly optimized, tightly integrated pipeline, the project utilized a custom-trained Ultralytics Pose Estimation architecture.
### 5.2 Training Configuration
- **Dataset**: `dog-pose` asset provided via Ultralytics, containing natively annotated images of dogs with labeled keypoints.
- **Model**: `yolo11n-pose.pt` / `yolo26n-pose.pt` base weights.
- **Training Parameters**: 50 epochs, image size 640px.
- **Optimization**: Exported to ONNX format to maximize deployment flexibility.

---

## 6. Datasets and Data Acquisition
The system was designed and validated using a multi-source data strategy to cover all required modalities:
- **TigDog Dataset**: Used for foundational dog posture and keypoint alignment.
- **Dog Emotion Dataset (Roboflow)**: A large-scale COCO-format dataset containing annotated frames of domestic dogs in varied emotional states.
- **Detection Dogs Dataset**: Used to fine-tune the basic detector for high-accuracy bounding boxes in cluttered environments.
- **Literature Reference Data**: Biological/kinematic insights were drawn from papers exploring "Domestic Dogs' Emotional Behavior" and "Stray Dogs' Behavior Detection in Urban Surveillance."

---

## 7. Technical Infrastructure
- **Containerization**: NVIDIA Docker (`nvcr.io/nvidia/pytorch:24.01-py3`).
- **Acceleration**: CUDA 12.3 / TensorRT for real-time edge hardware performance.
- **GUI Engine**: X11 Display forwarding to enable real-time visualization on host machines via VcXsrv.
