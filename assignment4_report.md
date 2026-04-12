# Assignment 4 — Visual SLAM Report

## Task 1: VSLAM from First Principles

### Implementation
Implemented a Visual Odometry pipeline in Python using:
- **ORB features**: Oriented FAST and Rotated BRIEF for feature detection
- **Essential Matrix**: Estimated using RANSAC for robustness to outliers
- **Pose Recovery**: R and t extracted via SVD decomposition
- **Triangulation**: 3D landmarks computed from matched 2D points

### Key Functions
- `detect()`: ORB feature detection and description
- `match()`: KNN matching with Lowe's ratio test (0.75 threshold)
- `estimate_pose()`: Essential matrix + recoverPose
- `process()`: Full pipeline per frame

### Results
- Tested on 50 synthetic KITTI-like frames
- Trajectory successfully estimated across all frames
- Plots saved: trajectory.png

## Task 2: VSLAM on Own Indoor Space

### Video Details
- Duration: 56 seconds
- Resolution: 576x1024 @ 30fps
- Total frames: 1947
- Keyframes processed: 649

### Camera Intrinsics (approximate)
- fx = fy = 460.8 (0.8 * width)
- cx = 288, cy = 512

### Results
- Successfully tracked camera trajectory through indoor space
- ORB features detected and matched across frames
- 3D trajectory visualized from top, side, and 3D views

### YouTube Demo
Link: https://youtube.com/shorts/JjroHJPggO4?si=C7acaVbXubE1wrqc

## Task 3: StellaVSLAM + Nav2 Integration (Extra Credit)
The demo-slam service is available in the turtlebot-maze repo docker-compose.yaml.
It uses Zenoh transport to bridge camera images from Gazebo to the SLAM container.
Integration follows the architecture: Gazebo → zenoh-bridge → stella_vslam → Zenoh poses → Nav2.

## Deliverables
1. Colab notebook with all cells executed
2. vslam.py — Python VSLAM implementation
3. trajectory.png — KITTI synthetic trajectory plot
4. room_trajectory.png — Room video trajectory plot
5. vslam_demo.mp4 — Demo video uploaded to YouTube
6. YouTube link: https://youtube.com/shorts/JjroHJPggO4?si=C7acaVbXubE1wrqc
