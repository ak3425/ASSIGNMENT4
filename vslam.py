import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

class VisualOdometry:
    def __init__(self, K, dist=None):
        """
        K: 3x3 camera intrinsic matrix
        dist: distortion coefficients
        """
        self.K = K
        self.dist = dist if dist is not None else np.zeros(5)
        self.orb = cv2.ORB_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.prev_frame = None
        self.prev_kp = None
        self.prev_des = None
        self.poses = [np.eye(4)]  # list of 4x4 pose matrices
        self.landmarks = []

    def detect_and_describe(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        return kp, des

    def match_features(self, des1, des2):
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)
        return good

    def estimate_pose(self, kp1, kp2, matches):
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        E, mask = cv2.findEssentialMat(pts1, pts2, self.K,
                                        method=cv2.RANSAC,
                                        prob=0.999, threshold=1.0)
        if E is None:
            return None, None, None
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, self.K, mask=mask)
        return R, t, mask

    def triangulate(self, kp1, kp2, matches, R, t, mask):
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        if mask is not None:
            pts1 = pts1[mask.ravel() == 1]
            pts2 = pts2[mask.ravel() == 1]

        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3,1))])
        P2 = self.K @ np.hstack([R, t])

        pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        pts3d = pts4d[:3] / pts4d[3]
        return pts3d.T

    def process_frame(self, frame):
        kp, des = self.detect_and_describe(frame)
        if self.prev_frame is None or des is None or self.prev_des is None:
            self.prev_frame = frame
            self.prev_kp = kp
            self.prev_des = des
            return self.poses[-1]

        matches = self.match_features(self.prev_des, des)
        if len(matches) < 8:
            self.prev_frame = frame
            self.prev_kp = kp
            self.prev_des = des
            return self.poses[-1]

        R, t, mask = self.estimate_pose(self.prev_kp, kp, matches)
        if R is None:
            return self.poses[-1]

        # Build new pose
        prev_pose = self.poses[-1]
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.ravel()
        new_pose = prev_pose @ np.linalg.inv(T)
        self.poses.append(new_pose)

        # Triangulate landmarks
        pts3d = self.triangulate(self.prev_kp, kp, matches, R, t, mask)
        self.landmarks.extend(pts3d.tolist())

        self.prev_frame = frame
        self.prev_kp = kp
        self.prev_des = des
        return new_pose

def run_on_kitti(sequence_path):
    """Run visual odometry on KITTI dataset sequence"""
    seq_path = Path(sequence_path)
    image_path = seq_path / 'image_0'
    calib_path = seq_path / 'calib.txt'
    gt_path = seq_path / 'poses.txt' if (seq_path / 'poses.txt').exists() else None

    # Load calibration
    with open(calib_path) as f:
        for line in f:
            if line.startswith('P0:'):
                vals = list(map(float, line.split()[1:]))
                K = np.array(vals).reshape(3, 4)[:3, :3]
                break

    vo = VisualOdometry(K)
    images = sorted(image_path.glob('*.png'))

    print(f'Processing {len(images)} frames...')
    estimated = []
    for i, img_path in enumerate(images[:200]):
        frame = cv2.imread(str(img_path))
        pose = vo.process_frame(frame)
        estimated.append(pose[:3, 3])
        if i % 20 == 0:
            print(f'Frame {i}/{min(200, len(images))}')

    estimated = np.array(estimated)

    # Load ground truth if available
    gt = None
    if gt_path and gt_path.exists():
        gt_poses = []
        with open(gt_path) as f:
            for line in f:
                vals = list(map(float, line.split()))
                T = np.array(vals).reshape(3, 4)
                gt_poses.append(T[:3, 3])
        gt = np.array(gt_poses[:200])

    # Plot trajectory
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(estimated[:, 0], estimated[:, 2], 'b-', label='Estimated')
    if gt is not None:
        plt.plot(gt[:, 0], gt[:, 2], 'r-', label='Ground Truth')
    plt.legend()
    plt.title('Camera Trajectory (top view)')
    plt.xlabel('X (m)')
    plt.ylabel('Z (m)')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(estimated[:, 1], label='Estimated Y')
    if gt is not None:
        plt.plot(gt[:, 1], label='GT Y')
    plt.legend()
    plt.title('Height over time')
    plt.xlabel('Frame')
    plt.ylabel('Y (m)')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('/workspaces/turtlebot-maze/kitti_trajectory.png', dpi=150)
    print('Trajectory saved to kitti_trajectory.png')
    return estimated, gt

def run_on_webcam():
    """Run visual odometry on webcam feed"""
    # Default webcam intrinsics (approximate)
    K = np.array([
        [800, 0, 320],
        [0, 800, 240],
        [0, 0, 1]
    ], dtype=np.float64)

    vo = VisualOdometry(K)
    cap = cv2.VideoCapture(0)
    poses = []

    print('Press Q to stop recording...')
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        pose = vo.process_frame(frame)
        poses.append(pose[:3, 3])

        # Draw features
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, _ = vo.orb.detectAndCompute(gray, None)
        frame_kp = cv2.drawKeypoints(frame, kp, None, color=(0,255,0))
        cv2.imshow('VSLAM - Press Q to stop', frame_kp)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return np.array(poses)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        estimated, gt = run_on_kitti(sys.argv[1])
        print(f'Processed {len(estimated)} frames')
    else:
        print('Usage: python3 vslam.py <kitti_sequence_path>')
        print('Running webcam demo instead...')
        poses = run_on_webcam()
        print(f'Captured {len(poses)} poses')
