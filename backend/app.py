"""
PostureAI – Python backend
Uses MediaPipe Tasks PoseLandmarker API (compatible with mediapipe >= 0.10.x)
Draws skeleton manually with OpenCV (no mp.solutions dependency).
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import base64
import math
import urllib.request
import os
from flask import Flask, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import time

app = Flask(__name__)
app.config['SECRET_KEY'] = 'posture_correction_secret'
CORS(app, origins="*")
# Use threading async mode (eventlet deprecated / conflicting with Python 3.14)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', ping_timeout=60)

# ─────────────────────────────────────────────────────────────
# Download pose model if needed
# ─────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_full.task")
MODEL_URL   = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("📥 Downloading PoseLandmarker model (~8 MB)…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✅ Model downloaded.")

ensure_model()

# ─────────────────────────────────────────────────────────────
# MediaPipe PoseLandmarker (Tasks API)
# ─────────────────────────────────────────────────────────────
base_options  = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
landmarker_opts = mp_vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False,
    num_poses=1,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.6,
    min_tracking_confidence=0.6,
    running_mode=mp_vision.RunningMode.VIDEO,
)

# MediaPipe Pose connections (hardcoded, same as mp.solutions.pose.POSE_CONNECTIONS)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
    # Extra connections for more accurate body coverage
    (11,24), (12,23), # Torso cross
    (7,11), (8,12),   # Neck to shoulders
    (0,9), (0,10)     # Nose to mouth
]

LM_COLOR   = (0, 255, 200)   # cyan-green for joints
CONN_COLOR = (160, 100, 255) # purple for bones

# Global state
camera_active = False
camera_thread = None

# ─────────────────────────────────────────────────────────────
# Posture Analysis Helpers
# ─────────────────────────────────────────────────────────────

def lm_to_px(lm, w, h):
    return [lm.x * w, lm.y * h]


def calculate_angle(a, b, c):
    """Calculate the angle between three points."""
    radians = math.atan2(c[1]-b[1], c[0]-b[0]) - math.atan2(a[1]-b[1], a[0]-b[0])
    angle = abs(math.degrees(radians))
    if angle > 180.0:
        angle = 360 - angle
    return angle

def analyze_posture(landmarks, w, h):
    """Analyse pose landmarks and return (overall_msg, issues_list, metrics_dict)."""
    issues  = []
    metrics = {}

    # MediaPipe Pose landmark indices
    NOSE           = 0
    LEFT_EAR       = 7
    RIGHT_EAR      = 8
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP       = 23
    RIGHT_HIP      = 24

    ls  = lm_to_px(landmarks[LEFT_SHOULDER],  w, h)
    rs  = lm_to_px(landmarks[RIGHT_SHOULDER], w, h)
    le  = lm_to_px(landmarks[LEFT_EAR],       w, h)
    re  = lm_to_px(landmarks[RIGHT_EAR],      w, h)
    lh  = lm_to_px(landmarks[LEFT_HIP],       w, h)
    rh  = lm_to_px(landmarks[RIGHT_HIP],      w, h)

    # 3D z-depth for advanced posture checks
    ls_z = landmarks[LEFT_SHOULDER].z
    rs_z = landmarks[RIGHT_SHOULDER].z
    lh_z = landmarks[LEFT_HIP].z
    rh_z = landmarks[RIGHT_HIP].z

    shoulder_width = abs(ls[0] - rs[0]) + 1e-6

    # ── 1. Shoulder Alignment ──────────────────────────────────
    shoulder_slope = abs(ls[1] - rs[1])
    shoulder_tilt  = (shoulder_slope / shoulder_width) * 100
    metrics['shoulder_slope_pct'] = round(float(shoulder_tilt), 1)

    if shoulder_tilt > 5:  # Strict accuracy threshold
        issues.append("Shoulders uneven – level them out")
        metrics['shoulder_status'] = 'bad'
    else:
        metrics['shoulder_status'] = 'good'

    # ── 2. Forward Head Posture ────────────────────────────────
    mid_shoulder   = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2]
    mid_ear        = [(le[0] + re[0]) / 2, (le[1] + re[1]) / 2]
    head_forward   = mid_ear[0] - mid_shoulder[0]
    head_ratio     = head_forward / shoulder_width
    metrics['head_forward_ratio'] = round(float(head_ratio), 3)

    if abs(head_ratio) > 0.10: # Stricter accuracy for head alignment
        issues.append("Head too far forward – pull chin back" if head_ratio > 0
                      else "Head tilted back – bring it forward slightly")
        metrics['head_status'] = 'bad'
    else:
        metrics['head_status'] = 'good'

    # ── 3. Spine / Torso Upright ───────────────────────────────
    mid_hip      = [(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2]
    torso_dx     = mid_shoulder[0] - mid_hip[0]
    torso_dy     = mid_shoulder[1] - mid_hip[1]
    torso_angle  = math.degrees(math.atan2(abs(torso_dx), abs(torso_dy) + 1e-6))
    metrics['torso_lean_deg'] = round(float(torso_angle), 1)

    if torso_angle > 8: # Stricter accuracy for back lean
        issues.append("Spine leaning – sit or stand upright")
        metrics['spine_status'] = 'bad'
    else:
        metrics['spine_status'] = 'good'

    # ── 4. Neck Tilt ───────────────────────────────────────────
    neck_dx    = mid_ear[0] - mid_shoulder[0]
    neck_dy    = mid_ear[1] - mid_shoulder[1]
    neck_angle = math.degrees(math.atan2(abs(neck_dx), abs(neck_dy) + 1e-6))
    metrics['neck_angle_deg'] = round(float(neck_angle), 1)

    if neck_angle > 15: # Stricter accuracy for neck side-tilt
        issues.append("Neck tilted sideways – keep head straight")
        metrics['neck_status'] = 'bad'
    else:
        metrics['neck_status'] = 'good'

    # ── 5. Rounded Shoulders (Slouching) ────────────────────────
    # Uses Z-coordinates to check if shoulders are hunched forward compared to hips
    avg_shoulder_z = (ls_z + rs_z) / 2
    avg_hip_z = (lh_z + rh_z) / 2
    z_diff = avg_hip_z - avg_shoulder_z
    metrics['shoulder_z_diff'] = round(float(z_diff), 3)

    if z_diff > 0.10: # Stricter check for hunching
        issues.append("Rounded shoulders – open chest and pull shoulders back")
        metrics['slouch_status'] = 'bad'
    else:
        metrics['slouch_status'] = 'good'

    # ── 6. Torso Twist (Asymmetry) ──────────────────────────────
    # Checks if one shoulder is twisted much further forward than the other
    shoulder_twist = abs(ls_z - rs_z)
    metrics['shoulder_twist'] = round(float(shoulder_twist), 3)
    
    if shoulder_twist > 0.08: # Stricter accuracy for body twist
        issues.append("Torso twisted – align shoulders squarely")
        metrics['twist_status'] = 'bad'
    else:
        metrics['twist_status'] = 'good'

    # ── Precise Score & Status ─────────────────────────────────
    status_keys = ['shoulder_status', 'head_status', 'spine_status', 'neck_status', 'slouch_status', 'twist_status']
    bad_count = sum(1 for k in status_keys if metrics.get(k) == 'bad')
    score = int(((len(status_keys) - bad_count) / len(status_keys)) * 100)
    metrics['score'] = score

    if not issues:
        overall = "Perfect posture! Keep it up 💪"
    elif score >= 80:
        overall = "Good posture, minor adjustments needed."
    elif score >= 50:
        overall = "Posture needs attention."
    else:
        overall = "Poor posture, please correct immediately!"
        
    return overall, issues, metrics


def draw_landmarks_on_frame(frame, mp_result):
    """Draw pose skeleton on the frame using plain OpenCV."""
    if not mp_result.pose_landmarks:
        return frame

    h, w = frame.shape[:2]
    landmarks = mp_result.pose_landmarks[0]

    # Pixel coordinates
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for a, b in POSE_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], CONN_COLOR, 3, cv2.LINE_AA)

    # Draw enhanced posture guides (Central Spine and Neck)
    if 11 < len(pts) and 12 < len(pts) and 23 < len(pts) and 24 < len(pts):
        mid_shoulder = ((pts[11][0] + pts[12][0]) // 2, (pts[11][1] + pts[12][1]) // 2)
        mid_hip = ((pts[23][0] + pts[24][0]) // 2, (pts[23][1] + pts[24][1]) // 2)
        # Spine line
        cv2.line(frame, mid_shoulder, mid_hip, (0, 165, 255), 4, cv2.LINE_AA)
        
        if 7 < len(pts) and 8 < len(pts):
            mid_ear = ((pts[7][0] + pts[8][0]) // 2, (pts[7][1] + pts[8][1]) // 2)
            # Neck line
            cv2.line(frame, mid_ear, mid_shoulder, (0, 165, 255), 4, cv2.LINE_AA)

    # Draw joints
    for pt in pts:
        cv2.circle(frame, pt, 6,  LM_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 8,  (0, 0, 0),  2, cv2.LINE_AA)  # outline

    return frame


# ─────────────────────────────────────────────────────────────
# Camera Loop
# ─────────────────────────────────────────────────────────────

def camera_loop():
    global camera_active

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        socketio.emit('error', {'message': 'Could not open camera. Is it connected?'})
        camera_active = False
        return

    frame_timestamp_ms = 0
    with mp_vision.PoseLandmarker.create_from_options(landmarker_opts) as landmarker:
        while camera_active:
            ret, frame = cap.read()
            if not ret:
                socketio.emit('error', {'message': 'Camera read failed'})
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert to MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 33   # ~30 fps

            posture_data = {
                'overall':  'No person detected',
                'issues':   [],
                'metrics':  {},
                'detected': False
            }

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]

                # Draw skeleton
                frame = draw_landmarks_on_frame(frame, result)

                overall, issues, metrics = analyze_posture(landmarks, w, h)
                posture_data = {
                    'overall':  overall,
                    'issues':   issues,
                    'metrics':  metrics,
                    'detected': True,
                }

                # HUD overlay
                score = metrics.get('score', 0)
                color = (0, 220, 120) if score >= 75 else (0, 165, 255) if score >= 50 else (0, 80, 255)
                cv2.putText(frame, f"Score: {score}/100", (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
                hud_txt = overall if not issues else f"{len(issues)} issue(s) detected"
                cv2.putText(frame, hud_txt, (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "No person detected", (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 255), 2, cv2.LINE_AA)

            # Encode frame → base64 JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_b64 = base64.b64encode(buffer).decode('utf-8')

            socketio.emit('frame', {'image': frame_b64, 'posture': posture_data})

            time.sleep(0.033)

    cap.release()
    camera_active = False
    socketio.emit('camera_stopped', {})


# ─────────────────────────────────────────────────────────────
# SocketIO Events
# ─────────────────────────────────────────────────────────────

@socketio.on('start_camera')
def handle_start_camera():
    global camera_active, camera_thread
    if not camera_active:
        camera_active = True
        camera_thread = threading.Thread(target=camera_loop, daemon=True)
        camera_thread.start()
        emit('camera_started', {'status': 'Camera started'})

@socketio.on('stop_camera')
def handle_stop_camera():
    global camera_active
    camera_active = False
    emit('camera_stopped', {'status': 'Camera stopped'})

@socketio.on('disconnect')
def handle_disconnect():
    global camera_active
    camera_active = False


# ─────────────────────────────────────────────────────────────
# REST Endpoints
# ─────────────────────────────────────────────────────────────

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'camera_active': camera_active})


if __name__ == '__main__':
    print("🚀 PostureAI Backend → http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)
