import cv2
import mediapipe as mp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from pathlib import Path
import sys

VIDEO_DIR = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/data/raw/S10')
OUT_DIR   = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/images')
MODEL_DIR = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/models/mediapipe')
OUT_DIR.mkdir(parents=True, exist_ok=True)
GENERATE_FIGURE_1 = False

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (11, 23), (12, 24),
    (0, 11), (0, 12),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

def create_landmarkers():
    face = FaceLandmarker.create_from_options(
        FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_DIR / 'face_landmarker.task')),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
    )
    hand = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_DIR / 'hand_landmarker.task')),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
        )
    )
    pose = PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_DIR / 'pose_landmarker.task')),
            running_mode=RunningMode.IMAGE,
        )
    )
    return face, hand, pose


FACE_LANDMARKER, HAND_LANDMARKER, POSE_LANDMARKER = create_landmarkers()

# ── helper: get middle frame from a video ──────────────────
def get_frame(video_path, fraction=0.45):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * fraction))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# ── helper: run MediaPipe and draw all 4 streams ───────────
def _to_px(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)


def _draw_points(image, landmarks, color, radius=2, step=1):
    height, width = image.shape[:2]
    for index, landmark in enumerate(landmarks[::step]):
        x, y = _to_px(landmark, width, height)
        cv2.circle(image, (x, y), radius, color, -1, lineType=cv2.LINE_AA)


def _draw_connections(image, landmarks, connections, color, thickness=2):
    height, width = image.shape[:2]
    for start, end in connections:
        if start >= len(landmarks) or end >= len(landmarks):
            continue
        x1, y1 = _to_px(landmarks[start], width, height)
        x2, y2 = _to_px(landmarks[end], width, height)
        cv2.line(image, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)


def _draw_face(image, landmarks):
    _draw_points(image, landmarks, (212, 175, 55), radius=1, step=2)


def _draw_pose(image, landmarks):
    _draw_connections(image, landmarks, POSE_CONNECTIONS, (30, 120, 220), thickness=3)
    _draw_points(image, landmarks, (30, 120, 220), radius=4)


def _draw_hand(image, landmarks, color):
    _draw_connections(image, landmarks, HAND_CONNECTIONS, color, thickness=3)
    _draw_points(image, landmarks, color, radius=4)


def annotate_frame(frame):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    face_results = FACE_LANDMARKER.detect(mp_image)
    hand_results = HAND_LANDMARKER.detect(mp_image)
    pose_results = POSE_LANDMARKER.detect(mp_image)

    out = frame.copy()

    # face mesh — gold, very thin
    if face_results.face_landmarks:
        _draw_face(out, face_results.face_landmarks[0])

    # body pose — blue
    if pose_results.pose_landmarks:
        _draw_pose(out, pose_results.pose_landmarks[0])

    # left hand — green
    if hand_results.hand_landmarks and hand_results.handedness:
        for landmarks, handedness in zip(hand_results.hand_landmarks, hand_results.handedness):
            label = handedness[0].category_name.lower() if handedness else ''
            if label == 'left':
                _draw_hand(out, landmarks, (0, 180, 80))

    # right hand — red
    if hand_results.hand_landmarks and hand_results.handedness:
        for landmarks, handedness in zip(hand_results.hand_landmarks, hand_results.handedness):
            label = handedness[0].category_name.lower() if handedness else ''
            if label == 'right':
                _draw_hand(out, landmarks, (210, 40, 40))

    return out, (face_results, hand_results, pose_results)

# ── helper: find one rep01 video for an expression ─────────
def find_video_rep1(expression_label):
    matches = list(VIDEO_DIR.glob(
        f'*__S10*__rep01__{expression_label}.mp4'))
    if matches:
        return matches[0]
    return None

# ── find any one video for Option 1 ───────────────────────
all_videos = list(VIDEO_DIR.glob('*.mp4'))
if not all_videos:
    print('ERROR: No mp4 files found in', VIDEO_DIR)
    sys.exit(1)

print(f'Found {len(all_videos)} videos in S10')
print('First few:', [v.name for v in all_videos[:5]])

# ═══════════════════════════════════════════════════════════
question_videos = list(VIDEO_DIR.glob('*__question.mp4'))
print(f'Found {len(question_videos)} question videos')
print('Question videos:', [v.name for v in question_videos])

# ═══════════════════════════════════════════════════════════
# FIGURE 2 — Option 2: 5 expression classes side by side
# ═══════════════════════════════════════════════════════════

print('\nGenerating Figure 2 (expression classes)...')

EXPRESSIONS = [
    ('neutral',  'Neutral'),
    ('happy',    'Happy'),
    ('sad',      'Sad'),
    ('negation', 'Negation'),
    ('question', 'Question'),
]

frames_expr = []
for keyword, label in EXPRESSIONS:
    v = find_video_rep1(keyword)
    if v:
        print(f'{label}: {v.name}')
        f = get_frame(v, fraction=0.45)
        if f is not None:
            ann, _ = annotate_frame(f)
            frames_expr.append((ann, label))
        else:
            print(f'WARNING: Could not read frame from {v.name}')
    else:
        print(f'WARNING: No rep01 video found for {keyword}')

if len(frames_expr) == 0:
    print('ERROR: No expression frames found')
    sys.exit(1)

n = len(frames_expr)
fig2, axes = plt.subplots(1, n, figsize=(4*n, 4.5))
if n == 1:
    axes = [axes]

for ax, (img, lbl) in zip(axes, frames_expr):
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(lbl, fontsize=13, fontweight='bold', pad=8)
plt.tight_layout(pad=0.5)
out2 = OUT_DIR / 'expression_classes.png'
fig2.savefig(str(out2), dpi=200, bbox_inches='tight',
             facecolor='white', edgecolor='none')
plt.close(fig2)
print('Saved:', out2)

print('\n=== DONE ===')
if GENERATE_FIGURE_1:
    print('Figure 1:', out1)
print('Figure 2:', out2)
print('Add these to your LaTeX images/ folder.')

FACE_LANDMARKER.close()
HAND_LANDMARKER.close()
POSE_LANDMARKER.close()
