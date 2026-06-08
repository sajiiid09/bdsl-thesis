import numpy as np
import cv2
import os
import glob

# CONFIG
NPZ_DIR = r'C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers'
OUTPUT  = r'C:/Users/T2430397/Downloads/BdSL-Thesis/docs/figures/landmark_extraction.png'
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# Canvas size
W, H = 900, 700
MARGIN = 80

# Colors BGR
C_BODY  = (220, 100,  50)   # blue
C_LHAND = ( 50, 180,  50)   # green
C_RHAND = ( 30, 100, 230)   # orange-red
C_FACE  = (180,  80, 180)   # purple

# LOAD ONE NPZ
files = glob.glob(os.path.join(NPZ_DIR, '*.npz'))
if not files:
    raise FileNotFoundError(f'No NPZ files found in {NPZ_DIR}')

# Pick a file with good landmarks (try a few)
chosen = None
for f in files[:20]:
    d = np.load(f, allow_pickle=False)
    # keys in these NPZs: 'pose_sequence', 'left_hand', 'right_hand', 'face', ...
    pose_seq = d['pose_sequence']    # (150,33,3)
    lh_seq   = d['left_hand']        # (150,21,3)
    rh_seq   = d['right_hand']       # (150,21,3)
    # pick middle frame with non-zero hands
    mid = pose_seq.shape[0] // 2
    if np.any(lh_seq[mid] != 0) and np.any(rh_seq[mid] != 0):
        chosen = f
        break

if chosen is None:
    chosen = files[0]

d = np.load(chosen, allow_pickle=False)
pose_seq = d['pose_sequence']
face     = d['face']
lh_seq   = d['left_hand']
rh_seq   = d['right_hand']
print('Using chosen NPZ (filename may contain non-ASCII characters)')

# Middle frame
FRAME = pose_seq.shape[0] // 2  # middle frame

# Extract landmarks for chosen frame
pose_lm = pose_seq[FRAME]   # (33,3)
lh_lm   = lh_seq[FRAME]      # (21,3)
rh_lm   = rh_seq[FRAME]      # (21,3)
face_lm = face[FRAME]        # (N,3)

#  CANVAS 
canvas = np.ones((H, W, 3), dtype=np.uint8) * 250

#  HELPERS 
def to_px(lm, all_lms):
    xs = all_lms[:,0]; ys = all_lms[:,1]
    xmin,xmax = xs.min(),xs.max()
    ymin,ymax = ys.min(),ys.max()
    xr = xmax-xmin if xmax!=xmin else 1
    yr = ymax-ymin if ymax!=ymin else 1
    px = int((lm[0]-xmin)/xr * (W-2*MARGIN) + MARGIN)
    py = int((lm[1]-ymin)/yr * (H-2*MARGIN-80) + MARGIN)
    return (px, py)

def draw_stream(canvas, lms, connections, color, radius=4, thickness=2):
    pts = [to_px(l, lms) for l in lms]
    for c in connections:
        if c[0]<len(pts) and c[1]<len(pts):
            cv2.line(canvas, pts[c[0]], pts[c[1]], color, thickness, cv2.LINE_AA)
    for p in pts:
        cv2.circle(canvas, p, radius, color, -1, cv2.LINE_AA)

# MediaPipe connection sets (simplified)
POSE_CONN = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28),(0,1),(1,2),(2,3),(3,7),
    (0,4),(4,5),(5,6),(6,8),(9,10)
]
HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

#  FACE OUTLINE (key contours only) 
FACE_OUTLINE = [
    10,338,297,332,284,251,389,356,454,323,361,
    288,397,365,379,378,400,377,152,148,176,
    149,150,136,172,58,132,93,234,127,162,21,
    54,103,67,109,10
]
face_pts = [to_px(face_lm[i], face_lm) for i in FACE_OUTLINE if i < len(face_lm)]
for i in range(len(face_pts)-1):
    cv2.line(canvas, face_pts[i], face_pts[i+1], C_FACE, 1, cv2.LINE_AA)

# Eye outlines
EYE_L = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33]
EYE_R = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398,362]
for eye in [EYE_L, EYE_R]:
    epts = [to_px(face_lm[i], face_lm) for i in eye if i < len(face_lm)]
    for i in range(len(epts)-1):
        cv2.line(canvas, epts[i], epts[i+1], C_FACE, 1, cv2.LINE_AA)

# Nose bridge
NOSE = [168,6,197,195,5,4,1,19,94,2]
npts = [to_px(face_lm[i], face_lm) for i in NOSE if i < len(face_lm)]
for i in range(len(npts)-1):
    cv2.line(canvas, npts[i], npts[i+1], C_FACE, 1, cv2.LINE_AA)

# Eyebrows
for brow in [[70,63,105,66,107],[336,296,334,293,300]]:
    bpts = [to_px(face_lm[i], face_lm) for i in brow if i < len(face_lm)]
    for i in range(len(bpts)-1):
        cv2.line(canvas, bpts[i], bpts[i+1], C_FACE, 1, cv2.LINE_AA)

#  DRAW STREAMS 
# Body
for c in POSE_CONN:
    if c[0]<33 and c[1]<33 and np.any(pose_lm[c[0]]!=0) and np.any(pose_lm[c[1]]!=0):
        p1 = to_px(pose_lm[c[0]], pose_lm)
        p2 = to_px(pose_lm[c[1]], pose_lm)
        cv2.line(canvas, p1, p2, C_BODY, 2, cv2.LINE_AA)
for i,l in enumerate(pose_lm):
    if np.any(l!=0):
        cv2.circle(canvas, to_px(l, pose_lm), 4, C_BODY, -1, cv2.LINE_AA)

# Hands
if np.any(lh_lm!=0):
    for c in HAND_CONN:
        p1=to_px(lh_lm[c[0]],lh_lm); p2=to_px(lh_lm[c[1]],lh_lm)
        cv2.line(canvas,p1,p2,C_LHAND,2,cv2.LINE_AA)
    for l in lh_lm:
        cv2.circle(canvas,to_px(l,lh_lm),3,C_LHAND,-1,cv2.LINE_AA)

if np.any(rh_lm!=0):
    for c in HAND_CONN:
        p1=to_px(rh_lm[c[0]],rh_lm); p2=to_px(rh_lm[c[1]],rh_lm)
        cv2.line(canvas,p1,p2,C_RHAND,2,cv2.LINE_AA)
    for l in rh_lm:
        cv2.circle(canvas,to_px(l,rh_lm),3,C_RHAND,-1,cv2.LINE_AA)

#  LEGEND 
legend = [
    (C_BODY,  'Body pose      33 landmarks   99D'),
    (C_LHAND, 'Left hand      21 landmarks   63D'),
    (C_RHAND, 'Right hand     21 landmarks   63D'),
    (C_FACE,  'Face mesh    478 landmarks  1,434D'),
]
font = cv2.FONT_HERSHEY_SIMPLEX
# Legend box background
cv2.rectangle(canvas, (10, H-130), (420, H-10), (240,240,240), -1)
cv2.rectangle(canvas, (10, H-130), (420, H-10), (180,180,180), 1)
for i,(col,label) in enumerate(legend):
    y = H-115 + i*27
    cv2.circle(canvas, (30, y), 7, col, -1, cv2.LINE_AA)
    cv2.putText(canvas, label, (48, y+5), font, 0.45, (40,40,40), 1, cv2.LINE_AA)

# Total dim label
cv2.putText(canvas, 'Total: 1,659D per frame  x  150 frames', 
    (W//2-180, H-15), font, 0.5, (80,80,80), 1, cv2.LINE_AA)

#  SAVE 
cv2.imwrite(OUTPUT, canvas, [cv2.IMWRITE_PNG_COMPRESSION, 0])
print(f'Saved: {OUTPUT}')
