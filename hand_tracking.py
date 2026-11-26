import json
import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# typa shi config
MODEL = "hand_landmarker.task"
CAL_FILE = "hand_calibration.json"

CAM_INDEX = 0
CAM_W = 640
CAM_H = 480

ALPHA = 0.35  # lower = smoother - laggier
MAX_HANDS = 1

# (joint name, (a, b, c)), angle is measured at b
FINGERS = {
    "Thumb":  [("MCP", (1, 2, 3)), ("IP", (2, 3, 4))],
    "Index":  [("MCP", (0, 5, 6)), ("PIP", (5, 6, 7)), ("DIP", (6, 7, 8))],
    "Middle": [("MCP", (0, 9, 10)), ("PIP", (9, 10, 11)), ("DIP", (10, 11, 12))],
    "Ring":   [("MCP", (0, 13, 14)), ("PIP", (13, 14, 15)), ("DIP", (14, 15, 16))],
    "Pinky":  [("MCP", (0, 17, 18)), ("PIP", (17, 18, 19)), ("DIP", (18, 19, 20))],
}

# thumb IP goes in the DIP column so the panel looks ok
COLS = {"MCP": 105, "PIP": 165, "DIP": 225}
TOTAL_X = 290

PALM = [(5, 9), (9, 13), (13, 17), (0, 17)]

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
] + PALM

COLORS = {
    "Thumb": (255, 150, 0),
    "Index": (0, 255, 0),
    "Middle": (255, 255, 0),
    "Ring": (255, 0, 255),
    "Pinky": (0, 150, 255),
}
GREY = (200, 200, 200)

# landmark -> finger name, for coloring
OWNER = {}
for name, start in zip(FINGERS, (1, 5, 9, 13, 17)):
    for i in range(start, start + 4):
        OWNER[i] = name


# MATH (like trigomenrty shi)
def dist_3d(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def angle_3d(a, b, c):
    # angle at b, straight = 180
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])

    m1 = np.linalg.norm(v1)
    m2 = np.linalg.norm(v2)

    # points on top of each other, just say straight
    if m1 < 1e-8 or m2 < 1e-8:
        return 180.0

    cos = np.clip(np.dot(v1, v2) / (m1 * m2), -1.0, 1.0)
    return math.degrees(math.acos(cos))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def get_flexion(lms):
    # 0 = straight, 90 = right angle (180 minus the real angle)
    out = {}

    for finger, joints in FINGERS.items():
        out[finger] = {}
        for jname, (a, b, c) in joints:
            out[finger][jname] = 180.0 - angle_3d(lms[a], lms[b], lms[c])

    return out


def thumb_opp(lms):
    # thumb tip to pinky base / palm width, so hand size doesnt matter
    palm = dist_3d(lms[5], lms[17])

    if palm < 1e-8:
        return 0.0

    ratio = dist_3d(lms[4], lms[17]) / palm

    # numbers tuned by vibes
    return clamp((1.5 - ratio) / 1.2 * 100, 0, 100)


# making shi hella smoll
class Smoother:

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.prev = {}

    def update(self, key, val):
        if key not in self.prev:
            self.prev[key] = val
            return val

        new = self.alpha * val + (1 - self.alpha) * self.prev[key]
        self.prev[key] = new
        return new

    def reset(self):
        self.prev.clear()


# smoll dumbass shi
# open hand never reads exactly 0, so press O with a flat hand
# and we use that as the zero point
class ZeroCal:

    def __init__(self):
        self.offsets = {}
        self.load()

    @property
    def active(self):
        return bool(self.offsets)

    def apply(self, finger, joint, val):
        off = self.offsets.get(finger, {}).get(joint, 0.0)
        return max(0.0, val - off)

    def save(self):
        try:
            with open(CAL_FILE, "w") as f:
                json.dump({"offsets": self.offsets}, f, indent=4)
            print("Calibration saved.")
        except OSError as e:
            print("Could not save calibration:", e)

    def load(self):
        if not os.path.exists(CAL_FILE):
            return

        try:
            with open(CAL_FILE, "r") as f:
                data = json.load(f)

            loaded = {}
            for finger, joints in data.get("offsets", {}).items():
                if finger in FINGERS:
                    loaded[finger] = {j: float(v) for j, v in joints.items()}

            self.offsets = loaded

            if self.active:
                print("Calibration loaded.")

        except (OSError, ValueError, TypeError, AttributeError):
            print("Could not load calibration (file is cooked), starting fresh.")
            self.offsets = {}

    def set_zero(self, raw):
        self.offsets = {f: dict(j) for f, j in raw.items()}
        self.save()
        print("Zero point set. Open hand = 0 deg now.")

    def clear(self):
        self.offsets = {}

        if os.path.exists(CAL_FILE):
            try:
                os.remove(CAL_FILE)
            except OSError:
                pass

        print("Calibration cleared.")


# COOL AID SHI
def draw_hand(frame, lms, flex=None):
    h, w = frame.shape[:2]

    # convert once instead of every line
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]

    for s, e in BONES:
        color = GREY if (s, e) in PALM else COLORS.get(OWNER.get(e), GREY)
        cv2.line(frame, pts[s], pts[e], color, 2)

    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)

    if flex is None:
        return

    # angle numbers on the joints
    for finger, joints in FINGERS.items():
        for jname, (_, b, _) in joints:
            x, y = pts[b]
            txt = f"{flex[finger][jname]:.0f}"

            # black outline so you can read it on anything
            cv2.putText(frame, txt, (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(frame, txt, (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[finger], 1)


def draw_panel(frame, flex, opp, fps, ms, zeroed):
    font = cv2.FONT_HERSHEY_SIMPLEX

    # see through box
    over = frame.copy()
    cv2.rectangle(over, (0, 0), (370, 390), (25, 25, 25), -1)
    cv2.addWeighted(over, 0.8, frame, 0.2, 0, frame)

    cv2.putText(frame, "HAND TRACKING V3", (15, 30), font, 0.7, (255, 255, 255), 2)

    for col, x in COLS.items():
        cv2.putText(frame, col, (x, 60), font, 0.45, (180, 180, 180), 1)
    cv2.putText(frame, "TOTAL", (TOTAL_X, 60), font, 0.45, (180, 180, 180), 1)

    y = 95

    for finger, joints in flex.items():
        color = COLORS[finger]
        cv2.putText(frame, finger, (15, y), font, 0.55, color, 2)

        for col, x in COLS.items():
            if col in joints:
                cv2.putText(frame, f"{joints[col]:.0f}", (x + 5, y),
                            font, 0.55, (255, 255, 255), 1)
            else:
                # thumb has no PIP
                cv2.putText(frame, "-", (x + 8, y), font, 0.55, (110, 110, 110), 1)

        cv2.putText(frame, f"{sum(joints.values()):.0f}", (TOTAL_X + 5, y),
                    font, 0.55, color, 2)

        y += 42

    cv2.putText(frame, "deg | 0 = straight, 90 = right angle", (15, 300),
                font, 0.42, (150, 150, 150), 1)
    cv2.putText(frame, f"Thumb opposition: {opp:.0f}%", (15, 325),
                font, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f} | Processing: {ms:.1f} ms", (15, 352),
                font, 0.5, (255, 255, 255), 1)

    if zeroed:
        cv2.putText(frame, "ZEROED", (15, 378), font, 0.5, (0, 255, 0), 1)
    else:
        cv2.putText(frame, "NOT ZEROED (press O w/ open hand)", (15, 378),
                    font, 0.5, (0, 165, 255), 1)


# MAIN thing
def main():
    if not os.path.exists(MODEL):
        print(f"ERROR: can't find '{MODEL}' next to the script.")
        print("Grab hand_landmarker.task from the MediaPipe hand landmarker docs.")
        return

    smoother = Smoother(ALPHA)
    cal = ZeroCal()

    opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(CAM_INDEX)

    if not cap.isOpened():
        print("ERROR: Webcam not available.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    t0 = time.monotonic()
    prev_t = t0
    last_ts = -1
    fps = 0.0

    labels = True
    raw_now = None  # smoothed angles before zero offset, this is what O saves

    print()
    print("====================================")
    print("       HAND TRACKING V3")
    print("================================")
    print("O = Zero with OPEN flat hand")
    print("X = Clear ")
    print("T = angle label")
    print("R = Reset smoothing")
    print("Q = Quit")
    print("=========================")
    print()

    try:
        with vision.HandLandmarker.create_from_options(opts) as landmarker:

            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # mediapip requires stuff that go up
                ts = int((time.monotonic() - t0) * 1000)
                ts = max(ts, last_ts + 1)
                last_ts = ts

                p0 = time.perf_counter()
                result = landmarker.detect_for_video(img, ts)
                ms = (time.perf_counter() - p0) * 1000

                # smmoth fps (maybe enable DLLS)
                now = time.monotonic()
                inst = 1 / max(now - prev_t, 0.0001)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                prev_t = now

                raw_now = None

                if result.hand_landmarks and result.hand_world_landmarks:
                    screen = result.hand_landmarks[0]
                    world = result.hand_world_landmarks[0]

                    raw = get_flexion(world)

                    raw_now = {}
                    flex = {}

                    for finger, joints in raw.items():
                        raw_now[finger] = {}
                        flex[finger] = {}

                        for jname, val in joints.items():
                            sm = smoother.update(f"{finger}_{jname}", val)
                            raw_now[finger][jname] = sm
                            flex[finger][jname] = cal.apply(finger, jname, sm)

                    opp = smoother.update("opp", thumb_opp(world))

                    draw_hand(frame, screen, flex if labels else None)
                    draw_panel(frame, flex, opp, fps, ms, cal.active)

                else:
                    # resert if it forgot
                    smoother.reset()
                    cv2.putText(frame, "gng where is the hand", (100, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                cv2.putText(frame, "O: Zero | X: Clear | T: Labels | R: Reset | Q: Quit",
                            (10, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                cv2.imshow("MediaPipe Hand Tracking V3", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord("r"):
                    smoother.reset()
                    print("Smoothing reset.")
                elif key == ord("t"):
                    labels = not labels
                elif key == ord("x"):
                    cal.clear()
                elif key == ord("o"):
                    if raw_now is not None:
                        cal.set_zero(raw_now)
                    else:
                        print("bro show your hand")

    finally:
        # let go if cam go boom boom
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()