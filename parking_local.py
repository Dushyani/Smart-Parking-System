import argparse
import json
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon

# Set this BEFORE importing inference. Keep downloaded weights across restarts.
os.environ.setdefault(
    "MODEL_CACHE_DIR",
    str((Path(__file__).parent / "model_cache").resolve())
)
from inference import get_model

REFERENCE_W, REFERENCE_H = 864, 496
VEHICLES = {"car", "truck", "bus", "motorcycle"}
CONFIDENCE = 0.30
STRADDLE_THRESHOLD = 0.20  # current saved Workflow setting
PERSISTENCE_FRAMES = 24
MAX_STATIONARY_DRIFT_PX = 8.0


def load_slots(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data["reference_size"] != [REFERENCE_W, REFERENCE_H]:
        raise ValueError("Unexpected polygon reference size.")
    if len(data["slots"]) != 42:
        raise ValueError(f"Expected 42 slots; got {len(data['slots'])}.")
    return {name: Polygon(points) for name, points in data["slots"].items()}, data["slots"]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-6)


def place_vehicle(box, polygons):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    
    # Anchor proxy where the tires touch the ground
    gy = y2 - 0.02 * height  
    
    # Create two precise point checks (Left Tire zone and Right Tire zone)
    left_tire = Point(cx - 0.15 * width, gy)
    right_tire = Point(cx + 0.15 * width, gy)

    primary = None
    pair = ()
    detected_slots = set()

    # Check which slots contain either of the tire points
    for name, poly in polygons.items():
        if poly.contains(left_tire) or poly.contains(right_tire):
            detected_slots.add(name)
        if poly.contains(Point(cx, gy)):
            primary = name

    # If the vehicle points span across exactly two different slots, it's straddling!
    if len(detected_slots) == 2:
        pair = tuple(sorted(list(detected_slots)))
        if not primary:
            primary = pair[0]
            
    return (cx, gy), primary, pair

def detect(model, frame):
    # Roboflow Inference runs the model in this Python process.
    response = model.infer(frame)[0]
    found = []
    for p in response.predictions:
        label = getattr(p, "class_name", None)
        if label is None:
            label = getattr(p, "class", None)
        if label not in VEHICLES or float(p.confidence) < CONFIDENCE:
            continue
        box = (
            float(p.x - p.width / 2),
            float(p.y - p.height / 2),
            float(p.x + p.width / 2),
            float(p.y + p.height / 2),
        )
        found.append((box, label))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="Path to video file; omit for webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--slots", default="slots.json")
    args = parser.parse_args()

    polygons, raw_points = load_slots(args.slots)
    model = get_model(model_id="rfdetr-nano")
    capture = cv2.VideoCapture(args.video if args.video else args.camera)
    if not capture.isOpened():
        raise RuntimeError("Cannot open video/camera.")

    # This minimal matcher approximates continuity; ByteTrack is more robust.
    tracks = {}  # id -> {"box": ..., "history": deque(...)}
    next_id = 1
    frame_index = 0
    try:
        while True:
            ok, source = capture.read()
            if not ok:
                break
            frame_index += 1
            if (source.shape[1], source.shape[0]) != (REFERENCE_W, REFERENCE_H):
                print("Warning: resizing input to the original polygon grid; "
                      "verify alignment for this camera.", end="\r")
            frame = cv2.resize(source, (REFERENCE_W, REFERENCE_H))
            predictions = detect(model, frame)

            # Greedy one-to-one IoU assignment, without recycling track IDs.
            matches = []
            for ti, track in tracks.items():
                for di, (box, _) in enumerate(predictions):
                    score = iou(track["box"], box)
                    if score >= 0.30:
                        matches.append((score, ti, di))
            used_tracks, used_detections = set(), set()
            assignments = {}
            for _, ti, di in sorted(matches, reverse=True):
                if ti not in used_tracks and di not in used_detections:
                    assignments[di] = ti
                    used_tracks.add(ti)
                    used_detections.add(di)

            vehicles = []
            for di, (box, label) in enumerate(predictions):
                tid = assignments.get(di)
                if tid is None:
                    tid = next_id
                    next_id += 1
                    tracks[tid] = {"box": box, "history": deque(maxlen=24)}
                point, primary, pair = place_vehicle(box, polygons)
                tracks[tid]["box"] = box
                tracks[tid]["history"].append((point, pair, frame_index))

                hist = tracks[tid]["history"]
                confirmed = (
                    bool(pair)
                    and len(hist) == PERSISTENCE_FRAMES
                    and all(
                        old_pair == pair
                        and frame_index - old_frame == PERSISTENCE_FRAMES - 1 - j
                        and np.hypot(point[0] - old_point[0],
                                     point[1] - old_point[1])
                        <= MAX_STATIONARY_DRIFT_PX
                        for j, (old_point, old_pair, old_frame) in enumerate(hist)
                    )
                )
                vehicles.append((box, label, tid, primary, pair if confirmed else ()))

            # Drop tracks missing in this frame. This conservative rule
            # resets confirmation rather than carrying it through occlusions.
            for tid in list(tracks):
                if tid not in {v[2] for v in vehicles}:
                    del tracks[tid]

            occupied = set()
            blocked = set()
            for _, _, _, primary, confirmed_pair in vehicles:
                if primary:
                    occupied.add(primary)
                if confirmed_pair:
                    blocked.update(confirmed_pair)
                    occupied.update(confirmed_pair)

            for name, points in raw_points.items():
                color = ((0, 165, 255) if name in blocked else
                         (0, 0, 255) if name in occupied else (0, 200, 0))
                pts = np.array(points, dtype=np.int32)
                cv2.polylines(frame, [pts], True, color, 2)
                x, y = points[0]
                cv2.putText(frame, name, (x, max(16, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            for box, label, tid, _, confirmed_pair in vehicles:
                x1, y1, x2, y2 = map(int, box)
                color = (0, 165, 255) if confirmed_pair else (255, 120, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if confirmed_pair:
                    cv2.putText(frame, f"CHECK {confirmed_pair}", (x1, max(20, y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            print(json.dumps({
                "frame": frame_index,
                "occupied": sorted(occupied),
                "empty_count": 42 - len(occupied),
                "possible_double_parked_slots": sorted(blocked)
            }))
            cv2.imshow("Local parking prototype - q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
