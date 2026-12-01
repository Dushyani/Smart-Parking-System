import json
import math
import os
import secrets
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from parking_local import (
    PERSISTENCE_FRAMES,
    REFERENCE_H,
    REFERENCE_W,
    detect,
    load_slots,
    place_vehicle,
)


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
RESERVATION_MINUTES = 15
LIVE_CONFIRMATIONS = 5

app = Flask(__name__, instance_path=str(BASE_DIR / "instance"))
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
Path(app.instance_path).mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = Path(app.instance_path) / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATABASE = Path(app.instance_path) / "parking.sqlite3"

_inference_lock = threading.Lock()
_model = None
_live_pair_hits = {}
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-analysis")


def utc_now():
    return datetime.now(timezone.utc)


def get_db():
    connection = sqlite3.connect(DATABASE, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db():
    with get_db() as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lots (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                place TEXT NOT NULL,
                address TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS slots (
                lot_id INTEGER NOT NULL REFERENCES lots(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                points_json TEXT NOT NULL,
                PRIMARY KEY (lot_id, name)
            );
            CREATE TABLE IF NOT EXISTS occupancy (
                lot_id INTEGER NOT NULL,
                slot_name TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('free', 'occupied', 'violation')),
                updated_at TEXT NOT NULL,
                PRIMARY KEY (lot_id, slot_name),
                FOREIGN KEY (lot_id, slot_name) REFERENCES slots(lot_id, name)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS reservations (
                id INTEGER PRIMARY KEY,
                lot_id INTEGER NOT NULL,
                slot_name TEXT NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (lot_id, slot_name) REFERENCES slots(lot_id, name)
                    ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS reservations_slot_expiry
                ON reservations(lot_id, slot_name, expires_at);
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY,
                lot_id INTEGER NOT NULL REFERENCES lots(id) ON DELETE CASCADE,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                cleared_at TEXT
            );
            CREATE TABLE IF NOT EXISTS analysis_jobs (
                id TEXT PRIMARY KEY,
                lot_id INTEGER NOT NULL REFERENCES lots(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'done', 'failed')),
                progress REAL NOT NULL DEFAULT 0,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        if db.execute("SELECT COUNT(*) FROM lots").fetchone()[0] == 0:
            _, raw_slots = load_slots(BASE_DIR / "slots.json")
            cursor = db.execute(
                "INSERT INTO lots(name, place, address, created_at) VALUES (?, ?, ?, ?)",
                ("Prototype Parking Lot", "Demo Area", "First configured camera view",
                 utc_now().isoformat()),
            )
            lot_id = cursor.lastrowid
            for name, points in raw_slots.items():
                db.execute(
                    "INSERT INTO slots(lot_id, name, points_json) VALUES (?, ?, ?)",
                    (lot_id, name, json.dumps(points)),
                )
                db.execute(
                    "INSERT INTO occupancy(lot_id, slot_name, status, updated_at) "
                    "VALUES (?, ?, 'free', ?)",
                    (lot_id, name, utc_now().isoformat()),
                )


def csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(24)
    return session["csrf_token"]


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": csrf_token}


@app.before_request
def verify_csrf():
    if request.method != "POST":
        return None
    expected = session.get("csrf_token")
    supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
    if not expected or not supplied or not secrets.compare_digest(expected, supplied):
        abort(400, description="Security token expired. Refresh the page and try again.")
    return None


def current_user():
    user_id = session.get("user_id")
    if user_id is None:
        return None
    with get_db() as db:
        row = db.execute("SELECT id, email FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        session.clear()
        return None
    return dict(row)


@app.context_processor
def inject_user():
    return {"current_user": current_user()}


def require_user():
    user = current_user()
    if user is None:
        abort(401, description="Please sign in to continue.")
    return user


def expire_reservations(db):
    db.execute("DELETE FROM reservations WHERE expires_at <= ?", (utc_now().isoformat(),))


def get_lot_summary(db, lot_id):
    lot = db.execute("SELECT * FROM lots WHERE id = ?", (lot_id,)).fetchone()
    if lot is None:
        return None
    expire_reservations(db)
    rows = db.execute(
        """
        SELECT s.name, s.points_json,
               COALESCE(o.status, 'free') AS status,
               r.user_id AS reserved_by, r.expires_at
        FROM slots AS s
        LEFT JOIN occupancy AS o
          ON o.lot_id = s.lot_id AND o.slot_name = s.name
        LEFT JOIN reservations AS r
          ON r.lot_id = s.lot_id AND r.slot_name = s.name
         AND r.expires_at > ?
        WHERE s.lot_id = ?
        ORDER BY substr(s.name, 1, 1), CAST(substr(s.name, 2) AS INTEGER), s.name
        """,
        (utc_now().isoformat(), lot_id),
    ).fetchall()
    slots = []
    for row in rows:
        status = row["status"]
        if status == "free" and row["reserved_by"] is not None:
            status = "reserved"
        slots.append({
            "name": row["name"],
            "status": status,
            "points": json.loads(row["points_json"]),
            "reserved_by_me": row["reserved_by"] == session.get("user_id"),
            "expires_at": row["expires_at"],
        })
    counts = {name: 0 for name in ("free", "occupied", "violation", "reserved")}
    for slot in slots:
        counts[slot["status"]] += 1
    total = len(slots)
    occupied_count = counts["occupied"] + counts["violation"]
    return {
        "id": lot["id"],
        "name": lot["name"],
        "place": lot["place"],
        "address": lot["address"],
        "total": total,
        "free": counts["free"],
        "occupied": occupied_count,
        "reserved": counts["reserved"],
        "violations": counts["violation"],
        "occupancy_percent": round(occupied_count * 100 / total) if total else 0,
        "slots": slots,
    }


@app.route("/")
def index():
    if current_user() is None:
        return redirect(url_for("login"))
    return render_template("dashboard.html", reservation_minutes=RESERVATION_MINUTES)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or "@" not in email or len(email) > 254:
            flash("Enter a valid email address.", "error")
        elif len(password) < 8:
            flash("Use a password with at least 8 characters.", "error")
        else:
            try:
                with get_db() as db:
                    db.execute(
                        "INSERT INTO users(email, password_hash, created_at) VALUES (?, ?, ?)",
                        (email, generate_password_hash(password), utc_now().isoformat()),
                    )
                    user = db.execute(
                        "SELECT id FROM users WHERE email = ?", (email,)
                    ).fetchone()
                session.clear()
                session["user_id"] = user["id"]
                flash("Your account is ready.", "success")
                return redirect(url_for("index"))
            except sqlite3.IntegrityError:
                flash("An account with that email already exists.", "error")
    return render_template("auth.html", mode="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_db() as db:
            user = db.execute("SELECT id, password_hash FROM users WHERE email = ?",
                              (email,)).fetchone()
        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Email or password is incorrect.", "error")
        else:
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("index"))
    return render_template("auth.html", mode="login")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.get("/api/lots")
def search_lots():
    require_user()
    query = request.args.get("q", "").strip()
    with get_db() as db:
        if query:
            rows = db.execute(
                "SELECT id FROM lots WHERE name LIKE ? OR place LIKE ? OR address LIKE ? "
                "ORDER BY place, name LIMIT 50",
                (f"%{query}%", f"%{query}%", f"%{query}%"),
            ).fetchall()
        else:
            rows = db.execute("SELECT id FROM lots ORDER BY place, name LIMIT 50").fetchall()
        return jsonify([get_lot_summary(db, row["id"]) for row in rows])


@app.post("/api/lots")
def create_lot():
    require_user()
    lot_name = request.form.get("name", "").strip()
    place = request.form.get("place", "").strip()
    address = request.form.get("address", "").strip()
    map_file = request.files.get("slot_map")
    if not lot_name or not place or len(lot_name) > 100 or len(place) > 100:
        return jsonify(error="Enter a lot name and place (up to 100 characters each)."), 400
    if map_file is None or not map_file.filename:
        return jsonify(error="Upload a calibrated slot-map JSON file for this camera view."), 400
    try:
        slot_map = json.load(map_file)
        if not isinstance(slot_map, dict):
            raise ValueError("The map must be a JSON object.")
        if slot_map.get("reference_size") != [REFERENCE_W, REFERENCE_H]:
            raise ValueError(f"Map reference_size must be [{REFERENCE_W}, {REFERENCE_H}].")
        raw_slots = slot_map.get("slots")
        if not isinstance(raw_slots, dict) or not 1 <= len(raw_slots) <= 200:
            raise ValueError("The map must contain between 1 and 200 named slots.")
        from shapely.geometry import Polygon
        for name, points in raw_slots.items():
            if (
                not isinstance(name, str) or not name or len(name) > 32
                or not isinstance(points, list) or len(points) < 3
            ):
                raise ValueError(f"Slot {name!r} must have a name and at least three points.")
            if any(
                not isinstance(point, (list, tuple)) or len(point) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in point
                )
                or not 0 <= point[0] <= REFERENCE_W
                or not 0 <= point[1] <= REFERENCE_H
                for point in points
            ):
                raise ValueError(f"Slot {name!r} has invalid polygon coordinates.")
            polygon = Polygon(points)
            if not polygon.is_valid or polygon.area == 0:
                raise ValueError(f"Slot {name!r} has invalid polygon coordinates.")
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return jsonify(error=f"Invalid slot map: {exc}"), 400
    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO lots(name, place, address, created_at) VALUES (?, ?, ?, ?)",
            (lot_name, place, address[:200], utc_now().isoformat()),
        )
        lot_id = cursor.lastrowid
        for name, points in raw_slots.items():
            db.execute(
                "INSERT INTO slots(lot_id, name, points_json) VALUES (?, ?, ?)",
                (lot_id, name, json.dumps(points)),
            )
            db.execute(
                "INSERT INTO occupancy(lot_id, slot_name, status, updated_at) "
                "VALUES (?, ?, 'free', ?)",
                (lot_id, name, utc_now().isoformat()),
            )
        return jsonify(get_lot_summary(db, lot_id)), 201


@app.get("/api/lots/<int:lot_id>")
def lot_details(lot_id):
    require_user()
    with get_db() as db:
        lot = get_lot_summary(db, lot_id)
        if lot is None:
            abort(404, description="Parking lot not found.")
        alerts = db.execute(
            "SELECT id, message, created_at FROM alerts "
            "WHERE lot_id = ? AND cleared_at IS NULL ORDER BY id DESC LIMIT 10",
            (lot_id,),
        ).fetchall()
        job = db.execute(
            "SELECT id, status, progress, error FROM analysis_jobs "
            "WHERE lot_id = ? ORDER BY created_at DESC LIMIT 1",
            (lot_id,),
        ).fetchone()
    lot["alerts"] = [dict(row) for row in alerts]
    lot["job"] = dict(job) if job else None
    return jsonify(lot)


@app.post("/api/lots/<int:lot_id>/reserve")
def reserve_slot(lot_id):
    user = require_user()
    slot_name = request.json.get("slot") if request.is_json else request.form.get("slot")
    if not slot_name:
        return jsonify(error="Select a parking slot."), 400
    now = utc_now()
    expiry = now + timedelta(minutes=RESERVATION_MINUTES)
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        expire_reservations(db)
        slot = db.execute(
            "SELECT status FROM occupancy WHERE lot_id = ? AND slot_name = ?",
            (lot_id, slot_name),
        ).fetchone()
        if slot is None:
            return jsonify(error="Parking slot not found."), 404
        active = db.execute(
            "SELECT id FROM reservations WHERE lot_id = ? AND slot_name = ?",
            (lot_id, slot_name),
        ).fetchone()
        if slot["status"] != "free" or active:
            return jsonify(error="That slot is no longer available."), 409
        db.execute(
            "INSERT INTO reservations(lot_id, slot_name, user_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (lot_id, slot_name, user["id"], now.isoformat(), expiry.isoformat()),
        )
    return jsonify(message=f"{slot_name} reserved for {RESERVATION_MINUTES} minutes.")


@app.post("/api/lots/<int:lot_id>/reservations/<slot_name>/cancel")
def cancel_reservation(lot_id, slot_name):
    user = require_user()
    with get_db() as db:
        result = db.execute(
            "DELETE FROM reservations WHERE lot_id = ? AND slot_name = ? AND user_id = ?",
            (lot_id, slot_name, user["id"]),
        )
        if result.rowcount == 0:
            return jsonify(error="Your active reservation was not found."), 404
    return jsonify(message="Reservation cancelled.")


def get_inference_model():
    global _model
    if _model is None:
        from inference import get_model
        _model = get_model(model_id="rfdetr-nano")
    return _model


def get_slot_geometry(lot_id):
    with get_db() as db:
        rows = db.execute(
            "SELECT name, points_json FROM slots WHERE lot_id = ?", (lot_id,)
        ).fetchall()
    if not rows:
        raise ValueError("This parking lot has no configured slot map.")
    from shapely.geometry import Polygon
    return {row["name"]: Polygon(json.loads(row["points_json"])) for row in rows}


def update_occupancy(lot_id, occupied, violations):
    now = utc_now().isoformat()
    with get_db() as db:
        rows = db.execute("SELECT name FROM slots WHERE lot_id = ?", (lot_id,)).fetchall()
        for row in rows:
            name = row["name"]
            status = "violation" if name in violations else (
                "occupied" if name in occupied else "free"
            )
            db.execute(
                "INSERT INTO occupancy(lot_id, slot_name, status, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(lot_id, slot_name) DO UPDATE SET "
                "status = excluded.status, updated_at = excluded.updated_at",
                (lot_id, name, status, now),
            )
            if status != "free":
                db.execute(
                    "DELETE FROM reservations WHERE lot_id = ? AND slot_name = ?",
                    (lot_id, name),
                )
        active_messages = {
            f"Possible double parking across slots {', '.join(pair)}."
            for pair in violations
        }
        open_alerts = db.execute(
            "SELECT id, message FROM alerts WHERE lot_id = ? AND cleared_at IS NULL",
            (lot_id,),
        ).fetchall()
        for alert in open_alerts:
            if alert["message"] not in active_messages:
                db.execute("UPDATE alerts SET cleared_at = ? WHERE id = ?", (now, alert["id"]))
        for pair in sorted(violations):
            labels = ", ".join(pair)
            message = f"Possible double parking across slots {labels}."
            active = db.execute(
                "SELECT id FROM alerts WHERE lot_id = ? AND message = ? AND cleared_at IS NULL",
                (lot_id, message),
            ).fetchone()
            if active is None:
                db.execute(
                    "INSERT INTO alerts(lot_id, message, created_at) VALUES (?, ?, ?)",
                    (lot_id, message, now),
                )


def analyze_video(job_id, lot_id, video_path):
    try:
        with get_db() as db:
            db.execute(
                "UPDATE analysis_jobs SET status = 'processing', updated_at = ? WHERE id = ?",
                (utc_now().isoformat(), job_id),
            )
        polygons = get_slot_geometry(lot_id)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")
        with _inference_lock:
            model = get_inference_model()
            occupied, violations = set(), set()
            pair_hits = {}
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_index = 0
            try:
                while True:
                    ok, source = capture.read()
                    if not ok:
                        break
                    frame_index += 1
                    frame = cv2.resize(source, (REFERENCE_W, REFERENCE_H))
                    found = detect(model, frame)
                    current_occupied, current_pairs = set(), set()
                    for box, _ in found:
                        _, primary, pair = place_vehicle(box, polygons)
                        if primary:
                            current_occupied.add(primary)
                        if pair:
                            current_pairs.add(pair)
                    for pair in list(pair_hits):
                        if pair not in current_pairs:
                            pair_hits[pair] = 0
                    for pair in current_pairs:
                        pair_hits[pair] = pair_hits.get(pair, 0) + 1
                    violations = {
                        pair for pair, hits in pair_hits.items()
                        if hits >= PERSISTENCE_FRAMES
                    }
                    occupied = current_occupied | {name for pair in violations for name in pair}
                    if frame_index % 12 == 0:
                        update_occupancy(lot_id, occupied, violations)
                        progress = frame_index / total_frames if total_frames > 0 else 0
                        with get_db() as db:
                            db.execute(
                                "UPDATE analysis_jobs SET progress = ?, updated_at = ? WHERE id = ?",
                                (min(progress, 0.99), utc_now().isoformat(), job_id),
                            )
                if frame_index == 0:
                    raise ValueError("The uploaded video contains no readable frames.")
                update_occupancy(lot_id, occupied, violations)
            finally:
                capture.release()
        with get_db() as db:
            db.execute(
                "UPDATE analysis_jobs SET status = 'done', progress = 1, updated_at = ? "
                "WHERE id = ?",
                (utc_now().isoformat(), job_id),
            )
    except Exception as exc:
        with get_db() as db:
            db.execute(
                "UPDATE analysis_jobs SET status = 'failed', error = ?, updated_at = ? "
                "WHERE id = ?",
                (str(exc)[:500], utc_now().isoformat(), job_id),
            )
    finally:
        Path(video_path).unlink(missing_ok=True)


@app.post("/api/lots/<int:lot_id>/videos")
def upload_video(lot_id):
    require_user()
    uploaded = request.files.get("video")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a video to upload."), 400
    if Path(uploaded.filename).suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        return jsonify(error="Use an MP4, MOV, AVI, or MKV video."), 400
    with get_db() as db:
        exists = db.execute("SELECT id FROM lots WHERE id = ?", (lot_id,)).fetchone()
    if exists is None:
        abort(404, description="Parking lot not found.")
    job_id = uuid.uuid4().hex
    filename = secure_filename(uploaded.filename) or "parking-video"
    saved_path = UPLOAD_DIR / f"{job_id}-{filename}"
    uploaded.save(saved_path)
    now = utc_now().isoformat()
    with get_db() as db:
        db.execute(
            "INSERT INTO analysis_jobs(id, lot_id, filename, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'queued', ?, ?)",
            (job_id, lot_id, filename, now, now),
        )
    _executor.submit(analyze_video, job_id, lot_id, saved_path)
    return jsonify(job_id=job_id, message="Video queued for analysis."), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    require_user()
    with get_db() as db:
        job = db.execute(
            "SELECT id, lot_id, status, progress, error FROM analysis_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    if job is None:
        abort(404, description="Analysis job not found.")
    return jsonify(dict(job))


@app.post("/api/lots/<int:lot_id>/live-frame")
def live_frame(lot_id):
    require_user()
    with get_db() as db:
        lot_exists = db.execute("SELECT id FROM lots WHERE id = ?", (lot_id,)).fetchone()
    if lot_exists is None:
        abort(404, description="Parking lot not found.")
    image = request.files.get("frame")
    if image is None:
        return jsonify(error="No camera frame received."), 400
    raw = np.frombuffer(image.read(), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="The camera frame could not be decoded."), 400
    frame = cv2.resize(frame, (REFERENCE_W, REFERENCE_H))
    polygons = get_slot_geometry(lot_id)
    with _inference_lock:
        model = get_inference_model()
        detections = detect(model, frame)
    occupied, current_pairs = set(), set()
    for box, _ in detections:
        _, primary, pair = place_vehicle(box, polygons)
        if primary:
            occupied.add(primary)
        if pair:
            current_pairs.add(pair)
    hits = _live_pair_hits.setdefault(lot_id, {})
    for pair in list(hits):
        if pair not in current_pairs:
            del hits[pair]
    for pair in current_pairs:
        hits[pair] = hits.get(pair, 0) + 1
    violations = {pair for pair, count in hits.items() if count >= LIVE_CONFIRMATIONS}
    occupied.update(name for pair in violations for name in pair)
    update_occupancy(lot_id, occupied, violations)
    with get_db() as db:
        summary = get_lot_summary(db, lot_id)
    summary["alerts"] = [
        {"message": f"Possible double parking across slots {', '.join(pair)}."}
        for pair in sorted(violations)
    ]
    return jsonify(summary)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="Video exceeds the 512 MB upload limit.", status=_error.code), _error.code


with app.app_context():
    init_db()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
