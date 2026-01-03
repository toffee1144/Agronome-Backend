import sys
import time
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import atexit
import base64
import json
import os
import shutil
import signal
import subprocess
import uuid

import cv2
import numpy as np
import pymysql
from flask import Blueprint, Flask, Response, jsonify, request, send_from_directory, send_file
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# ENV + DB
# =============================================================================
DB_HOST = os.environ.get("DB_HOST", "72.60.79.89")
DB_USER = os.environ.get("DB_USER", "projectiot")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "projectiot123")
DB_NAME = os.environ.get("DB_NAME", "agronome")

DB_CONFIG = {
    "host": DB_HOST,
    "user": DB_USER,
    "password": DB_PASSWORD,
    "database": DB_NAME,
    "cursorclass": pymysql.cursors.DictCursor,
    "autocommit": True,
}

DEFAULT_USER_ID = int(os.environ.get("DEFAULT_USER_ID", "1"))

# OpenAI: jangan hardcode key. Set env OPENAI_API_KEY.
# Contoh:
# export OPENAI_API_KEY="..."
# export OPENAI_MODEL="gpt-4o"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
client = OpenAI()

# =============================================================================
# DASHBOARD SETTINGS
# =============================================================================
PANEL_W = int(os.environ.get("PANEL_W", "960"))
PANEL_H = int(os.environ.get("PANEL_H", "540"))

DEMO_MODE = os.environ.get("DEMO_MODE", "0").strip().lower() in ("1", "true", "yes")
STREAM_SOURCE = os.environ.get("STREAM_SOURCE", "0")

# =============================================================================
# OUTPUT DIRS
# =============================================================================
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
DIR_SHOTS = os.path.join(OUT_DIR, "shots")
DIR_REPORTS = os.path.join(OUT_DIR, "reports")
DIR_CLIPS = os.path.join(OUT_DIR, "clips")
DIR_THUMBS = os.path.join(DIR_CLIPS, "thumbs")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DIR_SHOTS, exist_ok=True)
os.makedirs(DIR_REPORTS, exist_ok=True)
os.makedirs(DIR_CLIPS, exist_ok=True)
os.makedirs(DIR_THUMBS, exist_ok=True)

# =============================================================================
# RECORDING SETTINGS
# =============================================================================
RECORD_ENABLED = os.environ.get("RECORD_ENABLED", "1").strip().lower() in ("1", "true", "yes")
RECORD_FPS = float(os.environ.get("RECORD_FPS", "25"))
RECORD_DROP_STOP_SEC = float(os.environ.get("RECORD_DROP_STOP_SEC", "2.5"))
AUTO_STOP_ON_DROP = os.environ.get("AUTO_STOP_ON_DROP", "1").strip().lower() in ("1", "true", "yes")
RECORD_DASHBOARD = os.environ.get("RECORD_DASHBOARD", "1").strip().lower() in ("1", "true", "yes")

# =============================================================================
# FLASK + EXECUTOR
# =============================================================================
planner_bp = Blueprint("planner", __name__)
EXEC = ThreadPoolExecutor(max_workers=2)

# =============================================================================
# DB HELPERS
# =============================================================================
def _conn():
    return pymysql.connect(**DB_CONFIG)

def _ok(data=None, code=200):
    return jsonify({"success": True, "data": data}), code

def _err(msg, code=400):
    return jsonify({"success": False, "message": msg}), code

def _need_user_id():
    raw = request.headers.get("X-User-Id") or request.args.get("userId")
    if raw is None:
        return DEFAULT_USER_ID
    try:
        uid = int(str(raw).strip())
        if uid <= 0:
            raise ValueError()
        return uid
    except Exception:
        return DEFAULT_USER_ID

# =============================================================================
# DB TABLE ENSURE
# =============================================================================
def _ensure_users_table(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
              id BIGINT NOT NULL PRIMARY KEY,
              username VARCHAR(80) NOT NULL,
              nickname VARCHAR(80) NOT NULL,
              is_active TINYINT NOT NULL DEFAULT 1,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            )
            """
        )

def _ensure_user(con, user_id: int):
    with con.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE id=%s LIMIT 1", (int(user_id),))
        row = cur.fetchone()
        if row:
            return
        cur.execute(
            "INSERT INTO users (id, username, nickname, is_active) VALUES (%s, %s, %s, 1)",
            (int(user_id), f"user{user_id}", f"User {user_id}"),
        )

def _ensure_chat_tables(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
              id VARCHAR(36) PRIMARY KEY,
              user_id BIGINT NOT NULL,
              last_response_id VARCHAR(80) NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
              INDEX(user_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              session_id VARCHAR(36) NOT NULL,
              role ENUM('user','assistant') NOT NULL,
              content TEXT NOT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              INDEX(session_id),
              CONSTRAINT fk_chat_session
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id)
                ON DELETE CASCADE
            )
            """
        )

def _ensure_survey_tables(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS survey_images (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              image_key VARCHAR(120) NOT NULL,
              image_url VARCHAR(255) NOT NULL,
              captured_at DATETIME NOT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              INDEX(user_id),
              UNIQUE KEY uq_survey_image (user_id, image_key)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS survey_recommendations (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              image_id BIGINT UNSIGNED NOT NULL,
              message TEXT NOT NULL,
              priority_level TINYINT NOT NULL DEFAULT 2,
              is_read TINYINT NOT NULL DEFAULT 0,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              INDEX(user_id),
              INDEX(created_at),
              CONSTRAINT fk_survey_image
                FOREIGN KEY (image_id) REFERENCES survey_images(id)
                ON DELETE CASCADE
            )
            """
        )

def _ensure_recording_tables(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS live_recordings (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              file_key VARCHAR(120) NOT NULL,
              file_name VARCHAR(255) NOT NULL,
              file_path VARCHAR(255) NOT NULL,
              file_url VARCHAR(255) NOT NULL,
              thumb_url VARCHAR(255) NULL,
              size BIGINT NOT NULL DEFAULT 0,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
              INDEX(user_id),
              INDEX(created_at),
              UNIQUE KEY uq_record (user_id, file_key)
            )
            """
        )

def _ensure_planner_tables(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS planner_field_locations (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              name VARCHAR(120) NOT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              UNIQUE KEY uq_field_loc (user_id, name),
              INDEX(user_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS planner_mission_types (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              name VARCHAR(120) NOT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              UNIQUE KEY uq_mission_type (user_id, name),
              INDEX(user_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS planner_missions (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              title VARCHAR(200) NOT NULL,
              field_location_id BIGINT UNSIGNED NOT NULL,
              mission_type_id BIGINT UNSIGNED NOT NULL,
              mission_date DATE NOT NULL,
              mission_time TIME NOT NULL,
              notes TEXT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
              INDEX(user_id),
              INDEX(mission_date),
              CONSTRAINT fk_mission_field
                FOREIGN KEY (field_location_id) REFERENCES planner_field_locations(id)
                ON DELETE RESTRICT,
              CONSTRAINT fk_mission_type
                FOREIGN KEY (mission_type_id) REFERENCES planner_mission_types(id)
                ON DELETE RESTRICT
            )
            """
        )

def _ensure_agrovision_tables(con):
    with con.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS agrovision_session_analyses (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
              user_id BIGINT NOT NULL,
              created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

              started_at DATETIME NULL,
              ended_at DATETIME NULL,
              duration_sec DOUBLE NOT NULL DEFAULT 0,
              frames_processed INT NOT NULL DEFAULT 0,
              avg_fps DOUBLE NOT NULL DEFAULT 0,

              motion_frames INT NOT NULL DEFAULT 0,
              motion_pct DOUBLE NOT NULL DEFAULT 0,

              avg_r INT NOT NULL DEFAULT 0,
              avg_g INT NOT NULL DEFAULT 0,
              avg_b INT NOT NULL DEFAULT 0,
              dominant_hex VARCHAR(20) NULL,

              harvestable_frames INT NOT NULL DEFAULT 0,
              harvest_rate DOUBLE NOT NULL DEFAULT 0,
              avg_ready_pct DOUBLE NOT NULL DEFAULT 0,

              shot_file VARCHAR(255) NOT NULL,
              report_file VARCHAR(255) NOT NULL,

              ai_status VARCHAR(40) NULL,
              ai_priority_level TINYINT NOT NULL DEFAULT 2,
              ai_confidence DOUBLE NOT NULL DEFAULT 0,
              ai_summary TEXT NULL,
              ai_json LONGTEXT NULL,

              INDEX(user_id),
              INDEX(created_at)
            )
            """
        )

def _ensure_all_tables_once():
    with _conn() as con:
        _ensure_users_table(con)
        _ensure_chat_tables(con)
        _ensure_survey_tables(con)
        _ensure_recording_tables(con)
        _ensure_planner_tables(con)
        _ensure_agrovision_tables(con)

# =============================================================================
# SURVEY INSERT HELPERS
# =============================================================================
def _insert_survey_image_cur(cur, user_id: int, image_key: str, image_url: str, captured_at: datetime | None = None) -> int:
    captured_at = captured_at or datetime.now()
    cur.execute(
        """
        INSERT INTO survey_images (user_id, image_key, image_url, captured_at)
        VALUES (%s, %s, %s, %s)
        """,
        (int(user_id), str(image_key), str(image_url), captured_at),
    )
    return int(cur.lastrowid)

def _insert_survey_recommendation_cur(cur, user_id: int, image_id: int, message: str, priority_level: int) -> int:
    pr = int(priority_level or 2)
    if pr < 1:
        pr = 1
    if pr > 3:
        pr = 3

    cur.execute(
        """
        INSERT INTO survey_recommendations (user_id, image_id, message, priority_level, is_read)
        VALUES (%s, %s, %s, %s, 0)
        """,
        (int(user_id), int(image_id), str(message), pr),
    )
    return int(cur.lastrowid)

# =============================================================================
# AGROVISION INSERT HELPERS
# =============================================================================
def _insert_agrovision_analysis_cur(cur, user_id: int, summary: dict, shot_file: str, report_file: str, ai: dict) -> int:
    s = summary.get("session", {}) if isinstance(summary, dict) else {}
    m = summary.get("motion", {}) if isinstance(summary, dict) else {}
    c = summary.get("color", {}) if isinstance(summary, dict) else {}
    h = summary.get("harvest", {}) if isinstance(summary, dict) else {}

    avg_rgb = c.get("avgRgb") or [0, 0, 0]
    if not isinstance(avg_rgb, list) or len(avg_rgb) < 3:
        avg_rgb = [0, 0, 0]

    cur.execute(
        """
        INSERT INTO agrovision_session_analyses
        (
          user_id,
          started_at, ended_at,
          duration_sec,
          frames_processed,
          avg_fps,
          motion_frames,
          motion_pct,
          avg_r, avg_g, avg_b,
          dominant_hex,
          harvestable_frames,
          harvest_rate,
          avg_ready_pct,
          shot_file,
          report_file,
          ai_status,
          ai_priority_level,
          ai_confidence,
          ai_summary,
          ai_json
        )
        VALUES
        (
          %s,
          %s, %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s, %s, %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s,
          %s
        )
        """,
        (
            int(user_id),
            s.get("startTime"),
            s.get("endTime"),
            float(s.get("durationSec") or 0),
            int(s.get("framesProcessed") or 0),
            float(s.get("avgFps") or 0),
            int(m.get("motionFrames") or 0),
            float(m.get("motionRatePct") or 0),
            int(avg_rgb[0] or 0),
            int(avg_rgb[1] or 0),
            int(avg_rgb[2] or 0),
            str(c.get("dominantHex") or None),
            int(h.get("harvestableFrames") or 0),
            float(h.get("harvestRatePct") or 0),
            float(h.get("avgReadyPct") or 0),
            str(shot_file),
            str(report_file),
            str((ai or {}).get("status") or None),
            int((ai or {}).get("priority_level") or 2),
            float((ai or {}).get("confidence") or 0),
            str((ai or {}).get("summary") or None),
            json.dumps(ai or {}, ensure_ascii=False),
        ),
    )
    return int(cur.lastrowid)

def _build_reco_message(ai: dict) -> str:
    if not ai:
        return "Snapshot tersimpan. Analisis AI belum tersedia."

    summary = str(ai.get("summary") or "").strip()
    today = ai.get("recommended_actions_today") or []
    d7 = ai.get("recommended_actions_7d") or []

    parts = []
    if summary:
        parts.append(summary)

    if isinstance(today, list) and today:
        parts.append("Hari ini: " + "; ".join([str(x) for x in today[:3] if str(x).strip()]))

    if isinstance(d7, list) and d7:
        parts.append("7 hari: " + "; ".join([str(x) for x in d7[:3] if str(x).strip()]))

    out = "\n".join([p for p in parts if p.strip()]).strip()
    return out or "Snapshot tersimpan. Analisis AI belum lengkap."

# =============================================================================
# CHAT SESSION HELPERS
# =============================================================================
def _get_or_create_session(cur, user_id: int, session_id: str | None) -> tuple[str, str | None]:
    if session_id:
        cur.execute(
            "SELECT id, last_response_id FROM chat_sessions WHERE id=%s AND user_id=%s LIMIT 1",
            (session_id, user_id),
        )
        row = cur.fetchone()
        if row:
            return str(row["id"]), row.get("last_response_id")

    new_id = str(uuid.uuid4())
    cur.execute(
        "INSERT INTO chat_sessions (id, user_id, last_response_id) VALUES (%s, %s, NULL)",
        (new_id, user_id),
    )
    return new_id, None

# =============================================================================
# FILE HELPERS
# =============================================================================
def _faststart_mp4(path: str):
    if not path or not path.lower().endswith(".mp4"):
        return
    if shutil.which("ffmpeg") is None:
        return

    tmp = path + ".tmp.mp4"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-c", "copy", "-movflags", "+faststart", tmp],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if os.path.exists(tmp) and os.path.getsize(tmp) > 1024:
            os.replace(tmp, path)
        else:
            try:
                os.remove(tmp)
            except Exception:
                pass
    except Exception:
        pass

def _upsert_recording_row(user_id: int, file_key: str, file_name: str, file_path: str, thumb_name: str | None):
    file_url = f"/clips/{file_name}"
    thumb_url = f"/clips/thumbs/{thumb_name}" if thumb_name else None

    try:
        size = int(os.path.getsize(file_path))
    except Exception:
        size = 0

    with _conn() as con:
        _ensure_user(con, user_id)
        _ensure_recording_tables(con)
        with con.cursor() as cur:
            cur.execute(
                """
                INSERT INTO live_recordings
                  (user_id, file_key, file_name, file_path, file_url, thumb_url, size)
                VALUES
                  (%s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                  file_name=VALUES(file_name),
                  file_path=VALUES(file_path),
                  file_url=VALUES(file_url),
                  thumb_url=VALUES(thumb_url),
                  size=VALUES(size)
                """,
                (user_id, file_key, file_name, file_path, file_url, thumb_url, size),
            )

# =============================================================================
# PLANNER HELPERS
# =============================================================================
def _ensure_field_location(cur, user_id: int, name: str) -> int:
    name = (name or "").strip()
    if not name:
        raise ValueError("fieldLocation is required")

    cur.execute(
        "SELECT id FROM planner_field_locations WHERE user_id=%s AND name=%s LIMIT 1",
        (user_id, name),
    )
    row = cur.fetchone()
    if row:
        return int(row["id"])

    try:
        cur.execute(
            "INSERT INTO planner_field_locations (user_id, name) VALUES (%s, %s)",
            (user_id, name),
        )
        return int(cur.lastrowid)
    except pymysql.err.IntegrityError:
        cur.execute(
            "SELECT id FROM planner_field_locations WHERE user_id=%s AND name=%s LIMIT 1",
            (user_id, name),
        )
        row = cur.fetchone()
        return int(row["id"])

def _ensure_mission_type(cur, user_id: int, name: str) -> int:
    name = (name or "").strip()
    if not name:
        raise ValueError("missionType is required")

    cur.execute(
        "SELECT id FROM planner_mission_types WHERE user_id=%s AND name=%s LIMIT 1",
        (user_id, name),
    )
    row = cur.fetchone()
    if row:
        return int(row["id"])

    try:
        cur.execute(
            "INSERT INTO planner_mission_types (user_id, name) VALUES (%s, %s)",
            (user_id, name),
        )
        return int(cur.lastrowid)
    except pymysql.err.IntegrityError:
        cur.execute(
            "SELECT id FROM planner_mission_types WHERE user_id=%s AND name=%s LIMIT 1",
            (user_id, name),
        )
        row = cur.fetchone()
        return int(row["id"])

def _parse_date_time(date_str: str, time_str: str):
    date_str = (date_str or "").strip()
    time_str = (time_str or "").strip()

    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
    except Exception:
        raise ValueError("date must be YYYY-MM-DD")

    try:
        t = datetime.strptime(time_str, "%H:%M").time()
    except Exception:
        raise ValueError("time must be HH:MM (24h)")

    return d, t

# =============================================================================
# AI HELPERS
# =============================================================================
def _update_agrovision_ai(con, analysis_id: int, ai: dict):
    with con.cursor() as cur:
        cur.execute(
            """
            UPDATE agrovision_session_analyses
            SET ai_status=%s,
                ai_priority_level=%s,
                ai_confidence=%s,
                ai_summary=%s,
                ai_json=%s
            WHERE id=%s
            """,
            (
                str((ai or {}).get("status") or None),
                int((ai or {}).get("priority_level") or 2),
                float((ai or {}).get("confidence") or 0),
                str((ai or {}).get("summary") or None),
                json.dumps(ai or {}, ensure_ascii=False),
                int(analysis_id),
            ),
        )

def _update_reco(con, reco_id: int, message: str, priority_level: int):
    with con.cursor() as cur:
        cur.execute(
            "UPDATE survey_recommendations SET message=%s, priority_level=%s WHERE id=%s",
            (str(message), int(priority_level or 2), int(reco_id)),
        )

def _ai_analyze_agrovision(summary: dict, image_path: str | None):
    try:
        b64 = None

        # build image b64 (compress) supaya hemat token
        if image_path and os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                w = 640
                h = int(img.shape[0] * (w / img.shape[1]))
                img2 = cv2.resize(img, (w, h))
                ok, buf = cv2.imencode(".jpg", img2, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                if ok:
                    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        prompt = {
            "summary_metrics": summary,
            "task": "Analisis kondisi kebun dari foto snapshot dan metrik sesi. Buat rekomendasi praktis."
        }

        instructions = """
Kamu agronomy analyst untuk app monitoring kebun.
Balas JSON saja. Tanpa markdown. Tanpa teks tambahan.

Output schema:
{
  "status": "ok",
  "priority_level": 1,
  "confidence": 0.0,
  "summary": "1-2 kalimat",
  "key_findings": ["..."],
  "likely_causes": ["..."],
  "recommended_actions_today": ["..."],
  "recommended_actions_7d": ["..."]
}

Aturan priority_level:
- 3 = urgent. Ada indikasi stres berat, kekeringan parah, penyakit, kerusakan luas, atau kondisi sangat buruk.
- 2 = medium. Ada masalah ringan sampai sedang, perlu cek lapangan.
- 1 = low. Tampak sehat atau tidak ada isu jelas.

Kalau gambar gelap atau sulit dibaca:
- Turunkan confidence.
- Jelaskan itu di key_findings.
- Sarankan cara ambil gambar yang lebih jelas.
Gunakan Bahasa Indonesia. Kalimat pendek.
""".strip()

        content = [{"type": "input_text", "text": json.dumps(prompt, ensure_ascii=False)}]
        if b64:
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})

        resp = client.responses.create(
            model=OPENAI_MODEL,
            input=[{"role": "user", "content": content}],
            instructions=instructions,
            store=True,
        )

        text = (resp.output_text or "").strip()
        if not text:
            return None

        try:
            return json.loads(text)
        except Exception:
            return {
                "status": "raw",
                "priority_level": 2,
                "confidence": 0.2,
                "summary": text[:500],
                "raw": text,
            }

    except Exception as e:
        return {
            "status": "error",
            "priority_level": 2,
            "confidence": 0.0,
            "summary": f"AI error: {str(e)}",
            "error": str(e),
        }

def _run_ai_job(analysis_id: int, reco_id: int, summary: dict, shot_path: str | None):
    ai = _ai_analyze_agrovision(summary, shot_path)
    msg = _build_reco_message(ai)
    pr = int((ai or {}).get("priority_level") or 2)

    with _conn() as con:
        _update_agrovision_ai(con, analysis_id, ai)
        _update_reco(con, reco_id, msg, pr)

# =============================================================================
# VISION HELPERS
# =============================================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX

def put(img, text, pos, scale, color, thick=2):
    cv2.putText(img, text, pos, FONT, scale, color, thick, cv2.LINE_AA)

def header(panel, title):
    h, w = panel.shape[:2]
    bar = max(36, h // 16)
    cv2.rectangle(panel, (0, 0), (w, bar), (45, 45, 55), -1)
    put(panel, title, (14, bar - 10), 0.7, (240, 255, 240), 2)

def rgb_to_hex(rgb):
    return "#%02x%02x%02x" % rgb

def avg_color(bgr):
    m = np.mean(bgr, axis=(0, 1))
    b, g, r = map(int, m)
    return (r, g, b), rgb_to_hex((r, g, b)).upper(), (b, g, r)

def kmeans_palette(bgr, k=6):
    small = cv2.resize(bgr, (160, 120))
    data = small.reshape((-1, 3)).astype(np.float32)

    _, labels, centers = cv2.kmeans(
        data, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.12),
        8, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten(), minlength=len(centers))
    order = np.argsort(counts)[::-1]
    total = float(counts.sum()) if counts.sum() > 0 else 1.0

    result = []
    for i in order:
        b, g, r = map(int, centers[i])
        rgb = (r, g, b)
        hex_code = rgb_to_hex(rgb).upper()
        result.append((hex_code, counts[i] * 100 / total, (b, g, r)))
    return result

def overlay_grid(img, rows, cols):
    h, w = img.shape[:2]
    ch, cw = h // rows, w // cols
    for r in range(1, rows):
        cv2.line(img, (0, r * ch), (w, r * ch), (60, 60, 60), 1, cv2.LINE_AA)
    for c in range(1, cols):
        cv2.line(img, (c * cw, 0), (c * cw, h), (60, 60, 60), 1, cv2.LINE_AA)

def _find_contours(binary_mask):
    res = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return res[0] if len(res) == 2 else res[1]

# =============================================================================
# DUMMY STREAM (DEMO MODE)
# =============================================================================
class DummyStream:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.t = 0

    def isOpened(self):
        return True

    def read(self):
        mode = self.t % 3
        if mode == 0:
            frame = np.full((self.h, self.w, 3), (0, 180, 0), dtype=np.uint8)
        elif mode == 1:
            frame = np.full((self.h, self.w, 3), (0, 150, 200), dtype=np.uint8)
        else:
            frame = np.full((self.h, self.w, 3), (60, 90, 120), dtype=np.uint8)

        noise = np.random.randint(0, 12, (self.h, self.w, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)

        x = (self.t * 12) % (self.w - 120)
        cv2.rectangle(frame, (x, 120), (x + 120, 240), (255, 255, 255), -1)

        self.t += 1
        return True, frame

    def release(self):
        pass

# =============================================================================
# DETECTORS
# =============================================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =============================================================================
# LIVE METRICS
# =============================================================================
class LiveMetrics:
    def __init__(self):
        self.lock = threading.Lock()

        # session counters
        self.session_start = time.time()
        self.last_frame_at = None
        self.frame_count = 0
        self.motion_frames = 0
        self.harvestable_frames = 0

        # history for averaging
        self.ready_pct_hist = []
        self.avg_rgb_hist = []
        self.palette_hist = []
        self.fps_hist = deque(maxlen=40)

        # last frames
        self.last_frame = None
        self.last_dashboard = None
        self.last_jpeg = None

        # motion model
        self.fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=10, detectShadows=True)

        # analysis params
        self.motion_thr = 120
        self.morph_k = 5
        self.rows = 6
        self.cols = 8
        self.harvest_hue = 35
        self.hue_tol = 15

        # last computed states
        self._last_motion_boxes = []
        self._last_faces = []
        self._last_palette = []
        self._last_avg_hex = "N/A"
        self._last_avg_bgr = (0, 0, 0)
        self._last_harvestable = False
        self._last_ready_cells = []
        self._last_ready_pct = 0.0
        self._last_motion_flag = False

    def reset_session(self):
        with self.lock:
            self.session_start = time.time()
            self.last_frame_at = None

            self.frame_count = 0
            self.motion_frames = 0
            self.harvestable_frames = 0

            self.ready_pct_hist = []
            self.avg_rgb_hist = []
            self.palette_hist = []
            self.fps_hist.clear()

            self.last_frame = None
            self.last_dashboard = None
            self.last_jpeg = None

            self._last_motion_boxes = []
            self._last_faces = []
            self._last_palette = []
            self._last_avg_hex = "N/A"
            self._last_avg_bgr = (0, 0, 0)
            self._last_harvestable = False
            self._last_ready_cells = []
            self._last_ready_pct = 0.0
            self._last_motion_flag = False

    def update(self, frame_bgr, fps):
        with self.lock:
            self.last_frame_at = time.time()
            self.frame_count += 1
            self.fps_hist.append(float(fps))
            self.last_frame = frame_bgr

            # -----------------------------
            # Motion detection
            # -----------------------------
            fg = self.fgbg.apply(frame_bgr)
            _, m = cv2.threshold(fg, self.motion_thr, 255, cv2.THRESH_BINARY)

            ksz = self.morph_k if self.morph_k % 2 == 1 else self.morph_k + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_DILATE, kernel)

            contours = _find_contours(m)
            boxes = []
            motion = False
            for c in contours:
                if cv2.contourArea(c) > 800:
                    x, y, w, h = cv2.boundingRect(c)
                    boxes.append((x, y, w, h))
                    motion = True

            self._last_motion_boxes = boxes
            self._last_motion_flag = motion
            if motion:
                self.motion_frames += 1

            # -----------------------------
            # Face/anomaly detection (opsional)
            # -----------------------------
            if DEMO_MODE:
                self._last_faces = [(60, 60, 120, 140)]
            else:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                found = face_cascade.detectMultiScale(gray, 1.2, 5)
                self._last_faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in found]

            # -----------------------------
            # Color stats
            # -----------------------------
            avg_rgb, avg_hex, avg_bgr = avg_color(frame_bgr)
            self.avg_rgb_hist.append(avg_rgb)
            self._last_avg_hex = avg_hex
            self._last_avg_bgr = avg_bgr

            r, g, b = avg_rgb
            harvestable = (r > 150 and g > 110 and b < 80) or (r > 180 and g > 140 and b < 100)
            self._last_harvestable = bool(harvestable)
            if harvestable:
                self.harvestable_frames += 1

            pal = kmeans_palette(frame_bgr, 6)
            self._last_palette = pal
            if pal:
                self.palette_hist.append(pal[0][0])

            # -----------------------------
            # Grid readiness (HSV hue threshold)
            # -----------------------------
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            hch = hsv[:, :, 0]

            lo = (self.harvest_hue - self.hue_tol) % 180
            hi = (self.harvest_hue + self.hue_tol) % 180
            if lo <= hi:
                mask = ((hch >= lo) & (hch <= hi)).astype(np.uint8) * 255
            else:
                mask = ((hch >= lo) | (hch <= hi)).astype(np.uint8) * 255

            H, W = frame_bgr.shape[:2]
            rows = max(2, int(self.rows))
            cols = max(2, int(self.cols))
            ch = H // rows
            cw = W // cols

            ready_cells = []
            ready_count = 0
            total = rows * cols

            for rr in range(rows):
                for cc in range(cols):
                    ys, ye = rr * ch, (rr + 1) * ch
                    xs, xe = cc * cw, (cc + 1) * cw
                    if ye <= ys or xe <= xs:
                        continue
                    pct = cv2.countNonZero(mask[ys:ye, xs:xe]) * 100 / (ch * cw)
                    if pct > 55:
                        ready_count += 1
                        ready_cells.append((xs, ys, xe, ye))

            ready_pct = 100.0 * ready_count / total if total else 0.0
            self._last_ready_cells = ready_cells
            self._last_ready_pct = float(ready_pct)
            self.ready_pct_hist.append(float(ready_pct))

    def avg_fps(self):
        if not self.fps_hist:
            return 0.0
        return sum(self.fps_hist) / len(self.fps_hist)

    def render_dashboard(self):
        with self.lock:
            if self.last_frame is None:
                return None

            frame = self.last_frame.copy()

            # panel 1: motion + faces
            disp1 = frame.copy()
            for (x, y, w, h) in self._last_motion_boxes:
                cv2.rectangle(disp1, (x, y), (x + w, y + h), (0, 255, 0), 2)
                put(disp1, "MOTION", (x, max(0, y - 8)), 0.6, (0, 255, 0), 2)

            for (x, y, w, h) in self._last_faces:
                cv2.rectangle(disp1, (x, y), (x + w, y + h), (0, 128, 255), 2)
                put(disp1, "ANOMALY", (x, max(0, y - 8)), 0.6, (0, 128, 255), 2)

            header(disp1, "Motion / Faces")

            # panel 2: palette + readiness status
            disp2 = frame.copy()
            y = 50
            pal = self._last_palette or []
            for hx, pct, bgr in pal[:6]:
                cv2.rectangle(disp2, (20, y), (70, y + 30), bgr, -1)
                put(disp2, f"{hx} {pct:.1f}%", (80, y + 24), 0.6, (255, 255, 255), 2)
                y += 38

            cv2.rectangle(disp2, (20, y + 10), (70, y + 40), self._last_avg_bgr, -1)
            put(disp2, f"AVG {self._last_avg_hex}", (80, y + 35), 0.6, (255, 255, 255), 2)

            status = "HARVESTABLE" if self._last_harvestable else "NOT READY"
            color_status = (0, 255, 0) if self._last_harvestable else (0, 0, 255)
            put(disp2, f"Status: {status}", (20, y + 80), 0.8, color_status, 2)
            header(disp2, "Color Palette / Crop Readiness")

            # panel 3: grid overlay
            disp3 = frame.copy()
            rows = max(2, int(self.rows))
            cols = max(2, int(self.cols))
            overlay_grid(disp3, rows, cols)
            for (xs, ys, xe, ye) in self._last_ready_cells:
                cv2.rectangle(disp3, (xs, ys), (xe, ye), (0, 255, 0), 2)

            put(
                disp3,
                f"Ready Cells: {len(self._last_ready_cells)}/{rows*cols} ({self._last_ready_pct:.1f}%)",
                (10, disp3.shape[0] - 15),
                0.6,
                (255, 255, 255),
                2
            )
            header(disp3, "Harvest / Soil Readiness")

            # panel 4: raw feed
            disp4 = frame.copy()
            header(disp4, "Normal Camera Feed")

            top = np.hstack((disp1, disp2))
            bottom = np.hstack((disp3, disp4))
            dashboard = np.vstack((top, bottom))

            avg_fps = self.avg_fps()
            cv2.rectangle(dashboard, (20, 20), (360, 95), (40, 40, 50), -1)
            put(dashboard, f"FPS {avg_fps:.1f}", (30, 55), 0.7, (255, 255, 255), 2)

            if self._last_motion_flag:
                put(dashboard, "MOTION DETECTED", (dashboard.shape[1] // 3, 55), 1.0, (0, 0, 255), 3)

            self.last_dashboard = dashboard
            return dashboard

    def session_summary_dict(self):
        with self.lock:
            start_time = datetime.fromtimestamp(self.session_start)
            end_time = datetime.now()
            duration = time.time() - self.session_start

            avg_ready = float(np.mean(self.ready_pct_hist)) if self.ready_pct_hist else 0.0

            avg_r = int(np.mean([c[0] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0
            avg_g = int(np.mean([c[1] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0
            avg_b = int(np.mean([c[2] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0

            motion_rate = (self.motion_frames / self.frame_count) * 100 if self.frame_count else 0.0
            harvest_rate = (self.harvestable_frames / self.frame_count) * 100 if self.frame_count else 0.0

            dominant_hex = (
                max(set(self.palette_hist), key=self.palette_hist.count)
                if self.palette_hist else "N/A"
            )

            return {
                "session": {
                    "startTime": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "endTime": end_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "durationSec": round(float(duration), 2),
                    "framesProcessed": int(self.frame_count),
                    "avgFps": round(float(self.avg_fps()), 2),
                },
                "motion": {
                    "motionFrames": int(self.motion_frames),
                    "motionRatePct": round(float(motion_rate), 2),
                },
                "color": {
                    "avgRgb": [int(avg_r), int(avg_g), int(avg_b)],
                    "dominantHex": str(dominant_hex),
                    "avgHex": str(self._last_avg_hex),
                },
                "harvest": {
                    "harvestableFrames": int(self.harvestable_frames),
                    "harvestRatePct": round(float(harvest_rate), 2),
                    "avgReadyPct": round(float(avg_ready), 2),
                    "lastReadyPct": round(float(self._last_ready_pct), 2),
                },
            }

    def write_report(self):
        with self.lock:
            start_time = datetime.fromtimestamp(self.session_start)
            end_time = datetime.now()
            duration = time.time() - self.session_start

            avg_ready = float(np.mean(self.ready_pct_hist)) if self.ready_pct_hist else 0.0

            avg_r = int(np.mean([c[0] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0
            avg_g = int(np.mean([c[1] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0
            avg_b = int(np.mean([c[2] for c in self.avg_rgb_hist])) if self.avg_rgb_hist else 0

            motion_rate = (self.motion_frames / self.frame_count) * 100 if self.frame_count else 0.0
            harvest_rate = (self.harvestable_frames / self.frame_count) * 100 if self.frame_count else 0.0

            dominant_hex = (
                max(set(self.palette_hist), key=self.palette_hist.count)
                if self.palette_hist else "N/A"
            )

            avg_fps = self.avg_fps()

            report = f"""
AGROVISION PLANTATION ANALYSIS – SESSION SUMMARY
===============================================

SESSION INFO
------------
Start Time        : {start_time}
End Time          : {end_time}
Duration          : {duration:.2f} seconds
Frames Processed  : {self.frame_count}

PERFORMANCE
-----------
Average FPS       : {avg_fps:.2f}

MOTION ANALYSIS
---------------
Frames w/ Motion  : {self.motion_frames}
Motion Frequency  : {motion_rate:.2f} %

COLOR ANALYSIS
--------------
Average RGB       : ({avg_r}, {avg_g}, {avg_b})
Dominant HEX      : {dominant_hex}

Color Meaning:
- Green  : Healthy crops
- Yellow : Crop stress / nutrient deficiency
- Brown  : Dry, damaged, or barren land

HARVEST READINESS
-----------------
Harvestable Frames: {self.harvestable_frames}
Harvest Rate      : {harvest_rate:.2f} %
Average Ready %   : {avg_ready:.2f} %

GRID & SOIL MODEL
----------------
Grid-based readiness calculated using:
- HSV hue thresholding (hue range around harvest_hue)

Generated On: {end_time.strftime("%Y-%m-%d %H:%M:%S")}
===============================================
            """.strip()

            filename = f"session_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            path = os.path.join(DIR_REPORTS, filename)
            with open(path, "w", encoding="utf-8") as f:
                f.write(report)

            return path, filename

    def save_shot(self):
        with self.lock:
            img = self.last_dashboard if self.last_dashboard is not None else self.last_frame
            if img is None:
                return None, None
            filename = f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            path = os.path.join(DIR_SHOTS, filename)
            cv2.imwrite(path, img)
            return path, filename

# =============================================================================
# CAMERA HUB
# =============================================================================
class CameraHub:
    def __init__(self):
        self.metrics = LiveMetrics()

        self._cap = None
        self._t = None
        self._running = False

        self._last_ts = time.time()
        self._last_frame_ok_ts = None

        self._writer = None
        self._record_path = None
        self._record_started_at = None
        self._last_record_frame = None

        self._active_user_id = DEFAULT_USER_ID
        self._record_key = None
        self._record_file_name = None
        self._record_thumb_name = None

        self._lock = threading.Lock()

    def is_running(self):
        with self._lock:
            return bool(self._running)

    def start(self, user_id: int):
        with self._lock:
            if self._running:
                return True

            self._active_user_id = int(user_id or DEFAULT_USER_ID)
            self.metrics.reset_session()

            if DEMO_MODE:
                self._cap = DummyStream(PANEL_W, PANEL_H)
            else:
                src = STREAM_SOURCE
                if str(src).isdigit():
                    src = int(src)
                self._cap = cv2.VideoCapture(src)
                if not self._cap or not self._cap.isOpened():
                    self._cap = cv2.VideoCapture(0)

            if not self._cap:
                return False

            if hasattr(self._cap, "isOpened") and not self._cap.isOpened():
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
                return False

            self._running = True
            self._last_ts = time.time()
            self._last_frame_ok_ts = time.time()

            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
            return True

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False

        self._close_writer()

        try:
            if self._cap:
                self._cap.release()
        except Exception:
            pass
        self._cap = None

        with self.metrics.lock:
            self.metrics.last_jpeg = None
            self.metrics.last_frame_at = None
            self.metrics.last_frame = None
            self.metrics.last_dashboard = None

    def _open_writer(self, frame_bgr):
        if not RECORD_ENABLED:
            return

        h, w = frame_bgr.shape[:2]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        uid = int(self._active_user_id or DEFAULT_USER_ID)
        file_key = f"record_{ts}"
        mp4_name = f"{file_key}_u{uid}.mp4"
        avi_name = f"{file_key}_u{uid}.avi"
        thumb_name = f"{file_key}_u{uid}.jpg"

        mp4_path = os.path.join(DIR_CLIPS, mp4_name)
        avi_path = os.path.join(DIR_CLIPS, avi_name)

        self._record_key = file_key
        self._record_file_name = mp4_name
        self._record_thumb_name = thumb_name

        for code in ("avc1", "H264"):
            writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*code), RECORD_FPS, (w, h))
            if writer is not None and writer.isOpened():
                self._writer = writer
                self._record_path = mp4_path
                self._record_started_at = time.time()
                return

        writer = cv2.VideoWriter(avi_path, cv2.VideoWriter_fourcc(*"MJPG"), RECORD_FPS, (w, h))
        if writer is not None and writer.isOpened():
            self._writer = writer
            self._record_path = avi_path
            self._record_started_at = time.time()
            self._record_file_name = avi_name
            return

        self._writer = None
        self._record_path = None
        self._record_started_at = None
        self._record_key = None
        self._record_file_name = None
        self._record_thumb_name = None

    def _close_writer(self):
        if self._writer:
            try:
                self._writer.release()
            except Exception:
                pass

        if self._record_path and self._record_path.lower().endswith(".mp4"):
            try:
                _faststart_mp4(self._record_path)
            except Exception:
                pass

        thumb_name = None
        if self._record_path and self._last_record_frame is not None:
            try:
                thumb_name = self._record_thumb_name
                thumb_path = os.path.join(DIR_THUMBS, thumb_name)
                cv2.imwrite(thumb_path, self._last_record_frame)
            except Exception:
                thumb_name = None

        if self._record_path and self._record_key and self._record_file_name:
            try:
                _upsert_recording_row(
                    user_id=int(self._active_user_id or DEFAULT_USER_ID),
                    file_key=str(self._record_key),
                    file_name=str(self._record_file_name),
                    file_path=str(self._record_path),
                    thumb_name=thumb_name,
                )
            except Exception:
                pass

        self._writer = None
        self._record_path = None
        self._record_started_at = None
        self._last_record_frame = None
        self._record_key = None
        self._record_file_name = None
        self._record_thumb_name = None

    def _handle_drop(self, now):
        if self._last_frame_ok_ts and (now - self._last_frame_ok_ts) >= RECORD_DROP_STOP_SEC:
            self._close_writer()
            if AUTO_STOP_ON_DROP:
                self.stop()

    def _loop(self):
        while True:
            if not self.is_running():
                break

            now = time.time()
            ok, frame = (False, None)

            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = (False, None)

            if not ok or frame is None:
                self._handle_drop(now)
                time.sleep(0.08)
                continue

            self._last_frame_ok_ts = now

            frame = cv2.resize(frame, (PANEL_W, PANEL_H))
            dt = max(now - self._last_ts, 1e-6)
            fps = 1.0 / dt
            self._last_ts = now

            self.metrics.update(frame, fps)
            dash = self.metrics.render_dashboard()

            out_img = dash if (RECORD_DASHBOARD and dash is not None) else frame

            if RECORD_ENABLED:
                if self._writer is None:
                    self._open_writer(out_img)
                if self._writer is not None:
                    try:
                        self._writer.write(out_img)
                        self._last_record_frame = out_img.copy()
                    except Exception:
                        self._close_writer()

            if dash is not None:
                ok2, jpg = cv2.imencode(".jpg", dash, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok2:
                    with self.metrics.lock:
                        self.metrics.last_jpeg = jpg.tobytes()

            time.sleep(0.01)

        self._close_writer()

    def status(self):
        with self.metrics.lock:
            last_at = self.metrics.last_frame_at
            jpg = self.metrics.last_jpeg

        age = None if last_at is None else (time.time() - last_at)
        has_frame = bool(jpg) and (age is None or age <= 2.5)

        return {
            "running": self.is_running(),
            "hasFrame": bool(has_frame),
            "secondsSinceFrame": None if age is None else round(age, 2),
            "recording": self.recording_status(),
        }

    def recording_status(self):
        return {
            "enabled": bool(RECORD_ENABLED),
            "path": self._record_path,
            "startedAt": self._record_started_at,
            "recordDashboard": bool(RECORD_DASHBOARD),
        }

_hub = CameraHub()

# =============================================================================
# GRACEFUL SHUTDOWN
# =============================================================================
def _shutdown(*_):
    try:
        _hub.stop()
    finally:
        os._exit(0)

signal.signal(signal.SIGINT, _shutdown)
signal.signal(signal.SIGTERM, _shutdown)
atexit.register(lambda: _hub.stop())

# =============================================================================
# KEYBOARD CONTROL
# =============================================================================
def _keyboard_controls():
    print("Keyboard control aktif. Ketik: start, stop, toggle, status, quit lalu Enter.")
    while True:
        line = sys.stdin.readline()
        if not line:
            time.sleep(0.2)
            continue
        cmd = line.strip().lower()

        if cmd == "start":
            ok = _hub.start(DEFAULT_USER_ID)
            print("[OK] started" if ok else "[ERR] camera not available")
        elif cmd == "stop":
            _hub.stop()
            print("[OK] stopped")
        elif cmd == "toggle":
            if _hub.is_running():
                _hub.stop()
                print("[OK] stopped")
            else:
                ok = _hub.start(DEFAULT_USER_ID)
                print("[OK] started" if ok else "[ERR] camera not available")
        elif cmd == "status":
            print(_hub.status())
        elif cmd in ("quit", "exit"):
            _hub.stop()
            print("[OK] bye")
            os._exit(0)

# =============================================================================
# CHAT ROUTES
# =============================================================================
@planner_bp.post("/chat/start")
def chat_start():
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            session_id, _ = _get_or_create_session(cur, user_id, None)
    return _ok({
        "sessionId": session_id,
        "welcome": "Hi, I’m Agronome Assistant. Tell me your crop and the symptoms you see."
    })

@planner_bp.post("/chat/message")
def chat_message():
    user_id = _need_user_id()
    body = request.json or {}

    session_id = str(body.get("sessionId") or "").strip() or None
    text = str(body.get("message") or "").strip()
    if not text:
        return _err("message is required")

    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        _ensure_chat_tables(con)

        with con.cursor() as cur:
            session_id, last_response_id = _get_or_create_session(cur, user_id, session_id)

            # simpan pesan user
            cur.execute(
                "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'user', %s)",
                (session_id, text),
            )

            AGRONOME_INSTRUCTIONS = """
You are Agronome Assistant, an in-app agronomy helper focused on crop problems.
Goal: help users diagnose and fix crop issues fast.

Rules:
- Reply in the same language as the user.
- Keep answers short, clear, actionable.
- If details are missing, ask 2–4 quick questions first: crop type, growth stage, symptoms (what/where), location + recent weather, watering/fertilizer/pesticide history, and whether they have a photo.
- Give up to 3 most likely causes, ordered by probability.
- Give “do today” steps and “next 7 days” steps.
- Use metric units.
- Prefer safe, practical actions (scouting, sanitation, cultural control). If mentioning chemicals, keep it general and tell the user to follow local label and safety instructions.
            """.strip()

            args = {
                "model": OPENAI_MODEL,
                "input": [{"role": "user", "content": text}],
                "store": True,
                "instructions": AGRONOME_INSTRUCTIONS,
            }
            if last_response_id:
                args["previous_response_id"] = last_response_id

            try:
                resp = client.responses.create(**args)
                assistant_text = (resp.output_text or "").strip()
                response_id = getattr(resp, "id", None)
            except Exception as e:
                return _err(f"openai error: {str(e)}", 500)

            if not assistant_text:
                assistant_text = "Sorry, I couldn't generate a reply."

            # simpan balasan assistant
            cur.execute(
                "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'assistant', %s)",
                (session_id, assistant_text),
            )

            # update last_response_id biar konteks nyambung
            if response_id:
                cur.execute(
                    "UPDATE chat_sessions SET last_response_id=%s WHERE id=%s AND user_id=%s",
                    (response_id, session_id, user_id),
                )

    return _ok({
        "sessionId": session_id,
        "reply": assistant_text,
    })

# =============================================================================
# SURVEY RECOMMENDATIONS ROUTE
# =============================================================================
@planner_bp.get("/surveys/recommendations")
def list_survey_recommendations():
    user_id = _need_user_id()

    try:
        limit = int(request.args.get("limit", 10))
    except Exception:
        limit = 10
    try:
        offset = int(request.args.get("offset", 0))
    except Exception:
        offset = 0

    if limit < 1:
        limit = 1
    if limit > 50:
        limit = 50
    if offset < 0:
        offset = 0

    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                """
                SELECT
                  r.id,
                  r.message,
                  r.priority_level,
                  r.is_read,
                  DATE_FORMAT(r.created_at, '%%Y-%%m-%%d %%H:%%i:%%s') AS createdAt,
                  i.image_key,
                  i.image_url
                FROM survey_recommendations r
                JOIN survey_images i ON i.id = r.image_id
                WHERE r.user_id=%s
                ORDER BY r.created_at DESC, r.id DESC
                LIMIT %s OFFSET %s
                """,
                (user_id, limit, offset),
            )
            rows = cur.fetchall()

    return _ok(rows)

# =============================================================================
# PLANNER ROUTES
# =============================================================================
@planner_bp.get("/planner/field-locations")
def get_field_locations():
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                "SELECT name FROM planner_field_locations WHERE user_id=%s ORDER BY name ASC",
                (user_id,),
            )
            rows = cur.fetchall()
    return _ok([r["name"] for r in rows])

@planner_bp.post("/planner/field-locations")
def add_field_location():
    user_id = _need_user_id()
    name = str((request.json or {}).get("name") or "").strip()
    if not name:
        return _err("name is required")
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            _ensure_field_location(cur, user_id, name)
    return _ok(True)

@planner_bp.get("/planner/mission-types")
def get_mission_types():
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                "SELECT name FROM planner_mission_types WHERE user_id=%s ORDER BY name ASC",
                (user_id,),
            )
            rows = cur.fetchall()
    return _ok([r["name"] for r in rows])

@planner_bp.post("/planner/mission-types")
def add_mission_type():
    user_id = _need_user_id()
    name = str((request.json or {}).get("name") or "").strip()
    if not name:
        return _err("name is required")
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            _ensure_mission_type(cur, user_id, name)
    return _ok(True)

@planner_bp.get("/planner/missions")
def list_missions():
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                """
                SELECT
                  m.id,
                  m.title,
                  fl.name AS fieldLocation,
                  mt.name AS missionType,
                  DATE_FORMAT(m.mission_date, '%%Y-%%m-%%d') AS date,
                  DATE_FORMAT(m.mission_time, '%%H:%%i') AS time,
                  COALESCE(m.notes, '') AS notes
                FROM planner_missions m
                JOIN planner_field_locations fl ON fl.id = m.field_location_id
                JOIN planner_mission_types mt ON mt.id = m.mission_type_id
                WHERE m.user_id=%s
                  AND (
                    m.mission_date > CURDATE()
                    OR (m.mission_date = CURDATE() AND m.mission_time >= CURTIME())
                  )
                ORDER BY m.mission_date ASC, m.mission_time ASC, m.id ASC
                """,
                (user_id,),
            )
            rows = cur.fetchall()
    return _ok(rows)

@planner_bp.post("/planner/missions")
def create_mission():
    user_id = _need_user_id()
    body = request.json or {}

    title = str(body.get("title") or "").strip()
    field_location = str(body.get("fieldLocation") or "").strip()
    mission_type = str(body.get("missionType") or "").strip()
    date_str = str(body.get("date") or "").strip()
    time_str = str(body.get("time") or "").strip()
    notes = str(body.get("notes") or "").strip()

    if not title or not field_location or not mission_type or not date_str or not time_str:
        return _err("title, fieldLocation, missionType, date, time are required")

    try:
        d, t = _parse_date_time(date_str, time_str)
    except ValueError as e:
        return _err(str(e))

    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            fl_id = _ensure_field_location(cur, user_id, field_location)
            mt_id = _ensure_mission_type(cur, user_id, mission_type)

            cur.execute(
                """
                INSERT INTO planner_missions
                  (user_id, title, field_location_id, mission_type_id, mission_date, mission_time, notes)
                VALUES
                  (%s, %s, %s, %s, %s, %s, %s)
                """,
                (user_id, title, fl_id, mt_id, d, t, notes),
            )
            new_id = int(cur.lastrowid)

    return _ok({"id": new_id}, 201)

@planner_bp.put("/planner/missions/<int:mission_id>")
def update_mission(mission_id: int):
    user_id = _need_user_id()
    body = request.json or {}

    title = str(body.get("title") or "").strip()
    field_location = str(body.get("fieldLocation") or "").strip()
    mission_type = str(body.get("missionType") or "").strip()
    date_str = str(body.get("date") or "").strip()
    time_str = str(body.get("time") or "").strip()
    notes = str(body.get("notes") or "").strip()

    if not title or not field_location or not mission_type or not date_str or not time_str:
        return _err("title, fieldLocation, missionType, date, time are required")

    try:
        d, t = _parse_date_time(date_str, time_str)
    except ValueError as e:
        return _err(str(e))

    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            fl_id = _ensure_field_location(cur, user_id, field_location)
            mt_id = _ensure_mission_type(cur, user_id, mission_type)

            cur.execute(
                """
                UPDATE planner_missions
                SET title=%s,
                    field_location_id=%s,
                    mission_type_id=%s,
                    mission_date=%s,
                    mission_time=%s,
                    notes=%s
                WHERE id=%s AND user_id=%s
                """,
                (title, fl_id, mt_id, d, t, notes, mission_id, user_id),
            )
            if cur.rowcount == 0:
                return _err("mission not found", 404)

    return _ok(True)

@planner_bp.delete("/planner/missions/<int:mission_id>")
def delete_mission(mission_id: int):
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                "DELETE FROM planner_missions WHERE id=%s AND user_id=%s",
                (mission_id, user_id),
            )
            if cur.rowcount == 0:
                return _err("mission not found", 404)
    return _ok(True)

# =============================================================================
# LIVE ROUTES
# =============================================================================
@planner_bp.post("/live/start")
def live_start():
    user_id = _need_user_id()
    ok = _hub.start(user_id)
    if not ok:
        return _err("camera not available", 503)
    return _ok(True)

@planner_bp.post("/live/stop")
def live_stop():
    _hub.stop()
    return _ok(True)

@planner_bp.get("/live/status")
def live_status():
    return _ok(_hub.status())

@planner_bp.get("/live/stream")
def live_stream():
    if not _hub.is_running():
        return _err("camera stopped", 409)

    def gen():
        try:
            while True:
                if not _hub.is_running():
                    break

                with _hub.metrics.lock:
                    jpg = _hub.metrics.last_jpeg
                    last_at = _hub.metrics.last_frame_at

                if not jpg:
                    if last_at and (time.time() - last_at) > 2.5:
                        break
                    time.sleep(0.05)
                    continue

                if last_at and (time.time() - last_at) > 2.5:
                    break

                yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.04)
        except GeneratorExit:
            return
        except Exception:
            return

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@planner_bp.post("/live/snapshot")
def live_snapshot():
    try:
        if not _hub.is_running():
            return _err("camera stopped", 409)

        user_id = _need_user_id()

        shot_path, shot_file = _hub.metrics.save_shot()
        report_path, report_file = _hub.metrics.write_report()
        if not shot_file:
            return _err("no frame yet, try again", 409)

        summary = _hub.metrics.session_summary_dict()

        shot_url = f"/shots/{shot_file}"
        report_url = f"/reports/{report_file}"

        ai_placeholder = {
            "status": "processing",
            "priority_level": 2,
            "confidence": 0.0,
            "summary": "AI sedang memproses."
        }

        with _conn() as con:
            _ensure_all_tables_once()
            _ensure_user(con, int(user_id))
            with con.cursor() as cur:
                analysis_id = _insert_agrovision_analysis_cur(
                    cur=cur,
                    user_id=user_id,
                    summary=summary,
                    shot_file=shot_file,
                    report_file=report_file,
                    ai=ai_placeholder,
                )

                image_key = os.path.splitext(shot_file)[0]
                image_id = _insert_survey_image_cur(
                    cur=cur,
                    user_id=user_id,
                    image_key=image_key,
                    image_url=shot_url,
                    captured_at=datetime.now(),
                )

                reco_id = _insert_survey_recommendation_cur(
                    cur=cur,
                    user_id=user_id,
                    image_id=image_id,
                    message="Snapshot tersimpan. AI sedang proses.",
                    priority_level=2,
                )

        EXEC.submit(_run_ai_job, analysis_id, reco_id, summary, shot_path)

        return _ok({
            "version": "snapshot_v3_async",
            "shotFile": shot_file,
            "shotUrl": shot_url,
            "reportFile": report_file,
            "reportUrl": report_url,
            "analysisId": analysis_id,
            "surveyImageId": image_id,
            "recommendationId": reco_id,
            "ai": ai_placeholder,
        })

    except Exception as e:
        print("SNAPSHOT_ERROR:", repr(e))
        return _err(f"snapshot failed: {e}", 500)

# =============================================================================
# RECORDINGS LIST + SERVE
# =============================================================================
@planner_bp.get("/live/recordings")
def live_recordings():
    user_id = _need_user_id()
    with _conn() as con:
        _ensure_all_tables_once()
        _ensure_user(con, user_id)
        with con.cursor() as cur:
            cur.execute(
                """
                SELECT
                  id,
                  file_name AS file,
                  size,
                  UNIX_TIMESTAMP(created_at) AS createdAt,
                  file_url AS url,
                  thumb_url AS thumbUrl
                FROM live_recordings
                WHERE user_id=%s
                ORDER BY created_at DESC, id DESC
                """,
                (user_id,),
            )
            rows = cur.fetchall()
    return _ok(rows)

@planner_bp.get("/clips/<path:filename>")
def serve_clip(filename):
    full_path = os.path.join(DIR_CLIPS, filename)
    if not os.path.exists(full_path):
        return _err("file not found", 404)

    if not filename.lower().endswith(".mp4"):
        return _err("only mp4 supported on iOS", 415)

    size = os.path.getsize(full_path)
    mime = "video/mp4"

    range_header = request.headers.get("Range")
    if not range_header:
        resp = send_file(full_path, mimetype=mime, conditional=True)
        resp.headers["Accept-Ranges"] = "bytes"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    try:
        units, rng = range_header.split("=", 1)
        if units.strip() != "bytes":
            raise ValueError()

        start_s, end_s = (rng.split("-", 1) + [""])[:2]

        if start_s.strip() == "" and end_s.strip() != "":
            suffix = int(end_s)
            if suffix <= 0:
                raise ValueError()
            start = max(size - suffix, 0)
            end = size - 1
        else:
            start = int(start_s) if start_s.strip() else 0
            end = int(end_s) if end_s.strip() else size - 1

        if start < 0 or end < 0 or start >= size:
            resp = Response(status=416)
            resp.headers["Content-Range"] = f"bytes */{size}"
            return resp

        end = min(end, size - 1)
        if start > end:
            raise ValueError()
    except Exception:
        resp = Response(status=416)
        resp.headers["Content-Range"] = f"bytes */{size}"
        return resp

    length = end - start + 1

    def generate():
        with open(full_path, "rb") as f:
            f.seek(start)
            remaining = length
            chunk = 1024 * 512
            while remaining > 0:
                data = f.read(min(chunk, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    resp = Response(generate(), status=206, mimetype=mime)
    resp.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    resp.headers["Accept-Ranges"] = "bytes"
    resp.headers["Content-Length"] = str(length)
    resp.headers["Cache-Control"] = "no-store"
    return resp

@planner_bp.get("/shots/<path:filename>")
def serve_shot(filename):
    return send_from_directory(DIR_SHOTS, filename, as_attachment=False)

@planner_bp.get("/reports/<path:filename>")
def serve_report(filename):
    return send_from_directory(DIR_REPORTS, filename, as_attachment=False)

@planner_bp.get("/clips/thumbs/<path:filename>")
def serve_thumb(filename):
    return send_from_directory(DIR_THUMBS, filename, as_attachment=False)

# =============================================================================
# APP
# =============================================================================
def create_app():
    app = Flask(__name__)
    CORS(app)
    app.register_blueprint(planner_bp)
    return app

if __name__ == "__main__":
    _ensure_all_tables_once()
    threading.Thread(target=_keyboard_controls, daemon=True).start()
    app = create_app()
    app.run(host="0.0.0.0", port=5015, debug=True, use_reloader=False, threaded=True)

# // Tutorial singkat pemakaian (biar kamu tempel sendiri)

#  1) Backend
#  - Jalankan: python app.py
#  - Default jalan di: [http:0.0.0.0:5015](http:0.0.0.0:5015)
#  - Kalau pakai HP fisik, ganti baseUrl Flutter ke IP LAN laptop/PC, contoh: [http://192.168.1.10:5015](http://192.168.1.10:5015)
#  - Kalau DEMO_MODE=1, backend pakai dummy stream, bukan kamera asli
#  - STREAM_SOURCE bisa "0" (webcam), atau path video, atau RTSP/URL kalau OpenCV support

#  2) Endpoint penting
#  - POST /live/start        -> mulai ambil frame (buka camera)
#  - POST /live/stop         -> stop dan release camera
#  - GET  /live/status       -> cek running + hasFrame + secondsSinceFrame
#  - GET  /live/stream       -> MJPEG stream (Normal camera feed muncul di panel kanan bawah)
#  - POST /live/snapshot     -> simpan screenshot + report (balikkan shotFile + reportFile)
#  - GET  /live/recordings   -> list hasil rekaman
#  - GET  /clips/<file>      -> akses video rekaman
#  - GET  /clips/thumbs/<jpg>-> akses thumbnail

#  3) Flutter setup
#  - Tambah dependencies di pubspec.yaml:
#    http: ^1.2.2
#    flutter_mjpeg: ^2.0.4
#  - Set LiveApi.baseUrl ke server kamu
#  - Pastikan AndroidManifest allow cleartext HTTP kalau pakai http:
#    android:usesCleartextTraffic="true"

#  4) Cara pakai di UI
#  - Tombol play: panggil LiveApi.start(), set running=true, refresh nonce biar stream reload
#  - Tombol pause: panggil LiveApi.stop(), set running=false (Mjpeg isLive=false, stream putus)
#  - Tombol snapshot: panggil LiveApi.takeSnapshot() saat running=true
#  - Tab Recording: panggil LiveApi.recordings() lalu tampilkan thumbUrl + file

#  5) Kalau stream hitam / "Check camera!"
#  - Cek /live/status: running=true tapi hasFrame=false berarti kamera tidak kirim frame
#  - Cek permission OS buat akses kamera
#  - Coba ganti STREAM_SOURCE (0, 1, dst) atau coba kamera lain
#  - Pastikan firewall tidak blok port 5015

#  6) Catatan recording
#  - RECORD_ENABLED=1 akan bikin file di outputs/clips
#  - RECORD_DASHBOARD=1 artinya yang direkam itu dashboard 2x2 (bukan raw frame)
#  - Kalau frame drop lebih dari RECORD_DROP_STOP_SEC, writer akan close dan opsional stop kamera

#  7) Control options (tambahan)
#  - Kontrol via UI (Flutter):
#    - Play  -> POST /live/start
#    - Stop  -> POST /live/stop
#    - Poll status tiap 1-2 detik -> GET /live/status
#    - Kalau secondsSinceFrame > 2.5 atau hasFrame=false -> tampilkan popup "Check camera!"
#
#  - Kontrol via keyboard (server terminal):
#    - Ketik "start"  lalu Enter -> mulai camera
#    - Ketik "stop"   lalu Enter -> stop camera
#    - Ketik "toggle" lalu Enter -> start/stop cepat
#    - Ketik "status" lalu Enter -> print status JSON
#    - Ketik "quit"   lalu Enter -> stop lalu exit paksa
#
#  - Kontrol via curl (manual test):
#    - Start:  curl -X POST http:SERVER_IP:5015/live/start
#    - Stop:   curl -X POST http://SERVER_IP:5015/live/stop
#    - Status: curl http://SERVER_IP:5015/live/status

#  8) Checklist cepat test
#  - Buka browser: http://SERVER_IP:5015/live/status
#  - POST start, lalu buka: http://SERVER_IP:5015/live/stream
#  - Tekan snapshot, cek outputs/shots dan outputs/reports

# fn.         android:networkSecurityConfig="@xml/network_security_config"
# network_security_config.xml: in AndroidManifest.xml. DONT FORGET To ADD THIS IF USING HTTP!
