import io
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw, ImageFont, ImageOps
from werkzeug.utils import secure_filename

from src.cv_engine import PRESET_COLORS, CarPaintEngine

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
UPLOADS_DIR = ASSETS_DIR / "uploads"
CAPTURES_DIR = ASSETS_DIR / "captures"

ASSETS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)
CAPTURES_DIR.mkdir(exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # Maksimal upload 300 MB


def find_default_media() -> tuple[Optional[str], str]:
    """Cari video/foto pertama yang tersedia di folder assets/ atau assets/uploads/."""
    for folder in (ASSETS_DIR, UPLOADS_DIR):
        for path in sorted(folder.iterdir()):
            if path.is_file():
                ext = path.suffix.lower()
                if ext in VIDEO_EXTENSIONS:
                    return str(path), "video"
                if ext in IMAGE_EXTENSIONS:
                    return str(path), "photo"
    return None, "video"


def load_image_bgr(path: str) -> Optional[np.ndarray]:
    """Muat foto dengan perbaikan orientasi EXIF otomatis agar foto HP tidak miring."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.array(img)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imread(path)


def crop_to_portrait(frame: np.ndarray, ratio_w: int = 9, ratio_h: int = 16) -> np.ndarray:
    """Potong bagian tengah frame webcam landscape menjadi rasio portrait 9:16."""
    h, w = frame.shape[:2]
    if h >= w:
        return frame
    target_w = max(2, int(round(h * (ratio_w / float(ratio_h)))))
    if target_w >= w:
        return frame
    x1 = (w - target_w) // 2
    return frame[:, x1 : x1 + target_w].copy()


def _load_ui_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Cari font sans-serif sistem (Windows/macOS/Linux) untuk Studio Spec Card yang tajam."""
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def add_studio_spec_card(
    snap_bgr: np.ndarray, hex_color: str, finish: str, split_ratio: float
) -> np.ndarray:
    """Tambahkan Studio Spec Card putih minimalis di bawah hasil capture."""
    h, w = snap_bgr.shape[:2]

    # Gambar garis pembagi tipis pada hasil capture jika sedang mode split
    if 0.01 < split_ratio < 0.99:
        split_x = int(w * split_ratio)
        cv2.line(snap_bgr, (split_x, 0), (split_x, h), (245, 245, 243), 1, cv2.LINE_AA)

    # Cari nama warna katalog yang cocok dengan kode HEX
    hex_upper = hex_color.upper()
    paint_name = "Custom Paint"
    for name, code in PRESET_COLORS.items():
        if code.upper() == hex_upper:
            paint_name = name
            break

    finish_upper = finish.upper()
    rgb_hex = hex_upper.lstrip("#")
    swatch_rgb = (
        int(rgb_hex[0:2], 16),
        int(rgb_hex[2:4], 16),
        int(rgb_hex[4:6], 16),
    )

    is_narrow = w < 540
    bar_h = 74 if is_narrow else 64
    pad_x = 18 if is_narrow else 24

    snap_rgb = cv2.cvtColor(snap_bgr, cv2.COLOR_BGR2RGB)
    canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
    canvas.paste(Image.fromarray(snap_rgb), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Garis pemisah tipis antara foto dan spec card
    draw.line([(0, h), (w, h)], fill=(227, 226, 221), width=1)

    font_brand_b = _load_ui_font(15 if is_narrow else 17, bold=True)
    font_brand_l = _load_ui_font(15 if is_narrow else 17, bold=False)
    font_spec_b = _load_ui_font(13 if is_narrow else 14, bold=True)
    font_spec_m = _load_ui_font(12 if is_narrow else 13, bold=False)

    if is_narrow:
        # Layout 2 baris rapi untuk gambar Portrait (9:16)
        y1 = h + 13
        draw.text((pad_x, y1), "YOURCAR", fill=(17, 17, 17), font=font_brand_b)
        bw = draw.textlength("YOURCAR ", font=font_brand_b)
        draw.text((pad_x + bw, y1), "STUDIO", fill=(115, 115, 110), font=font_brand_l)

        # Badge finish di kanan atas
        fin_w = draw.textlength(finish_upper, font=font_spec_m)
        pill_x1 = w - pad_x - fin_w - 18
        pill_x2 = w - pad_x
        draw.rounded_rectangle(
            [(pill_x1, y1 - 2), (pill_x2, y1 + 19)],
            radius=10,
            fill=(242, 240, 235),
            outline=(214, 212, 206),
            width=1,
        )
        draw.text((pill_x1 + 9, y1 + 1), finish_upper, fill=(24, 24, 24), font=font_spec_m)

        # Baris 2: bulatan swatch + nama warna + HEX
        y2 = h + 42
        r = 7
        cx = pad_x + r
        cy = y2 + 7
        draw.ellipse(
            [(cx - r, cy - r), (cx + r, cy + r)],
            fill=swatch_rgb,
            outline=(180, 180, 176),
            width=1,
        )
        draw.text((cx + r + 8, y2), paint_name, fill=(20, 20, 20), font=font_spec_b)
        nw = draw.textlength(paint_name + "   ", font=font_spec_b)
        draw.text((cx + r + 8 + nw, y2 + 1), hex_upper, fill=(110, 110, 106), font=font_spec_m)
    else:
        # Layout 1 baris lebar untuk gambar Landscape
        mid_y = h + (bar_h // 2)
        draw.text((pad_x, mid_y - 10), "YOURCAR", fill=(17, 17, 17), font=font_brand_b)
        bw = draw.textlength("YOURCAR ", font=font_brand_b)
        draw.text((pad_x + bw, mid_y - 10), "STUDIO", fill=(115, 115, 110), font=font_brand_l)

        spec_meta = f"{hex_upper}  |  {finish_upper}"
        w_meta = draw.textlength(spec_meta, font=font_spec_m)
        w_name = draw.textlength(paint_name + "   ", font=font_spec_b)
        r = 8
        total_right = (r * 2) + 10 + w_name + w_meta
        rx = w - pad_x - total_right

        draw.ellipse(
            [(rx, mid_y - r), (rx + r * 2, mid_y + r)],
            fill=swatch_rgb,
            outline=(175, 175, 170),
            width=1,
        )
        draw.text((rx + r * 2 + 10, mid_y - 9), paint_name, fill=(18, 18, 18), font=font_spec_b)
        draw.text(
            (rx + r * 2 + 10 + w_name, mid_y - 8),
            spec_meta,
            fill=(105, 105, 100),
            font=font_spec_m,
        )

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def make_placeholder_frame(message: str, subtext: str = "", portrait: bool = False) -> np.ndarray:
    """Buat frame studio kosong rapi jika belum ada media atau webcam gagal dibuka."""
    if portrait:
        canvas = np.full((720, 405, 3), (239, 242, 244), dtype=np.uint8)
        cv2.putText(canvas, "YOURCAR STUDIO", (85, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 32), 2, cv2.LINE_AA)
        cv2.putText(canvas, message, (38, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (95, 95, 98), 1, cv2.LINE_AA)
        if subtext:
            cv2.putText(canvas, subtext, (44, 396), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 130, 132), 1, cv2.LINE_AA)
        return canvas

    canvas = np.full((540, 960, 3), (239, 242, 244), dtype=np.uint8)
    cv2.putText(canvas, "YOURCAR STUDIO", (355, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 32), 2, cv2.LINE_AA)
    cv2.putText(canvas, message, (240, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (95, 95, 98), 1, cv2.LINE_AA)
    if subtext:
        cv2.putText(canvas, subtext, (255, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 130, 132), 1, cv2.LINE_AA)
    return canvas


class StudioStreamManager:
    """Pengelola stream thread-safe (Video, Foto HD, Pause/Play, & Live Webcam Portrait)."""

    def __init__(self) -> None:
        self.engine = CarPaintEngine()
        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()

        default_path, default_type = find_default_media()
        self.source_mode: str = "video"          # "video" (Photo/Video) atau "webcam"
        self.media_type: str = default_type      # "video" atau "photo"
        self.media_path: Optional[str] = default_path
        self.paused: bool = False

        self.cap: Optional[cv2.VideoCapture] = None
        self.photo_frame: Optional[np.ndarray] = None
        self.current_raw_frame: Optional[np.ndarray] = None

        self.latest_frame: Optional[np.ndarray] = None
        self.latest_jpeg: Optional[bytes] = None
        self.frame_seq: int = 0
        self.config_version: int = 1
        self.latest_metrics: dict = {
            "fps": 0.0,
            "car_detected": False,
            "plate_detected": False,
            "color_locked": False,
            "backend": self.engine.vehicle_backend,
        }
        self._running = True

        self._open_active_source()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _open_active_source(self) -> None:
        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.photo_frame = None
            self.current_raw_frame = None

            if self.source_mode == "webcam":
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.cap = cap
            elif self.media_path and Path(self.media_path).exists():
                if self.media_type == "photo":
                    self.photo_frame = load_image_bgr(self.media_path)
                    self.current_raw_frame = self.photo_frame
                else:
                    cap = cv2.VideoCapture(self.media_path)
                    if cap.isOpened():
                        self.cap = cap

            with self.lock:
                self.paused = False
                self.config_version += 1
            self.engine.reset_body_color()
            self.engine.clear_manual_plate()

    def set_source_mode(self, mode: str) -> dict:
        mode = "webcam" if mode == "webcam" else "video"
        with self.lock:
            self.source_mode = mode
            if mode == "video" and not self.media_path:
                self.media_path, self.media_type = find_default_media()
        self._open_active_source()
        return self.get_status()

    def set_media_file(self, path: str, media_type: str) -> dict:
        with self.lock:
            self.media_path = path
            self.media_type = media_type
            self.source_mode = "video"
            self.paused = False
        self._open_active_source()
        return self.get_status()

    def set_paused(self, paused: Optional[bool] = None) -> dict:
        with self.lock:
            if self.source_mode == "video" and self.media_type == "video":
                self.paused = (not self.paused) if paused is None else bool(paused)
                self.config_version += 1
        return self.get_status()

    def update_config(self, data: dict) -> dict:
        with self.lock:
            if "hex_color" in data and isinstance(data["hex_color"], str):
                cleaned = data["hex_color"].strip()
                if not cleaned.startswith("#"):
                    cleaned = "#" + cleaned
                if len(cleaned) == 7:
                    self.engine.hex_color = cleaned.upper()

            if "finish" in data and data["finish"] in ("glossy", "matte"):
                self.engine.finish = data["finish"]

            if "intensity" in data:
                val = float(data["intensity"])
                self.engine.intensity = max(0.0, min(1.0, val))

            if "split_ratio" in data:
                val = float(data["split_ratio"])
                self.engine.split_ratio = max(0.0, min(1.0, val))

            if "inspector" in data:
                self.engine.inspector_enabled = bool(data["inspector"])

            self.config_version += 1
        return self.get_status()

    def lock_color_normalized(self, nx: float, ny: float) -> bool:
        with self.lock:
            if self.engine._last_resized_frame is None:
                return False
            h, w = self.engine._last_resized_frame.shape[:2]
            px = int(np.clip(nx, 0.0, 1.0) * (w - 1))
            py = int(np.clip(ny, 0.0, 1.0) * (h - 1))
            ok = self.engine.lock_body_color_at(px, py)
            self.config_version += 1
            return ok

    def reset_color(self) -> None:
        with self.lock:
            self.engine.reset_body_color()
            self.config_version += 1

    def get_status(self) -> dict:
        with self.lock:
            return {
                "source_mode": self.source_mode,
                "media_type": self.media_type,
                "video_name": Path(self.media_path).name if self.media_path else None,
                "paused": self.paused,
                "hex_color": self.engine.hex_color,
                "finish": self.engine.finish,
                "intensity": round(self.engine.intensity, 2),
                "split_ratio": round(self.engine.split_ratio, 2),
                "inspector": self.engine.inspector_enabled,
                "fps": self.latest_metrics.get("fps", 0.0),
                "car_detected": self.latest_metrics.get("car_detected", False),
                "plate_detected": False,
                "backend": self.engine.vehicle_backend,
                "color_locked": self.engine.locked_body_lab is not None,
            }

    def capture_png(self) -> Optional[tuple[bytes, str]]:
        with self.lock:
            if self.latest_frame is None:
                return None
            snap = self.latest_frame.copy()
            split = self.engine.split_ratio
            hex_c = self.engine.hex_color
            finish = self.engine.finish

        # Tambahkan Studio Spec Card profesional di bawah foto capture
        final_card = add_studio_spec_card(snap, hex_c, finish, split)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"yourcar_{hex_c.lstrip('#')}_{finish}_{timestamp}.png"
        save_path = CAPTURES_DIR / filename
        cv2.imwrite(str(save_path), final_card)

        ok, buf = cv2.imencode(".png", final_card)
        if not ok:
            return None
        return buf.tobytes(), filename

    def _loop(self) -> None:
        last_static_ver = -1
        while self._running:
            with self.lock:
                mode = self.source_mode
                m_type = self.media_type
                is_paused = self.paused
                cfg_ver = self.config_version
                hex_c = self.engine.hex_color
                finish = self.engine.finish
                intensity = self.engine.intensity
                split_ratio = self.engine.split_ratio
                inspector = self.engine.inspector_enabled

            is_webcam = mode == "webcam"
            is_photo = (mode == "video") and (m_type == "photo")
            use_static = is_photo or (mode == "video" and is_paused and self.current_raw_frame is not None)

            # Mode Foto HD atau Video Pause: hanya render ulang jika tombol/slider diubah (0% beban idle)
            if use_static:
                if cfg_ver == last_static_ver:
                    time.sleep(0.02)
                    continue

                raw = self.photo_frame if is_photo else self.current_raw_frame
                if raw is None:
                    placeholder = make_placeholder_frame(
                        "Gagal membaca file foto",
                        "Unggah foto .jpg atau .png lain",
                        portrait=False,
                    )
                    ok, jpeg = cv2.imencode(".jpg", placeholder, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if ok:
                        with self.lock:
                            self.latest_frame = placeholder
                            self.latest_jpeg = jpeg.tobytes()
                            self.frame_seq += 1
                    last_static_ver = cfg_ver
                    time.sleep(0.15)
                    continue

                processed, metrics = self.engine.process_frame(
                    raw,
                    hex_color=hex_c,
                    finish=finish,
                    intensity=intensity,
                    split_ratio=split_ratio,
                    inspector=inspector,
                    draw_divider=False,
                    is_webcam=False,
                    is_static=True,
                    high_res=is_photo,
                )

                jpeg_q = 92 if is_photo else 86
                ok, jpeg = cv2.imencode(".jpg", processed, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                if ok:
                    with self.lock:
                        self.latest_frame = processed
                        self.latest_jpeg = jpeg.tobytes()
                        self.latest_metrics = metrics
                        self.frame_seq += 1
                last_static_ver = cfg_ver
                continue

            # Mode Video Berjalan atau Live Webcam
            last_static_ver = -1
            frame = None
            with self.cap_lock:
                if self.cap is not None and self.cap.isOpened():
                    ret, raw = self.cap.read()
                    if not ret and not is_webcam:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, raw = self.cap.read()
                    if ret:
                        frame = raw

            if frame is None:
                placeholder = (
                    make_placeholder_frame(
                        "Webcam tidak tersedia",
                        "Cek izin kamera lalu klik Live Webcam",
                        portrait=True,
                    )
                    if is_webcam
                    else make_placeholder_frame(
                        "Belum ada foto/video mobil dimuat",
                        "Klik 'Upload Media' di atas untuk memilih foto atau video",
                        portrait=False,
                    )
                )
                ok, jpeg = cv2.imencode(".jpg", placeholder, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                if ok:
                    with self.lock:
                        self.latest_frame = placeholder
                        self.latest_jpeg = jpeg.tobytes()
                        self.frame_seq += 1
                time.sleep(0.25)
                continue

            if is_webcam:
                frame = crop_to_portrait(frame, 9, 16)

            self.current_raw_frame = frame

            processed, metrics = self.engine.process_frame(
                frame,
                hex_color=hex_c,
                finish=finish,
                intensity=intensity,
                split_ratio=split_ratio,
                inspector=inspector,
                draw_divider=False,
                is_webcam=is_webcam,
                is_static=False,
                high_res=False,
            )

            ok, jpeg = cv2.imencode(".jpg", processed, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                with self.lock:
                    self.latest_frame = processed
                    self.latest_jpeg = jpeg.tobytes()
                    self.latest_metrics = metrics
                    self.frame_seq += 1

            time.sleep(0.002)


studio = StudioStreamManager()


def mjpeg_generator():
    last_seq = -1
    while True:
        with studio.lock:
            seq = studio.frame_seq
            chunk = studio.latest_jpeg
        if chunk is not None and seq != last_seq:
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + chunk + b"\r\n"
            )
        else:
            time.sleep(0.01)


@app.route("/")
def index():
    return render_template("index.html", presets=PRESET_COLORS, status=studio.get_status())


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(studio.get_status())


@app.route("/api/config", methods=["POST"])
def api_config():
    data = request.get_json(silent=True) or {}
    return jsonify(studio.update_config(data))


@app.route("/api/source", methods=["POST"])
def api_source():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "video")
    return jsonify(studio.set_source_mode(mode))


@app.route("/api/playback", methods=["POST"])
def api_playback():
    data = request.get_json(silent=True) or {}
    if "paused" in data:
        return jsonify(studio.set_paused(bool(data["paused"])))
    return jsonify(studio.set_paused(None))


@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("media") or request.files.get("video")
    if file is None:
        return jsonify({"error": "No media file provided"}), 400
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Format tidak didukung. Gunakan .mp4, .mov, .jpg, atau .png"}), 400

    media_type = "photo" if ext in IMAGE_EXTENSIONS else "video"
    safe_name = secure_filename(file.filename)
    save_path = UPLOADS_DIR / safe_name
    file.save(str(save_path))
    status = studio.set_media_file(str(save_path), media_type)
    return jsonify(status)


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    data = request.get_json(silent=True) or {}
    if data.get("action") == "reset":
        studio.reset_color()
        return jsonify(studio.get_status())

    nx = float(data.get("nx", 0.5))
    ny = float(data.get("ny", 0.5))
    locked = studio.lock_color_normalized(nx, ny)
    resp = studio.get_status()
    resp["locked_ok"] = locked
    return jsonify(resp)


@app.route("/api/capture", methods=["GET"])
def api_capture():
    result = studio.capture_png()
    if result is None:
        return jsonify({"error": "Belum ada frame untuk di-capture"}), 400
    png_bytes, filename = result
    return send_file(
        io.BytesIO(png_bytes),
        mimetype="image/png",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    print("http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)