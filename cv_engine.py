import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Katalog 8 warna otomotif cerah (ramah terhadap tepi mask & tetap terlihat jelas di demo)
PRESET_COLORS: Dict[str, str] = {
    "Miami Blue": "#26B5D8",
    "Gulf Blue": "#6EB5F0",
    "Mint Green": "#58D4A8",
    "Acid Lime": "#A6DC38",
    "Speed Yellow": "#F2CA27",
    "Papaya Orange": "#F57A34",
    "Coral Red": "#EF535B",
    "Nardo Grey": "#A3A8AD",
}

# Pisahkan kelas panel cat mulus vs bumper (berisi grille/air-intake) vs komponen non-cat
SMOOTH_PANEL_KEYWORDS = ("hood", "door", "trunk", "tailgate", "fender", "roof", "quarter", "panel")
BUMPER_KEYWORDS = ("bumper",)
EXCLUDE_PART_KEYWORDS = (
    "glass", "window", "windshield", "light", "lamp", "wheel", "tire", "mirror", "grille", "plate"
)

# Ukuran input tetap agar 100% kompatibel dengan model ekspor OpenVINO & ONNX
VEHICLE_IMGSZ = 448
PARTS_IMGSZ = 352


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Konversi kode HEX (misal '#26B5D8') menjadi tuple (B, G, R)."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (216, 181, 38)
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (216, 181, 38)


def fast_guided_filter(
    guide_gray: np.ndarray, src_mask: np.ndarray, radius: int = 3, eps: float = 0.0018
) -> np.ndarray:
    """Edge-aware Guided Filter agar batas cat menempel tajam di tepi kaca, lampu, dan panel."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    I = guide_gray.astype(np.float32) / 255.0
    p = src_mask.astype(np.float32) / 255.0

    mean_I = cv2.boxFilter(I, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_Ip = cv2.boxFilter(I * p, -1, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, -1, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0)


class CarPaintEngine:
    """Core Computer Vision Engine (Affine Optical Flow + OpenVINO/ONNX Auto-Loader + Static Cache)."""

    def __init__(
        self,
        model_path: str = "yolo11n-seg.pt",
        parts_model_path: Optional[str] = None,
        max_dim: int = 720,
        high_res_dim: int = 1280,
        keyframe_interval: int = 3,
        dark_threshold: int = 66,
        color_tolerance: float = 36.0,
    ) -> None:
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.max_dim = max_dim
        self.high_res_dim = high_res_dim
        self.keyframe_interval = max(1, keyframe_interval)
        self.dark_threshold = dark_threshold
        self.color_tolerance = color_tolerance

        # Muat Vehicle Model (otomatis pilih OpenVINO/ONNX jika di CPU dan sudah diekspor)
        veh_resolved, self.vehicle_backend = self._resolve_optimized_model(model_path, "yolo11n-seg")
        print(f"[INFO] Device: {'CUDA GPU' if self.device == 0 else 'CPU'} | Vehicle Model: {veh_resolved} ({self.vehicle_backend})")
        self.model = YOLO(str(veh_resolved), task="segment")

        # Muat Car-Parts Segmentation Model (carparts_best)
        self.parts_model: Optional[YOLO] = None
        self.parts_backend: str = "NONE"
        parts_resolved, parts_backend = self._resolve_optimized_model(parts_model_path, "carparts_best", required=False)
        if parts_resolved is not None:
            self.parts_backend = parts_backend
            print(f"[INFO] Car-Parts Model: {parts_resolved} ({self.parts_backend})")
            self.parts_model = YOLO(str(parts_resolved), task="segment")
        else:
            print("[INFO] carparts_best.pt belum ditemukan, berjalan di mode fallback klasik.")

        # State konfigurasi aktif
        self.hex_color: str = "#26B5D8"   # Default: Miami Blue
        self.finish: str = "glossy"       # "glossy" atau "matte"
        self.intensity: float = 0.92      # 0.0 - 1.0
        self.split_ratio: float = 0.50    # 0.0 - 1.0 (kiri Original, kanan Custom)
        self.inspector_enabled: bool = False

        # Warna cat bodi asli (otomatis atau dikunci lewat klik user)
        self._auto_body_lab: Optional[np.ndarray] = None
        self.locked_body_lab: Optional[np.ndarray] = None
        self._last_resized_frame: Optional[np.ndarray] = None
        self._last_mode_tag: str = "FALLBACK"

        # Cache Keyframe + Affine Optical Flow Tracking
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_small_gray: Optional[np.ndarray] = None
        self._prev_yolo_mask: Optional[np.ndarray] = None
        self._prev_smooth_full: Optional[np.ndarray] = None
        self._prev_bumper_full: Optional[np.ndarray] = None
        self._prev_excl_full: Optional[np.ndarray] = None
        self._prev_alpha_full: Optional[np.ndarray] = None
        self._prev_parts_ok: bool = False
        self._frames_since_keyframe: int = 0
        self._miss_count: int = 0

        # Cache Khusus Foto Resolusi Tinggi & Video Pause (recolor instan tanpa jalankan ulang YOLO)
        self._static_frame_id: Optional[int] = None
        self._static_cache_dirty: bool = True
        self._static_cache: Optional[dict] = None

        # Kernel morfologi
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._kernel_excl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_grille = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # Pelacakan FPS
        self._last_time = time.perf_counter()
        self.fps: float = 0.0

    def _resolve_optimized_model(
        self, explicit_path: Optional[str], stem: str, required: bool = True
    ) -> Tuple[Optional[Path], str]:
        """Prioritaskan OpenVINO -> ONNX -> PyTorch (.pt) ketika berjalan di CPU."""
        project_root = Path(__file__).resolve().parent.parent
        search_dirs = [project_root, Path.cwd(), project_root / "models"]

        # Jika running di CPU, cek model terakselerasi OpenVINO atau ONNX terlebih dahulu
        if self.device == "cpu":
            for d in search_dirs:
                ov_dir = d / f"{stem}_openvino_model"
                if ov_dir.is_dir() and any(ov_dir.glob("*.xml")):
                    return ov_dir, "OPENVINO"
            for d in search_dirs:
                onnx_file = d / f"{stem}.onnx"
                if onnx_file.is_file():
                    return onnx_file, "ONNX"

        if explicit_path:
            p = Path(explicit_path)
            if p.exists():
                return p, "PYTORCH"

        for d in search_dirs:
            pt_file = d / f"{stem}.pt"
            if pt_file.is_file():
                return pt_file, "PYTORCH"

        if required and explicit_path:
            return Path(explicit_path), "PYTORCH"
        return None, "NONE"

    def _clear_tracking_cache(self) -> None:
        self._prev_gray = None
        self._prev_small_gray = None
        self._prev_yolo_mask = None
        self._prev_smooth_full = None
        self._prev_bumper_full = None
        self._prev_excl_full = None
        self._prev_alpha_full = None
        self._prev_parts_ok = False
        self._frames_since_keyframe = 0
        self._miss_count = 0

    def invalidate_static_cache(self) -> None:
        """Tandai cache foto/pause agar segmentasi dihitung ulang pada render berikutnya."""
        self._static_cache_dirty = True
        self._static_cache = None
        self._static_frame_id = None

    def lock_body_color_at(self, x: int, y: int) -> bool:
        """Kunci warna cat asli mobil berdasarkan titik klik user pada frame preview."""
        if self._last_resized_frame is None:
            return False
        h, w = self._last_resized_frame.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return False

        x1, x2 = max(0, x - 4), min(w, x + 5)
        y1, y2 = max(0, y - 4), min(h, y + 5)
        patch = self._last_resized_frame[y1:y2, x1:x2]
        patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        self.locked_body_lab = np.median(patch_lab, axis=0)
        self._static_cache_dirty = True
        return True

    def reset_body_color(self) -> None:
        """Kembalikan deteksi warna cat asli ke mode otomatis & bersihkan memori tracking."""
        self.locked_body_lab = None
        self._auto_body_lab = None
        self._clear_tracking_cache()
        self.invalidate_static_cache()

    def clear_manual_plate(self) -> None:
        """Dipertahankan agar tetap kompatibel dengan app.py."""
        return None

    def _resize_frame(self, frame: np.ndarray, target_max_dim: int) -> np.ndarray:
        """Batasi sisi terpanjang (portrait maupun landscape) agar rasio aspek terjaga."""
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > target_max_dim:
            scale = target_max_dim / float(longest)
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def _estimate_affine_flow(self, curr_gray: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """Hitung transformasi Affine (geser + zoom + rotasi) menggunakan Optical Flow RANSAC."""
        h, w = curr_gray.shape[:2]
        if (
            self._prev_gray is None
            or self._prev_yolo_mask is None
            or self._prev_yolo_mask.shape != (h, w)
        ):
            return False, None

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=65,
            qualityLevel=0.04,
            minDistance=7,
            mask=self._prev_yolo_mask,
        )
        if pts_prev is None or len(pts_prev) < 6:
            return False, None

        pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            pts_prev,
            None,
            winSize=(19, 19),
            maxLevel=3,
        )
        if pts_next is None or status is None:
            return False, None

        valid = status.flatten() == 1
        good_prev = pts_prev[valid].reshape(-1, 2).astype(np.float32)
        good_next = pts_next[valid].reshape(-1, 2).astype(np.float32)
        if len(good_next) < 6:
            return False, None

        M, inliers = cv2.estimateAffinePartial2D(
            good_prev,
            good_next,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=500,
            confidence=0.98,
        )
        if M is None or inliers is None:
            return False, None

        inlier_count = int(np.sum(inliers))
        if inlier_count < 6 or (inlier_count / float(len(good_next))) < 0.45:
            return False, None

        # Validasi batas wajar zoom, rotasi, dan perpindahan titik tengah objek
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        angle_deg = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
        if not (0.90 <= scale <= 1.10) or angle_deg > 12.0:
            return False, None

        cx, cy = float(np.mean(good_prev[:, 0])), float(np.mean(good_prev[:, 1]))
        new_cx = float(M[0, 0] * cx + M[0, 1] * cy + M[0, 2])
        new_cy = float(M[1, 0] * cx + M[1, 1] * cy + M[1, 2])
        if np.hypot(new_cx - cx, new_cy - cy) > max(w, h) * 0.14:
            return False, None

        return True, M.astype(np.float32)

    @staticmethod
    def _warp_array(
        arr: Optional[np.ndarray], M: np.ndarray, is_float: bool = False
    ) -> Optional[np.ndarray]:
        if arr is None:
            return None
        h, w = arr.shape[:2]
        flag = cv2.INTER_LINEAR if is_float else cv2.INTER_NEAREST
        return cv2.warpAffine(
            arr, M, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

    def _run_vehicle_yolo(self, frame: np.ndarray, is_webcam: bool) -> Tuple[np.ndarray, bool]:
        """Stage 1: Segmentasi kendaraan utama terbesar menggunakan YOLO11n-seg."""
        h, w = frame.shape[:2]
        yolo_mask = np.zeros((h, w), dtype=np.uint8)
        min_car_area = h * w * (0.010 if is_webcam else 0.015)

        det_conf = 0.14 if is_webcam else 0.24
        track_conf = 0.08 if is_webcam else 0.14

        results = self.model.predict(
            frame,
            imgsz=VEHICLE_IMGSZ,
            conf=track_conf,
            classes=[2, 5, 7],
            device=self.device,
            verbose=False,
        )

        best_poly = None
        max_area = 0.0
        has_prev = self._prev_yolo_mask is not None and self._prev_yolo_mask.shape == (h, w)

        if results and results[0].masks is not None and results[0].boxes is not None:
            confs = results[0].boxes.conf.cpu().numpy()
            for poly, box_conf in zip(results[0].masks.xy, confs):
                if len(poly) < 3:
                    continue
                pts = np.round(poly).astype(np.int32)
                area = cv2.contourArea(pts)
                if area < min_car_area:
                    continue

                accepted = float(box_conf) >= det_conf
                if not accepted and has_prev:
                    cand_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(cand_mask, [pts], 255)
                    inter = np.count_nonzero((cand_mask > 128) & (self._prev_yolo_mask > 128))
                    if inter / max(1.0, area) >= 0.22:
                        accepted = True

                if accepted and area > max_area:
                    max_area = area
                    best_poly = pts

        if best_poly is None:
            return yolo_mask, False

        cv2.fillPoly(yolo_mask, [best_poly], 255)
        return yolo_mask, True

    def _run_car_parts_yolo(
        self,
        frame: np.ndarray,
        yolo_mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        is_webcam: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Stage 1B: Segmentasi komponen mobil (panel mulus, bumper, dan komponen non-cat)."""
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        smooth_full = np.zeros((h, w), dtype=np.uint8)
        bumper_full = np.zeros((h, w), dtype=np.uint8)
        excl_full = np.zeros((h, w), dtype=np.uint8)

        if self.parts_model is None or bw < 110 or bh < 90:
            return smooth_full, bumper_full, excl_full, False

        roi_bgr = frame[y : y + bh, x : x + bw]
        roi_yolo = yolo_mask[y : y + bh, x : x + bw]

        smooth_roi = np.zeros((bh, bw), dtype=np.uint8)
        bumper_roi = np.zeros((bh, bw), dtype=np.uint8)
        excl_roi = np.zeros((bh, bw), dtype=np.uint8)

        results = self.parts_model.predict(
            roi_bgr,
            imgsz=PARTS_IMGSZ,
            conf=0.24 if is_webcam else 0.28,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or results[0].boxes is None:
            return smooth_full, bumper_full, excl_full, False

        names = results[0].names
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        for poly, cls_id in zip(results[0].masks.xy, classes):
            if len(poly) < 3:
                continue
            cls_name = str(names.get(int(cls_id), "")).lower()
            pts = np.round(poly).astype(np.int32)

            if any(k in cls_name for k in EXCLUDE_PART_KEYWORDS):
                cv2.fillPoly(excl_roi, [pts], 255)
            elif any(k in cls_name for k in BUMPER_KEYWORDS):
                cv2.fillPoly(bumper_roi, [pts], 255)
            elif any(k in cls_name for k in SMOOTH_PANEL_KEYWORDS):
                cv2.fillPoly(smooth_roi, [pts], 255)

        smooth_roi = cv2.bitwise_and(smooth_roi, roi_yolo)
        bumper_roi = cv2.bitwise_and(bumper_roi, roi_yolo)
        excl_roi = cv2.bitwise_and(excl_roi, roi_yolo)

        yolo_area = max(1, int(np.count_nonzero(roi_yolo > 128)))
        paint_union = cv2.bitwise_or(smooth_roi, bumper_roi)
        paint_ratio = np.count_nonzero(paint_union > 128) / float(yolo_area)
        excl_ratio = np.count_nonzero(excl_roi > 128) / float(yolo_area)

        parts_reliable = (paint_ratio >= 0.14) and (excl_ratio <= 0.62)
        if not parts_reliable:
            return smooth_full, bumper_full, excl_full, False

        excl_roi = cv2.dilate(excl_roi, self._kernel_excl, iterations=1)
        smooth_roi[excl_roi > 128] = 0
        bumper_roi[excl_roi > 128] = 0

        smooth_full[y : y + bh, x : x + bw] = smooth_roi
        bumper_full[y : y + bh, x : x + bw] = bumper_roi
        excl_full[y : y + bh, x : x + bw] = excl_roi
        return smooth_full, bumper_full, excl_full, True

    def _estimate_dominant_body_lab(
        self,
        roi_lab: np.ndarray,
        roi_hsv: np.ndarray,
        roi_yolo: np.ndarray,
        paint_parts: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Estimasi warna dominan cat asli (diprioritaskan dari panel cat AI)."""
        if self.locked_body_lab is not None:
            return self.locked_body_lab

        v_ch = roi_hsv[:, :, 2]
        samples = np.empty((0, 3), dtype=np.float32)

        if paint_parts is not None and np.count_nonzero(paint_parts > 128) > 120:
            valid_parts = (paint_parts > 128) & (v_ch >= 58) & (v_ch <= 248)
            samples = roi_lab[valid_parts]

        if len(samples) < 40:
            bh, bw = roi_yolo.shape[:2]
            core_mask = np.zeros_like(roi_yolo)
            core_mask[int(bh * 0.35) : int(bh * 0.78), int(bw * 0.12) : int(bw * 0.88)] = 255
            valid = (roi_yolo > 128) & (core_mask > 128) & (v_ch >= max(70, self.dark_threshold)) & (v_ch <= 248)
            samples = roi_lab[valid]

        if len(samples) < 15:
            return np.array([150.0, 128.0, 128.0], dtype=np.float32)

        if len(samples) > 900:
            samples = samples[:: max(1, len(samples) // 900)]

        samples_f = samples.astype(np.float32)
        if len(samples_f) >= 30:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 8, 1.5)
            _, labels, centers = cv2.kmeans(
                samples_f, 3, None, criteria, 1, cv2.KMEANS_PP_CENTERS
            )
            counts = np.bincount(labels.flatten(), minlength=3)
            order = np.argsort(counts)[::-1]
            dominant = centers[order[0]]
            for idx in order:
                if centers[idx][0] >= 65.0:
                    dominant = centers[idx]
                    break
        else:
            dominant = np.median(samples_f, axis=0)

        if self._auto_body_lab is None:
            self._auto_body_lab = dominant
        else:
            self._auto_body_lab = 0.85 * self._auto_body_lab + 0.15 * dominant

        return self._auto_body_lab

    def _refine_body_mask(
        self,
        frame: np.ndarray,
        yolo_mask: np.ndarray,
        smooth_full: np.ndarray,
        bumper_full: np.ndarray,
        excl_full: np.ndarray,
        parts_ok: bool,
        bbox: Tuple[int, int, int, int],
        warped_alpha_full: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage 2: Penyempurnaan batas panel bodi dengan Guided Filter & anti-kedip temporal."""
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        if bw < 12 or bh < 12:
            return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.float32)

        roi_bgr = frame[y : y + bh, x : x + bw]
        roi_yolo = yolo_mask[y : y + bh, x : x + bw]
        smooth_parts = smooth_full[y : y + bh, x : x + bw]
        bumper_parts = bumper_full[y : y + bh, x : x + bw]
        exclude_parts = excl_full[y : y + bh, x : x + bw]
        paint_parts = cv2.bitwise_or(smooth_parts, bumper_parts)

        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        body_lab = self._estimate_dominant_body_lab(
            roi_lab, roi_hsv, roi_yolo, paint_parts if parts_ok else None
        )
        body_l, body_a, body_b = float(body_lab[0]), float(body_lab[1]), float(body_lab[2])
        is_light_body = body_l >= 165.0

        l_ch, a_ch, b_ch = roi_lab[:, :, 0], roi_lab[:, :, 1], roi_lab[:, :, 2]
        s_ch, v_ch = roi_hsv[:, :, 1], roi_hsv[:, :, 2]

        dL = np.abs(l_ch - body_l)
        dA = np.abs(a_ch - body_a)
        dB = np.abs(b_ch - body_b)
        color_dist = np.sqrt((0.25 * dL) ** 2 + (1.45 * dA) ** 2 + (1.20 * dB) ** 2)

        grad_x = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        local_texture = cv2.boxFilter(grad_mag, -1, (9, 9))
        blackhat = cv2.morphologyEx(roi_gray, cv2.MORPH_BLACKHAT, self._kernel_grille)

        dark_grille = (
            (local_texture > 44.0)
            & (v_ch < 112)
            & ((blackhat > 16) | (l_ch < body_l * 0.58))
        )
        dark_grille_u8 = cv2.morphologyEx(
            dark_grille.astype(np.uint8) * 255, cv2.MORPH_CLOSE, self._kernel_grille
        )
        dark_grille_bool = dark_grille_u8 > 128

        is_red_body = body_a > 148.0
        taillight_mask = np.zeros((bh, bw), dtype=bool)
        if not is_red_body:
            taillight_mask = (a_ch > 146.0) & (s_ch > 75)

        if parts_ok:
            smooth_paint = (smooth_parts > 128) & (v_ch >= 36) & (~taillight_mask)
            bumper_paint = (
                (bumper_parts > 128)
                & (v_ch >= 50)
                & (~dark_grille_bool)
                & (~taillight_mask)
            )
            unlabeled_car = (roi_yolo > 128) & (paint_parts == 0) & (exclude_parts == 0)
            min_fender_l = max(84.0, body_l * 0.44) if is_light_body else 44.0
            fender_fill = (
                unlabeled_car
                & (v_ch >= self.dark_threshold)
                & (l_ch >= min_fender_l)
                & (color_dist <= self.color_tolerance)
                & (~dark_grille_bool)
                & (~taillight_mask)
            )
            paint_bool = (smooth_paint | bumper_paint | fender_fill) & (exclude_parts == 0)
            hard_exclude_bool = (exclude_parts > 128) | (dark_grille_bool & (smooth_parts == 0))
        else:
            min_v = max(42, self.dark_threshold - 14)
            min_l = max(76.0, body_l * 0.45) if is_light_body else 40.0
            tol = self.color_tolerance + 7.0

            dark_map = np.full((bh, bw), float(min_v), dtype=np.float32)
            glass_h = int(bh * 0.36)
            dark_map[:glass_h, :] += 18.0

            paint_bool = (
                (roi_yolo > 128)
                & (v_ch >= dark_map)
                & (l_ch >= min_l)
                & (color_dist <= tol)
                & (~taillight_mask)
            )
            hard_exclude_bool = (v_ch < dark_map) | taillight_mask

        roi_body = (paint_bool.astype(np.uint8)) * 255
        roi_body = cv2.morphologyEx(roi_body, cv2.MORPH_CLOSE, self._kernel_close)
        roi_body = cv2.morphologyEx(roi_body, cv2.MORPH_OPEN, self._kernel_open)
        roi_body[hard_exclude_bool] = 0
        roi_body = cv2.bitwise_and(roi_body, roi_yolo)

        yolo_area = max(1, int(np.count_nonzero(roi_yolo > 128)))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_body, connectivity=8)
        cleaned_body = np.zeros_like(roi_body)
        min_comp_area = max(20, int(yolo_area * 0.0025))
        for i in range(1, num_labels):
            if int(stats[i, cv2.CC_STAT_AREA]) >= min_comp_area:
                cleaned_body[labels == i] = 255

        radius = max(2, min(5, min(bw, bh) // 48))
        roi_alpha = fast_guided_filter(roi_gray, cleaned_body, radius=radius, eps=0.0018)
        roi_alpha = np.clip((roi_alpha - 0.14) / 0.74, 0.0, 1.0)
        roi_alpha *= (roi_yolo > 128).astype(np.float32)

        hard_exclude_u8 = hard_exclude_bool.astype(np.uint8) * 255
        exclude_soft = cv2.GaussianBlur(hard_exclude_u8, (3, 3), 0).astype(np.float32) / 255.0
        roi_alpha *= 1.0 - 0.94 * exclude_soft

        if warped_alpha_full is not None and warped_alpha_full.shape == (h, w):
            prev_roi_alpha = warped_alpha_full[y : y + bh, x : x + bw]
            roi_alpha = np.clip(0.74 * roi_alpha + 0.26 * prev_roi_alpha, 0.0, 1.0)
            roi_alpha *= 1.0 - 0.94 * exclude_soft

        full_body_mask = np.zeros((h, w), dtype=np.uint8)
        full_alpha_mask = np.zeros((h, w), dtype=np.float32)
        full_body_mask[y : y + bh, x : x + bw] = (roi_alpha > 0.45).astype(np.uint8) * 255
        full_alpha_mask[y : y + bh, x : x + bw] = roi_alpha
        return full_body_mask, full_alpha_mask

    def _recolor_realistic_paint(
        self,
        frame: np.ndarray,
        body_mask: np.ndarray,
        alpha_mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        hex_color: str,
        finish: str,
        intensity: float,
    ) -> np.ndarray:
        """Stage 3: Physically-inspired Basecoat Shading + Clearcoat Specular Recoloring."""
        x, y, bw, bh = bbox
        if intensity <= 0.01 or bw == 0 or bh == 0:
            return frame.copy()

        roi_bgr = frame[y : y + bh, x : x + bw].astype(np.float32)
        roi_body = body_mask[y : y + bh, x : x + bw]
        roi_alpha = alpha_mask[y : y + bh, x : x + bw]

        roi_lab = cv2.cvtColor(frame[y : y + bh, x : x + bw], cv2.COLOR_BGR2LAB).astype(np.float32)
        orig_l = roi_lab[:, :, 0]

        body_l_vals = orig_l[roi_body > 128]
        if len(body_l_vals) < 30:
            return frame.copy()

        l_med = float(np.clip(np.median(body_l_vals), 75.0, 215.0))
        shading = orig_l / l_med

        target_bgr = np.array(hex_to_bgr(hex_color), dtype=np.float32).reshape(1, 1, 3)

        spec_start = min(226.0, max(162.0, l_med + 16.0))
        spec = np.clip((orig_l - spec_start) / max(24.0, 255.0 - spec_start), 0.0, 1.0) ** 1.55
        spec_3 = spec[:, :, None]

        if finish.lower() == "matte":
            shade_curve = np.clip(0.80 + (shading - 1.0) * 0.55, 0.22, 1.02)
            gray_val = np.mean(target_bgr)
            matte_bgr = target_bgr * 0.86 + gray_val * 0.14
            basecoat = matte_bgr * shade_curve[:, :, None]
            painted = basecoat * (1.0 - 0.15 * spec_3) + (roi_bgr * 0.94) * (0.15 * spec_3)
        else:
            shade_curve = np.clip(0.86 * (shading ** 1.22), 0.18, 1.06)
            basecoat = target_bgr * shade_curve[:, :, None]
            clearcoat_refl = np.clip(roi_bgr * 1.04 + 16.0, 0.0, 255.0)
            painted = basecoat * (1.0 - 0.62 * spec_3) + clearcoat_refl * (0.62 * spec_3)

        painted = np.clip(painted, 0.0, 255.0)

        blend_w = np.clip(roi_alpha * float(intensity), 0.0, 1.0)[:, :, None]
        blended_roi = painted * blend_w + roi_bgr * (1.0 - blend_w)

        output = frame.copy()
        output[y : y + bh, x : x + bw] = np.clip(blended_roi, 0, 255).astype(np.uint8)
        return output

    def _apply_split_screen(
        self,
        original: np.ndarray,
        custom: np.ndarray,
        split_ratio: float,
        draw_divider: bool = True,
    ) -> np.ndarray:
        """Stage 4: Bagi frame menjadi sisi kiri (Original) dan kanan (Custom)."""
        h, w = original.shape[:2]
        split_x = int(w * np.clip(split_ratio, 0.0, 1.0))

        result = custom.copy()
        if split_x > 0:
            result[:, :split_x] = original[:, :split_x]

        if draw_divider and 0 < split_x < w:
            cv2.line(result, (split_x, 0), (split_x, h), (245, 245, 243), 1, cv2.LINE_AA)
            cv2.circle(result, (split_x, h // 2), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(result, (split_x, h // 2), 6, (175, 175, 170), 1, cv2.LINE_AA)

        return result

    def _draw_inspector_overlay(
        self,
        frame: np.ndarray,
        yolo_mask: np.ndarray,
        body_mask: np.ndarray,
        excl_mask: np.ndarray,
        fps: float,
        car_detected: bool,
        static_label: Optional[str] = None,
    ) -> np.ndarray:
        """Stage 5: Panel floating CV Inspector adaptif untuk Portrait maupun Landscape."""
        out = frame.copy()
        h, w = out.shape[:2]

        aspect = h / float(max(1, w))
        max_tw = int(w * 0.25)
        max_th = int(h * 0.20)
        thumb_w = min(max(78, int(w * 0.19)), max_tw)
        thumb_h = int(thumb_w * aspect)
        if thumb_h > max_th:
            thumb_h = max(60, max_th)
            thumb_w = max(56, int(thumb_h / max(0.2, aspect)))

        pad = 8
        header_h = 22
        panel_w = max(218, thumb_w * 2 + pad * 3)
        panel_h = header_h + thumb_h + pad * 2 + 14

        x1 = max(8, w - panel_w - 10)
        y1 = max(8, h - panel_h - 10)
        if x1 + panel_w > w or y1 + panel_h > h:
            return out

        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x1 + panel_w, y1 + panel_h), (24, 24, 26), -1)
        cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)
        cv2.rectangle(out, (x1, y1), (x1 + panel_w, y1 + panel_h), (85, 85, 90), 1)

        status_txt = self._last_mode_tag if car_detected else "SEARCHING"
        left_tag = static_label if static_label else f"{fps:4.1f} FPS"
        cv2.putText(
            out,
            f"{left_tag} | {status_txt}",
            (x1 + pad, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        yolo_small = cv2.resize(yolo_mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        yolo_vis = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
        yolo_vis[:, :, 0] = yolo_small
        yolo_vis[:, :, 1] = (yolo_small * 0.75).astype(np.uint8)

        body_small = cv2.resize(body_mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        excl_small = cv2.resize(excl_mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        body_vis = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
        body_vis[:, :, 1] = body_small
        body_vis[:, :, 2] = (body_small * 0.30).astype(np.uint8)
        body_vis[excl_small > 128] = (45, 55, 235)

        ty = y1 + header_h + 3
        inner_gap = max(pad, (panel_w - thumb_w * 2 - pad * 2))
        tx1 = x1 + pad
        tx2 = tx1 + thumb_w + inner_gap

        out[ty : ty + thumb_h, tx1 : tx1 + thumb_w] = yolo_vis
        out[ty : ty + thumb_h, tx2 : tx2 + thumb_w] = body_vis

        cv2.putText(
            out, "1. Vehicle", (tx1, ty + thumb_h + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (190, 190, 195), 1, cv2.LINE_AA,
        )
        lbl2 = "2. Parts-AI" if self._last_mode_tag.startswith("PARTS") else "2. Body"
        cv2.putText(
            out, lbl2, (tx2, ty + thumb_h + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (190, 190, 195), 1, cv2.LINE_AA,
        )
        return out

    def process_frame(
        self,
        frame: np.ndarray,
        hex_color: Optional[str] = None,
        finish: Optional[str] = None,
        intensity: Optional[float] = None,
        split_ratio: Optional[float] = None,
        inspector: Optional[bool] = None,
        draw_divider: bool = True,
        is_webcam: bool = False,
        is_static: bool = False,
        high_res: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Jalankan pipeline AR (Fast Static Cache untuk foto/pause, Affine Flow untuk video/webcam)."""
        active_hex = hex_color if hex_color is not None else self.hex_color
        active_finish = finish if finish is not None else self.finish
        active_intensity = intensity if intensity is not None else self.intensity
        active_split = split_ratio if split_ratio is not None else self.split_ratio
        active_inspector = inspector if inspector is not None else self.inspector_enabled

        # --- JALUR KHUSUS FOTO HD / VIDEO PAUSE (Recolor instan tanpa ulang YOLO) ---
        if is_static:
            frame_id = id(frame)
            if (
                self._static_cache_dirty
                or self._static_cache is None
                or self._static_frame_id != frame_id
            ):
                target_dim = self.high_res_dim if high_res else self.max_dim
                resized = self._resize_frame(frame, target_dim)
                self._last_resized_frame = resized
                h, w = resized.shape[:2]

                yolo_mask, detected = self._run_vehicle_yolo(resized, is_webcam=False)
                if detected:
                    bbox = cv2.boundingRect(yolo_mask)
                    smooth_full, bumper_full, excl_full, parts_ok = self._run_car_parts_yolo(
                        resized, yolo_mask, bbox, is_webcam=False
                    )
                    self._last_mode_tag = "PARTS-AI" if parts_ok else "SMART-FB"
                    body_mask, alpha_mask = self._refine_body_mask(
                        resized, yolo_mask, smooth_full, bumper_full, excl_full, parts_ok, bbox
                    )
                else:
                    bbox = (0, 0, 0, 0)
                    body_mask = np.zeros((h, w), dtype=np.uint8)
                    alpha_mask = np.zeros((h, w), dtype=np.float32)
                    excl_full = np.zeros((h, w), dtype=np.uint8)

                self._static_cache = {
                    "resized": resized,
                    "yolo_mask": yolo_mask,
                    "body_mask": body_mask,
                    "alpha_mask": alpha_mask,
                    "excl_full": excl_full,
                    "bbox": bbox,
                    "detected": detected,
                }
                self._static_frame_id = frame_id
                self._static_cache_dirty = False

            cache = self._static_cache
            resized = cache["resized"]
            self._last_resized_frame = resized
            detected = cache["detected"]

            if detected:
                custom_frame = self._recolor_realistic_paint(
                    resized,
                    cache["body_mask"],
                    cache["alpha_mask"],
                    cache["bbox"],
                    active_hex,
                    active_finish,
                    active_intensity,
                )
                output = self._apply_split_screen(
                    resized, custom_frame, active_split, draw_divider=draw_divider
                )
            else:
                output = resized.copy()

            if active_inspector:
                label = "HD PHOTO" if high_res else "PAUSED"
                output = self._draw_inspector_overlay(
                    output,
                    cache["yolo_mask"],
                    cache["body_mask"],
                    cache["excl_full"],
                    self.fps,
                    detected,
                    static_label=label,
                )

            return output, {
                "fps": round(self.fps, 1),
                "car_detected": detected,
                "plate_detected": False,
                "parts_ai_active": self._last_mode_tag.startswith("PARTS"),
                "backend": self.vehicle_backend,
                "hex_color": active_hex,
                "finish": active_finish,
                "color_locked": self.locked_body_lab is not None,
            }

        # --- JALUR LIVE VIDEO / WEBCAM (Keyframe AI + Affine Optical Flow) ---
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if 0 < dt < 2.0:
            inst_fps = 1.0 / dt
            self.fps = inst_fps if self.fps == 0.0 else (0.8 * self.fps + 0.2 * inst_fps)

        resized = self._resize_frame(frame, self.max_dim)
        self._last_resized_frame = resized
        h, w = resized.shape[:2]
        curr_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        curr_small = cv2.resize(curr_gray, (64, 64), interpolation=cv2.INTER_AREA)

        scene_cut = False
        if self._prev_gray is None or self._prev_gray.shape != (h, w):
            self._clear_tracking_cache()
            scene_cut = True
        elif self._prev_small_gray is not None:
            mad = float(np.mean(cv2.absdiff(self._prev_small_gray, curr_small)))
            if mad > 28.0:
                self._clear_tracking_cache()
                scene_cut = True

        flow_ok, M = (False, None)
        if not scene_cut and self._prev_yolo_mask is not None:
            flow_ok, M = self._estimate_affine_flow(curr_gray)

        warped_alpha = (
            self._warp_array(self._prev_alpha_full, M, is_float=True)
            if (flow_ok and M is not None)
            else None
        )

        need_keyframe = (
            self._prev_yolo_mask is None
            or not flow_ok
            or M is None
            or self._frames_since_keyframe >= (self.keyframe_interval - 1)
        )

        detected = False
        yolo_mask = np.zeros((h, w), dtype=np.uint8)
        smooth_full = np.zeros((h, w), dtype=np.uint8)
        bumper_full = np.zeros((h, w), dtype=np.uint8)
        excl_full = np.zeros((h, w), dtype=np.uint8)
        parts_ok = False
        max_hold = 22 if is_webcam else 10

        if not need_keyframe and flow_ok and M is not None:
            yolo_mask = self._warp_array(self._prev_yolo_mask, M)
            if yolo_mask is not None and np.count_nonzero(yolo_mask > 128) >= int(h * w * 0.008):
                smooth_full = self._warp_array(self._prev_smooth_full, M)
                bumper_full = self._warp_array(self._prev_bumper_full, M)
                excl_full = self._warp_array(self._prev_excl_full, M)
                parts_ok = self._prev_parts_ok
                detected = True
                self._frames_since_keyframe += 1
                base_tag = "PARTS-AI" if parts_ok else "SMART-FB"
                self._last_mode_tag = f"{base_tag}(AFFINE)"
            else:
                need_keyframe = True

        if need_keyframe:
            yolo_mask, detected = self._run_vehicle_yolo(resized, is_webcam=is_webcam)
            if detected:
                bbox = cv2.boundingRect(yolo_mask)
                smooth_full, bumper_full, excl_full, parts_ok = self._run_car_parts_yolo(
                    resized, yolo_mask, bbox, is_webcam=is_webcam
                )
                self._frames_since_keyframe = 0
                self._miss_count = 0
                self._last_mode_tag = "PARTS-AI" if parts_ok else "SMART-FB"
            elif flow_ok and M is not None and self._miss_count < max_hold:
                held_yolo = self._warp_array(self._prev_yolo_mask, M)
                if held_yolo is not None and np.count_nonzero(held_yolo > 128) >= int(h * w * 0.008):
                    yolo_mask = held_yolo
                    smooth_full = self._warp_array(self._prev_smooth_full, M)
                    bumper_full = self._warp_array(self._prev_bumper_full, M)
                    excl_full = self._warp_array(self._prev_excl_full, M)
                    parts_ok = self._prev_parts_ok
                    detected = True
                    self._miss_count += 1
                    base_tag = "PARTS-AI" if parts_ok else "SMART-FB"
                    self._last_mode_tag = f"{base_tag}(HOLD)"
                else:
                    self._clear_tracking_cache()
            else:
                self._clear_tracking_cache()

        if detected:
            bbox = cv2.boundingRect(yolo_mask)
            body_mask, alpha_mask = self._refine_body_mask(
                resized,
                yolo_mask,
                smooth_full,
                bumper_full,
                excl_full,
                parts_ok,
                bbox,
                warped_alpha_full=warped_alpha,
            )
            custom_frame = self._recolor_realistic_paint(
                resized, body_mask, alpha_mask, bbox, active_hex, active_finish, active_intensity
            )
            output = self._apply_split_screen(
                resized, custom_frame, active_split, draw_divider=draw_divider
            )

            self._prev_yolo_mask = yolo_mask
            self._prev_smooth_full = smooth_full
            self._prev_bumper_full = bumper_full
            self._prev_excl_full = excl_full
            self._prev_alpha_full = alpha_mask
            self._prev_parts_ok = parts_ok

            # Sinkronkan juga ke static cache agar jika tombol Pause ditekan langsung instan
            self._static_cache = {
                "resized": resized,
                "yolo_mask": yolo_mask,
                "body_mask": body_mask,
                "alpha_mask": alpha_mask,
                "excl_full": excl_full,
                "bbox": bbox,
                "detected": True,
            }
            self._static_frame_id = id(frame)
            self._static_cache_dirty = False
        else:
            body_mask = np.zeros((h, w), dtype=np.uint8)
            excl_full = np.zeros((h, w), dtype=np.uint8)
            output = resized.copy()

        self._prev_gray = curr_gray
        self._prev_small_gray = curr_small

        if active_inspector:
            output = self._draw_inspector_overlay(
                output, yolo_mask, body_mask, excl_full, self.fps, detected
            )

        metrics = {
            "fps": round(self.fps, 1),
            "car_detected": detected,
            "plate_detected": False,
            "parts_ai_active": self._last_mode_tag.startswith("PARTS"),
            "backend": self.vehicle_backend,
            "hex_color": active_hex,
            "finish": active_finish,
            "color_locked": self.locked_body_lab is not None,
        }
        return output, metrics


# ==============================================================================
# STANDALONE QUICK TEST
# ==============================================================================
def run_standalone_test(source: str = "webcam") -> None:
    is_cam = source == "webcam"
    cap = cv2.VideoCapture(0 if is_cam else source)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka sumber video: {source}")
        return

    engine = CarPaintEngine()
    color_names = list(PRESET_COLORS.keys())
    color_idx = 0
    engine.hex_color = PRESET_COLORS[color_names[color_idx]]

    window_name = "YourCar Studio - Core CV Engine Test"
    cv2.namedWindow(window_name)

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            engine.lock_body_color_at(mx, my)

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        ret, frame = cap.read()
        if not ret:
            if not is_cam:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        output, _ = engine.process_frame(frame, is_webcam=is_cam)
        cv2.imshow(window_name, output)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif ord("1") <= key <= ord("8"):
            color_idx = key - ord("1")
            engine.hex_color = PRESET_COLORS[color_names[color_idx]]
        elif key == ord("g"):
            engine.finish = "glossy"
        elif key == ord("m"):
            engine.finish = "matte"
        elif key == ord("i"):
            engine.inspector_enabled = not engine.inspector_enabled
        elif key == ord("r"):
            engine.reset_body_color()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_standalone_test(sys.argv[1])
    else:
        assets_dir = Path("assets")
        sample_videos = list(assets_dir.glob("*.mp4")) if assets_dir.exists() else []
        if sample_videos:
            run_standalone_test(str(sample_videos[0]))
        else:
            run_standalone_test("webcam")