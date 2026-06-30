"""
MedSAM2 Thesis Demo — PyQt5 desktop application (new ruler detection)
Compare MedSAM2 Base vs MedSAM2 LoRA side-by-side.
Run:  python app_new.py
"""

import os
import sys
import traceback

import cv2
import numpy as np
import torch
from PIL import Image

from PyQt5.QtCore import Qt, QPoint, QRect, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPushButton, QRadioButton,
    QSizePolicy, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from inference import load_model
from ruler_detection_new import detect_scale   # ← new detection module

# One color per box (BGR for OpenCV, RGB for Qt)
BOX_COLORS_RGB = [
    (52,  211, 153),   # green
    (96,  165, 250),   # blue
    (251, 146,  60),   # orange
    (192,  86, 255),   # purple
    (250, 204,  21),   # yellow
]
BOX_COLORS_QT = [QColor(*c) for c in BOX_COLORS_RGB]


# ─────────────────────────────────────────────────────────────────────────────
# Image canvas — drag to draw multiple bounding boxes
# ─────────────────────────────────────────────────────────────────────────────

class ImageCanvas(QLabel):
    """QLabel supporting drag-to-draw of multiple bounding boxes."""

    boxes_changed = pyqtSignal(list)   # emits list of [x1,y1,x2,y2] in image coords

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(300, 250)
        self.setStyleSheet("background: #1e1e1e; border: 1px solid #555;")
        self.setText("Open an image to begin")

        self._orig_pixmap: QPixmap | None = None
        self._orig_w = 0
        self._orig_h = 0

        self._boxes_widget: list[list] = []
        self._draft_widget: list | None = None

        self._drawing = False
        self._drag_start = QPoint()

    # ── public ────────────────────────────────────────────────────────────────

    def load_image(self, img_np: np.ndarray):
        img_c = np.ascontiguousarray(img_np)
        self._orig_h, self._orig_w = img_c.shape[:2]
        self._boxes_widget = []
        self._draft_widget = None
        q_img = QImage(img_c.data, self._orig_w, self._orig_h,
                       3 * self._orig_w, QImage.Format_RGB888)
        self._orig_pixmap = QPixmap.fromImage(q_img)
        self._repaint()

    def set_result_pixmap(self, pixmap: QPixmap):
        self._orig_pixmap = pixmap
        self._orig_w = pixmap.width()
        self._orig_h = pixmap.height()
        self._boxes_widget = []
        self._draft_widget = None
        self._repaint()

    def clear_boxes(self):
        self._boxes_widget = []
        self._draft_widget = None
        self._repaint()
        self.boxes_changed.emit([])

    def remove_last_box(self):
        if self._boxes_widget:
            self._boxes_widget.pop()
            self._repaint()
            self.boxes_changed.emit(self._image_boxes())

    # ── internal helpers ──────────────────────────────────────────────────────

    def _scaled_pixmap(self) -> QPixmap | None:
        if self._orig_pixmap is None:
            return None
        return self._orig_pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

    def _pixmap_rect(self, scaled: QPixmap) -> QRect:
        ox = (self.width()  - scaled.width())  // 2
        oy = (self.height() - scaled.height()) // 2
        return QRect(ox, oy, scaled.width(), scaled.height())

    def _to_image_coords(self, widget_pt: QPoint, pm_rect: QRect) -> tuple[int, int]:
        px = max(0, min(widget_pt.x() - pm_rect.x(), pm_rect.width()  - 1))
        py = max(0, min(widget_pt.y() - pm_rect.y(), pm_rect.height() - 1))
        ix = int(px * self._orig_w / pm_rect.width())
        iy = int(py * self._orig_h / pm_rect.height())
        return ix, iy

    def _image_boxes(self) -> list[list]:
        scaled = self._scaled_pixmap()
        if scaled is None:
            return []
        pm_rect = self._pixmap_rect(scaled)
        result = []
        for wb in self._boxes_widget:
            p1 = QPoint(wb[0], wb[1])
            p2 = QPoint(wb[2], wb[3])
            ix1, iy1 = self._to_image_coords(p1, pm_rect)
            ix2, iy2 = self._to_image_coords(p2, pm_rect)
            result.append([min(ix1, ix2), min(iy1, iy2),
                            max(ix1, ix2), max(iy1, iy2)])
        return result

    def _repaint(self):
        scaled = self._scaled_pixmap()
        if scaled is None:
            return

        canvas = QPixmap(scaled)
        painter = QPainter(canvas)
        pm_rect = self._pixmap_rect(scaled)
        font = QFont("Arial", 10, QFont.Bold)
        painter.setFont(font)

        all_boxes = self._boxes_widget + ([self._draft_widget] if self._draft_widget else [])

        for i, wb in enumerate(all_boxes):
            color = BOX_COLORS_QT[i % len(BOX_COLORS_QT)]
            is_draft = (i == len(self._boxes_widget)) and self._draft_widget is not None

            pen = QPen(color, 2, Qt.DashLine if is_draft else Qt.SolidLine)
            painter.setPen(pen)

            x1 = wb[0] - pm_rect.x()
            y1 = wb[1] - pm_rect.y()
            x2 = wb[2] - pm_rect.x()
            y2 = wb[3] - pm_rect.y()
            painter.drawRect(QRect(QPoint(x1, y1), QPoint(x2, y2)))

            if not is_draft:
                label = f" #{i + 1} "
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(label)
                th = fm.height()
                badge = QRect(x1, y1 - th - 2, tw + 4, th + 2)
                painter.fillRect(badge, color)
                painter.setPen(Qt.black)
                painter.drawText(badge, Qt.AlignCenter, label)

        painter.end()
        self.setPixmap(canvas)

    # ── mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._orig_pixmap is not None:
            self._drawing = True
            self._drag_start = event.pos()
            self._draft_widget = None

    def mouseMoveEvent(self, event):
        if not self._drawing:
            return
        s, e = self._drag_start, event.pos()
        self._draft_widget = [min(s.x(), e.x()), min(s.y(), e.y()),
                               max(s.x(), e.x()), max(s.y(), e.y())]
        self._repaint()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or not self._drawing:
            return
        self._drawing = False

        if self._draft_widget is None:
            return
        x1, y1, x2, y2 = self._draft_widget
        if x2 - x1 > 5 and y2 - y1 > 5:
            self._boxes_widget.append(self._draft_widget)
        self._draft_widget = None
        self._repaint()
        self.boxes_changed.emit(self._image_boxes())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._repaint()


# ─────────────────────────────────────────────────────────────────────────────
# Background inference thread — runs both models sequentially
# ─────────────────────────────────────────────────────────────────────────────

class DualInferenceThread(QThread):
    # (result_base, masks_base, areas_base, result_lora, masks_lora, areas_lora)
    finished = pyqtSignal(object, list, list, object, list, list)
    error    = pyqtSignal(str)

    def __init__(self, predictor_base, predictor_lora,
                 img_path: str, bboxes: list[list], device: str):
        super().__init__()
        self.predictor_base = predictor_base
        self.predictor_lora = predictor_lora
        self.img_path       = img_path
        self.bboxes         = bboxes
        self.device         = device

    def run(self):
        try:
            img_np = np.array(Image.open(self.img_path).convert("RGB"))
            autocast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device == "cuda"
                else torch.autocast("cpu", enabled=False)
            )

            def infer(predictor):
                all_masks, all_areas = [], []
                with torch.inference_mode(), autocast_ctx:
                    predictor.set_image(img_np)
                    for bbox in self.bboxes:
                        box = np.array(bbox, dtype=np.float32)
                        masks, scores, _ = predictor.predict(
                            box=box, multimask_output=True
                        )
                        best = int(np.argmax(scores))
                        pmask = masks[best].astype(bool)
                        all_masks.append(pmask)
                        all_areas.append(int(pmask.sum()))
                return all_masks, all_areas

            masks_base, areas_base = infer(self.predictor_base)
            masks_lora, areas_lora = infer(self.predictor_lora)

            result_base = self._build_overlay(img_np, masks_base)
            result_lora = self._build_overlay(img_np, masks_lora)

            self.finished.emit(result_base, masks_base, areas_base,
                               result_lora, masks_lora, areas_lora)
        except Exception:
            self.error.emit(traceback.format_exc())

    def _build_overlay(self, img_np: np.ndarray, masks: list) -> np.ndarray:
        overlay = img_np.copy()
        for i, mask in enumerate(masks):
            color_rgb = BOX_COLORS_RGB[i % len(BOX_COLORS_RGB)]
            color_bgr = color_rgb[::-1]
            colored = np.zeros_like(overlay)
            colored[mask] = color_rgb
            overlay = cv2.addWeighted(overlay, 1.0, colored, 0.45, 0)
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, color_bgr, 2)

            ys, xs = np.where(mask)
            if len(xs):
                cx, cy = int(xs.mean()), int(ys.mean())
                cv2.putText(overlay, f"#{i + 1}", (cx - 12, cy + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2,
                            cv2.LINE_AA)
        return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MedSAM2 — Base vs LoRA Comparison Demo")
        self.resize(1600, 850)

        self._predictor_base             = None
        self._predictor_lora             = None
        self._device                     = "cpu"
        self._img_path: str | None       = None
        self._bboxes:   list             = []
        self._mm_per_px: float | None    = None
        self._thread: DualInferenceThread | None = None

        self._build_ui()
        self._init_device()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root_widget = QWidget()
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        root.setSpacing(6)
        root.setContentsMargins(8, 8, 8, 8)

        root.addWidget(self._build_model_bar())

        splitter = QSplitter(Qt.Horizontal)

        # ── Left: input ───────────────────────────────────────────────────────
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel(
            "<b>Input</b> — drag to draw a box around each lesion "
            "(each new drag adds another box):"
        ))

        self.canvas = ImageCanvas()
        self.canvas.boxes_changed.connect(self._on_boxes_changed)
        lv.addWidget(self.canvas, stretch=1)

        btn_row = QHBoxLayout()
        self.open_btn    = QPushButton("Open Image…")
        self.undo_btn    = QPushButton("Undo Last Box")
        self.clear_btn   = QPushButton("Clear All Boxes")
        self.segment_btn = QPushButton("▶Segment")
        self.segment_btn.setEnabled(False)
        self.segment_btn.setStyleSheet(
            "QPushButton { background: #2563eb; color: white; font-weight: bold;"
            " border-radius: 4px; padding: 4px 16px; }"
            "QPushButton:disabled { background: #555; color: #999; }"
        )
        self.open_btn.clicked.connect(self._open_image)
        self.undo_btn.clicked.connect(self._undo_box)
        self.clear_btn.clicked.connect(self._clear_boxes)
        self.segment_btn.clicked.connect(self._run_segment)
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.undo_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addStretch()
        btn_row.addWidget(self.segment_btn)
        lv.addLayout(btn_row)

        self.status_lbl = QLabel("Open an image to begin.")
        self.status_lbl.setStyleSheet("color: #aaa; font-size: 11px;")
        lv.addWidget(self.status_lbl)

        self.scale_lbl = QLabel()   # internal only — not shown in UI

        splitter.addWidget(left)

        # ── Middle: Base model result ─────────────────────────────────────────
        mid = QWidget()
        mv = QVBoxLayout(mid)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.addWidget(QLabel("<b>MedSAM2 Base</b>:"))
        self.result_canvas_base = ImageCanvas()
        self.result_canvas_base.setText("Base model result will appear here")
        mv.addWidget(self.result_canvas_base, stretch=1)
        splitter.addWidget(mid)

        # ── Right: LoRA model result + report ─────────────────────────────────
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("<b>MedSAM2 LoRA</b>:"))
        self.result_canvas_lora = ImageCanvas()
        self.result_canvas_lora.setText("LoRA model result will appear here")
        rv.addWidget(self.result_canvas_lora, stretch=1)

        self.report_box = QTextEdit()
        self.report_box.setReadOnly(True)
        self.report_box.setMaximumHeight(160)
        self.report_box.setPlaceholderText("Comparison metrics will appear here…")
        self.report_box.setStyleSheet("font-family: monospace; font-size: 12px;")
        rv.addWidget(self.report_box)

        splitter.addWidget(right)
        splitter.setSizes([480, 560, 560])
        root.addWidget(splitter, stretch=1)

    def _build_model_bar(self) -> QGroupBox:
        box = QGroupBox("Model Settings")
        v = QVBoxLayout(box)
        v.setSpacing(4)

        cfg_dir = os.path.join(script_dir, "sam2", "configs")
        configs = []
        if os.path.isdir(cfg_dir):
            configs = [
                os.path.splitext(f)[0]
                for f in sorted(os.listdir(cfg_dir))
                if f.endswith(".yaml")
            ]

        def make_model_row(label_text, default_config, default_ckpt_rel):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"<b>{label_text}:</b>"))
            row.addWidget(QLabel("Config:"))
            combo = QComboBox()
            for c in configs:
                combo.addItem(c)
            idx = combo.findText(default_config)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            row.addWidget(combo)

            row.addWidget(QLabel("Checkpoint:"))
            edit = QLineEdit()
            edit.setText(os.path.join(script_dir, *default_ckpt_rel))
            edit.setMinimumWidth(220)
            browse_btn = QPushButton("Browse…")
            browse_btn.clicked.connect(lambda _, e=edit: self._browse_ckpt(e))
            row.addWidget(edit)
            row.addWidget(browse_btn)

            status_lbl = QLabel("Not loaded")
            status_lbl.setStyleSheet("color: #888;")
            row.addWidget(status_lbl)
            return row, combo, edit, status_lbl

        row1, self.config_combo_base, self.ckpt_edit_base, self.model_status_base = \
            make_model_row(
                "Base",
                "medsam2_2021_no_lora",
                ("exp_log", "medsam2_2021_no_lora", "checkpoints", "checkpoint.pt"),
            )
        load_base_btn = QPushButton("Load")
        load_base_btn.clicked.connect(lambda: self._load_model("base"))
        row1.addWidget(load_base_btn)
        v.addLayout(row1)

        row2, self.config_combo_lora, self.ckpt_edit_lora, self.model_status_lora = \
            make_model_row(
                "LoRA",
                "medsam2_2021_lora",
                ("exp_log", "medsam2_2021_lora", "checkpoints", "checkpoint.pt"),
            )
        load_lora_btn = QPushButton("Load")
        load_lora_btn.clicked.connect(lambda: self._load_model("lora"))
        row2.addWidget(load_lora_btn)
        v.addLayout(row2)

        # Device + Load Both
        row3 = QHBoxLayout()
        row3.addStretch()
        self.cuda_radio = QRadioButton("CUDA")
        self.cpu_radio  = QRadioButton("CPU")
        self.cuda_radio.toggled.connect(self._on_device_changed)
        row3.addWidget(self.cuda_radio)
        row3.addWidget(self.cpu_radio)
        load_both_btn = QPushButton("Load Both Models")
        load_both_btn.setStyleSheet("font-weight: bold; padding: 4px 12px;")
        load_both_btn.clicked.connect(self._load_both_models)
        row3.addWidget(load_both_btn)
        v.addLayout(row3)

        return box

    # ── init ──────────────────────────────────────────────────────────────────

    def _init_device(self):
        if torch.cuda.is_available():
            self.cuda_radio.setChecked(True)
        else:
            self.cpu_radio.setChecked(True)
        self._on_device_changed()

    # ── callbacks ─────────────────────────────────────────────────────────────

    def _on_device_changed(self):
        self._device = "cuda" if self.cuda_radio.isChecked() else "cpu"

    def _browse_ckpt(self, line_edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select checkpoint", "", "PyTorch (*.pt *.pth)"
        )
        if path:
            line_edit.setText(path)

    def _load_model(self, model_type: str):
        if model_type == "base":
            config     = self.config_combo_base.currentText().strip()
            ckpt       = self.ckpt_edit_base.text().strip()
            status_lbl = self.model_status_base
        else:
            config     = self.config_combo_lora.currentText().strip()
            ckpt       = self.ckpt_edit_lora.text().strip()
            status_lbl = self.model_status_lora

        if not config:
            status_lbl.setText("Select a config first.")
            status_lbl.setStyleSheet("color: red;")
            return
        if not os.path.isfile(ckpt):
            status_lbl.setText("Checkpoint not found.")
            status_lbl.setStyleSheet("color: red;")
            return

        status_lbl.setText("Loading…")
        status_lbl.setStyleSheet("color: #f59e0b;")
        QApplication.processEvents()

        try:
            predictor = load_model(config, ckpt, self._device)
            if model_type == "base":
                self._predictor_base = predictor
            else:
                self._predictor_lora = predictor
            status_lbl.setText(f"Loaded ({self._device.upper()})")
            status_lbl.setStyleSheet("color: green;")
        except Exception:
            if model_type == "base":
                self._predictor_base = None
            else:
                self._predictor_lora = None
            status_lbl.setText("Load failed — see console.")
            status_lbl.setStyleSheet("color: red;")
            traceback.print_exc()

        self._refresh_segment_btn()

    def _load_both_models(self):
        self._load_model("base")
        self._load_model("lora")

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.tif)"
        )
        if not path:
            return
        self._img_path  = path
        self._bboxes    = []
        self._mm_per_px = None
        img_np = np.array(Image.open(path).convert("RGB"))
        self.canvas.load_image(img_np)
        self.status_lbl.setText(
            "Drag to draw a box around each lesion. "
            "Each new drag adds another box."
        )
        self._run_ruler_detection(img_np)
        self._refresh_segment_btn()

    def _run_ruler_detection(self, img_np: np.ndarray):
        self.scale_lbl.setText("Scale: detecting…")
        QApplication.processEvents()
        try:
            mm_per_px, info = detect_scale(img_np)
        except Exception:
            mm_per_px, info = None, {}

        if mm_per_px is not None:
            n      = info.get("n_ticks", 0)
            sp     = info.get("spacing_px", 0)
            method = info.get("method", "projection")
            sp_fft = info.get("spacing_fft")

            fft_str  = f", fft {sp_fft:.1f} px" if sp_fft else ""
            tick_str = f"{n} ticks" if n > 0 else "fft-only"

            self._mm_per_px = mm_per_px
            self.scale_lbl.setText(
                f"Scale: {mm_per_px:.4f} mm/px  "
                f"({1/mm_per_px:.1f} px/mm, spacing {sp:.1f} px{fft_str})  "
                f"[{method}, {tick_str}]"
            )
            self.scale_lbl.setStyleSheet("color: #4ade80; font-size: 11px;")
        else:
            self._mm_per_px = None
            err     = info.get("error", "unknown error")
            n_ticks = info.get("n_ticks", 0)
            self.scale_lbl.setText(
                f"Scale: ruler not detected — {err}  [{n_ticks} peaks found]"
            )
            self.scale_lbl.setStyleSheet("color: #f87171; font-size: 11px;")

    def _on_boxes_changed(self, bboxes: list):
        self._bboxes = bboxes
        n = len(bboxes)
        if n == 0:
            self.status_lbl.setText("No boxes. Drag to draw a bounding box.")
        elif n == 1:
            x1, y1, x2, y2 = bboxes[0]
            self.status_lbl.setText(
                f"1 box: ({x1},{y1})→({x2},{y2})  [{x2-x1}×{y2-y1}px]"
                "  —  drag again to add another, or click Segment."
            )
        else:
            self.status_lbl.setText(
                f"{n} boxes drawn  —  click Segment to run on all lesions."
            )
        self._refresh_segment_btn()

    def _undo_box(self):
        self.canvas.remove_last_box()

    def _clear_boxes(self):
        self._bboxes = []
        self.canvas.clear_boxes()
        self.status_lbl.setText("All boxes cleared.")
        self._refresh_segment_btn()

    def _run_segment(self):
        if self._thread and self._thread.isRunning():
            return
        self.segment_btn.setEnabled(False)
        n = len(self._bboxes)
        self.status_lbl.setText(
            f"Running segmentation on {n} lesion{'s' if n > 1 else ''} "
            f"with both models…"
        )
        QApplication.processEvents()

        self._thread = DualInferenceThread(
            self._predictor_base, self._predictor_lora,
            self._img_path, self._bboxes, self._device,
        )
        self._thread.finished.connect(self._on_done)
        self._thread.error.connect(self._on_error)
        self._thread.start()

    def _on_done(self,
                 result_base: np.ndarray, masks_base: list, areas_base: list,
                 result_lora: np.ndarray, masks_lora: list, areas_lora: list):

        def to_pixmap(img_np: np.ndarray) -> QPixmap:
            img_c = np.ascontiguousarray(img_np)
            H, W  = img_c.shape[:2]
            q_img = QImage(img_c.data, W, H, 3 * W, QImage.Format_RGB888)
            return QPixmap.fromImage(q_img)

        self.result_canvas_base.set_result_pixmap(to_pixmap(result_base))
        self.result_canvas_lora.set_result_pixmap(to_pixmap(result_lora))

        orig_px   = self.canvas._orig_w * self.canvas._orig_h
        scale     = self._mm_per_px
        px_per_mm = 1.0 / scale if scale else None

        def fmt_area(px: int) -> str:
            s = f"{px:,} px"
            if px_per_mm:
                mm2 = px / px_per_mm ** 2
                s += f"  ({mm2:.2f} mm²  =  {mm2 / 100:.4f} cm²)"
            return s

        sep = "─" * 62
        lines = [
            sep,
            f"  {'Metric':<24} {'BASE':>16}  {'LORA':>16}",
            sep,
            f"  {'Lesions segmented':<24} {len(masks_base):>16}  {len(masks_lora):>16}",
        ]

        total_base = sum(areas_base)
        total_lora = sum(areas_lora)
        lines.append(f"  {'Total area':<24} {fmt_area(total_base):>16}  {fmt_area(total_lora):>16}")

        lines.append(sep)

        for i in range(max(len(areas_base), len(areas_lora))):
            b = areas_base[i] if i < len(areas_base) else 0
            l = areas_lora[i] if i < len(areas_lora) else 0
            diff_pct = (l - b) / max(1, b) * 100
            sign = "+" if diff_pct >= 0 else ""
            lines.append(
                f"  Lesion #{i + 1:<3}  Base: {fmt_area(b)}"
            )
            lines.append(
                f"           LoRA: {fmt_area(l)}  Δ={sign}{diff_pct:.1f}%"
            )

        if not scale:
            lines += ["", "  (Ruler not detected — area in pixels only)"]

        self.report_box.setPlainText("\n".join(lines))
        self.status_lbl.setText("Done.")
        self._refresh_segment_btn()

    def _on_error(self, err: str):
        self.report_box.setPlainText(f"Inference error:\n\n{err}")
        self.status_lbl.setText("Segmentation failed — see report panel.")
        self._refresh_segment_btn()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _refresh_segment_btn(self):
        self.segment_btn.setEnabled(
            self._predictor_base is not None
            and self._predictor_lora is not None
            and self._img_path is not None
            and len(self._bboxes) > 0
        )


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
