"""
MedSAM2 Thesis Demo — PyQt5 desktop application
Run:  python app_qt.py
"""

import json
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
from ruler_detection import detect_scale

BOX_COLORS_RGB = [
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 0),
    (0, 128, 0),
    (0, 0, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (255, 255, 255),
    (192, 192, 192),
    (64, 64, 64),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
    (0, 0, 127),
    (192, 0, 192),
]
BOX_COLORS_QT = [QColor(*c) for c in BOX_COLORS_RGB]


# ─────────────────────────────────────────────────────────────────────────────
# Image canvas — zoom/pan + drag-to-draw bounding boxes
# ─────────────────────────────────────────────────────────────────────────────

class ImageCanvas(QWidget):
    """Canvas with scroll-wheel zoom, middle-click pan, and drag-to-draw boxes."""

    boxes_changed = pyqtSignal(list)   # list of [x1,y1,x2,y2] in image coords

    _ZOOM_MIN  = 0.05
    _ZOOM_MAX  = 20.0
    _ZOOM_STEP = 1.2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(400, 300)
        self.setStyleSheet("background: #1e1e1e;")

        self._orig_pixmap: QPixmap | None    = None   # raw loaded image
        self._overlay_pixmap: QPixmap | None = None   # segmentation result overlay

        self._orig_w = 0
        self._orig_h = 0

        # boxes and draft stored in image coords — survive zoom/pan changes
        self._boxes_image: list[list] = []
        self._draft_image: list | None = None

        self._drawing = False
        self._drag_start_img: tuple[int, int] = (0, 0)

        self._zoom = 1.0
        self._pan  = QPoint(0, 0)

        self._panning    = False
        self._pan_start  = QPoint()
        self._pan_origin = QPoint()

    # ── public ────────────────────────────────────────────────────────────────

    def load_image(self, img_np: np.ndarray):
        img_c = np.ascontiguousarray(img_np)
        self._orig_h, self._orig_w = img_c.shape[:2]
        self._boxes_image   = []
        self._draft_image   = None
        self._overlay_pixmap = None
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        q_img = QImage(img_c.data, self._orig_w, self._orig_h,
                       3 * self._orig_w, QImage.Format_RGB888)
        self._orig_pixmap = QPixmap.fromImage(q_img)
        self.update()

    def show_overlay(self, img_np: np.ndarray):
        """Replace display with mask overlay (keeps boxes drawn on top)."""
        img_c = np.ascontiguousarray(img_np)
        h, w  = img_c.shape[:2]
        q_img = QImage(img_c.data, w, h, 3 * w, QImage.Format_RGB888)
        self._overlay_pixmap = QPixmap.fromImage(q_img)
        self.update()

    def clear_overlay(self):
        self._overlay_pixmap = None
        self.update()

    def clear_boxes(self):
        self._boxes_image    = []
        self._draft_image    = None
        self._overlay_pixmap = None
        self.update()
        self.boxes_changed.emit([])

    def remove_last_box(self):
        if self._boxes_image:
            self._boxes_image.pop()
            self.update()
            self.boxes_changed.emit(list(self._boxes_image))

    def zoom_in(self):
        self._zoom = min(self._ZOOM_MAX, self._zoom * self._ZOOM_STEP)
        self._clamp_pan()
        self.update()

    def zoom_out(self):
        self._zoom = max(self._ZOOM_MIN, self._zoom / self._ZOOM_STEP)
        self._clamp_pan()
        self.update()

    def zoom_reset(self):
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        self.update()

    # ── geometry ──────────────────────────────────────────────────────────────

    def _source(self) -> QPixmap | None:
        return self._overlay_pixmap or self._orig_pixmap

    def _display_geometry(self) -> tuple[int, int, int, int]:
        """(ox, oy, disp_w, disp_h) of the image rect in widget coords."""
        src = self._source()
        if src is None or src.width() == 0 or self.width() == 0 or self.height() == 0:
            return 0, 0, 0, 0
        base   = min(self.width() / src.width(), self.height() / src.height())
        disp_w = max(1, int(src.width()  * base * self._zoom))
        disp_h = max(1, int(src.height() * base * self._zoom))
        ox = (self.width()  - disp_w) // 2 if disp_w <= self.width()  else -self._pan.x()
        oy = (self.height() - disp_h) // 2 if disp_h <= self.height() else -self._pan.y()
        return ox, oy, disp_w, disp_h

    def _widget_to_image(self, pt: QPoint) -> tuple[int, int]:
        src = self._source()
        ox, oy, disp_w, disp_h = self._display_geometry()
        if src is None or disp_w == 0:
            return 0, 0
        px = max(0, min(pt.x() - ox, disp_w - 1))
        py = max(0, min(pt.y() - oy, disp_h - 1))
        return int(px * src.width() / disp_w), int(py * src.height() / disp_h)

    def _image_to_widget(self, ix: int, iy: int) -> QPoint:
        src = self._source()
        ox, oy, disp_w, disp_h = self._display_geometry()
        if src is None or src.width() == 0:
            return QPoint(0, 0)
        return QPoint(
            int(ix * disp_w / src.width())  + ox,
            int(iy * disp_h / src.height()) + oy,
        )

    def _clamp_pan(self):
        src = self._source()
        if src is None or self.width() == 0:
            self._pan = QPoint(0, 0)
            return
        base   = min(self.width() / src.width(), self.height() / src.height())
        disp_w = int(src.width()  * base * self._zoom)
        disp_h = int(src.height() * base * self._zoom)
        self._pan.setX(max(0, min(self._pan.x(), max(0, disp_w - self.width()))))
        self._pan.setY(max(0, min(self._pan.y(), max(0, disp_h - self.height()))))

    # ── paint ─────────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e1e1e"))

        src = self._source()
        if src is None:
            painter.setPen(QColor("#888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open an image to begin")
            painter.end()
            return

        ox, oy, disp_w, disp_h = self._display_geometry()
        scaled = src.scaled(disp_w, disp_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        painter.drawPixmap(ox, oy, scaled)

        font = QFont("Arial", 10, QFont.Bold)
        painter.setFont(font)

        all_boxes = list(self._boxes_image)
        if self._draft_image:
            all_boxes.append(self._draft_image)

        for i, box in enumerate(all_boxes):
            color    = BOX_COLORS_QT[i % len(BOX_COLORS_QT)]
            is_draft = (i == len(self._boxes_image)) and self._draft_image is not None

            p1 = self._image_to_widget(box[0], box[1])
            p2 = self._image_to_widget(box[2], box[3])

            painter.setPen(QPen(color, 2, Qt.DashLine if is_draft else Qt.SolidLine))
            painter.drawRect(QRect(p1, p2))

            if not is_draft:
                label = f" #{i + 1} "
                fm  = painter.fontMetrics()
                tw  = fm.horizontalAdvance(label)
                th  = fm.height()
                badge = QRect(p1.x(), p1.y() - th - 2, tw + 4, th + 2)
                painter.fillRect(badge, color)
                painter.setPen(Qt.black)
                painter.drawText(badge, Qt.AlignCenter, label)

        painter.end()

    # ── mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning    = True
            self._pan_start  = event.pos()
            self._pan_origin = QPoint(self._pan)
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.LeftButton and self._orig_pixmap is not None:
            self._drawing        = True
            self._drag_start_img = self._widget_to_image(event.pos())
            self._draft_image    = None

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan = QPoint(
                self._pan_origin.x() - delta.x(),
                self._pan_origin.y() - delta.y(),
            )
            self._clamp_pan()
            self.update()
        elif self._drawing:
            cur = self._widget_to_image(event.pos())
            sx, sy = self._drag_start_img
            self._draft_image = [min(sx, cur[0]), min(sy, cur[1]),
                                  max(sx, cur[0]), max(sy, cur[1])]
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
        elif event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            if self._draft_image:
                x1, y1, x2, y2 = self._draft_image
                if x2 - x1 > 3 and y2 - y1 > 3:
                    self._boxes_image.append(self._draft_image)
            self._draft_image = None
            self.update()
            self.boxes_changed.emit(list(self._boxes_image))

    def wheelEvent(self, event):
        src = self._source()
        if src is None:
            return
        cursor = event.pos()
        ox, oy, disp_w, disp_h = self._display_geometry()

        # Image point under cursor before zoom
        img_x = max(0.0, min(cursor.x() - ox, disp_w - 1)) * src.width()  / disp_w
        img_y = max(0.0, min(cursor.y() - oy, disp_h - 1)) * src.height() / disp_h

        factor     = self._ZOOM_STEP if event.angleDelta().y() > 0 else 1.0 / self._ZOOM_STEP
        self._zoom = max(self._ZOOM_MIN, min(self._ZOOM_MAX, self._zoom * factor))

        base  = min(self.width() / src.width(), self.height() / src.height())
        new_w = int(src.width()  * base * self._zoom)
        new_h = int(src.height() * base * self._zoom)

        # Adjust pan so the image point under cursor stays under cursor
        self._pan.setX(int(img_x * new_w / src.width())  - cursor.x() if new_w > self.width()  else 0)
        self._pan.setY(int(img_y * new_h / src.height()) - cursor.y() if new_h > self.height() else 0)

        self._clamp_pan()
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._clamp_pan()
        self.update()


# ─────────────────────────────────────────────────────────────────────────────
# Background inference thread
# ─────────────────────────────────────────────────────────────────────────────

class InferenceThread(QThread):
    finished = pyqtSignal(object, list, list)   # overlay_img, masks, areas
    error    = pyqtSignal(str)

    def __init__(self, predictor, img_path: str, bboxes: list[list], device: str):
        super().__init__()
        self.predictor = predictor
        self.img_path  = img_path
        self.bboxes    = bboxes
        self.device    = device

    def run(self):
        try:
            img_np = np.array(Image.open(self.img_path).convert("RGB"))
            autocast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device == "cuda"
                else torch.autocast("cpu", enabled=False)
            )
            all_masks, all_areas = [], []
            with torch.inference_mode(), autocast_ctx:
                self.predictor.set_image(img_np)
                for bbox in self.bboxes:
                    box = np.array(bbox, dtype=np.float32)
                    masks, scores, _ = self.predictor.predict(
                        box=box, multimask_output=True
                    )
                    best  = int(np.argmax(scores))
                    pmask = masks[best].astype(bool)
                    all_masks.append(pmask)
                    all_areas.append(int(pmask.sum()))

            overlay = self._build_overlay(img_np, all_masks)
            self.finished.emit(overlay, all_masks, all_areas)
        except Exception:
            self.error.emit(traceback.format_exc())

    def _build_overlay(self, img_np: np.ndarray, masks: list) -> np.ndarray:
        overlay = img_np.copy()
        for i, mask in enumerate(masks):
            color_rgb = BOX_COLORS_RGB[i % len(BOX_COLORS_RGB)]
            color_bgr = color_rgb[::-1]
            colored   = np.zeros_like(overlay)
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
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2, cv2.LINE_AA)
        return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Background GT evaluation thread
# ─────────────────────────────────────────────────────────────────────────────

class GTThread(QThread):
    finished = pyqtSignal(object, dict)   # overlay_img, gt_metrics
    error    = pyqtSignal(str)

    def __init__(self, img_np, gt_path, pred_masks, pred_union):
        super().__init__()
        self.img_np     = img_np
        self.gt_path    = gt_path
        self.pred_masks = pred_masks
        self.pred_union = pred_union

    def run(self):
        try:
            H, W = self.pred_union.shape
            gt_individuals, gt_combined = self._load_gt(H, W)
            if gt_combined is None:
                self.error.emit("Failed to parse GT mask — check console.")
                return
            gt_metrics  = self._compute_metrics(gt_individuals, gt_combined)
            overlay_img = self._build_overlay(gt_combined)
            self.finished.emit(overlay_img, gt_metrics)
        except Exception:
            self.error.emit(traceback.format_exc())

    def _load_gt(self, H, W):
        if self.gt_path.lower().endswith(".json"):
            return self._parse_labelme(H, W)
        raw = np.array(Image.open(self.gt_path).convert("L")) > 0
        if raw.shape != (H, W):
            raw = cv2.resize(raw.astype(np.uint8), (W, H),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        return [raw], raw

    def _parse_labelme(self, H, W):
        try:
            with open(self.gt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            fH = data.get("imageHeight") or H
            fW = data.get("imageWidth")  or W
            needs_resize = (fH != H or fW != W)
            individuals, combined = [], np.zeros((fH, fW), dtype=np.uint8)
            m = np.zeros((fH, fW), dtype=np.uint8)   # reused draw buffer
            for shape in data.get("shapes", []):
                m[:] = 0
                pts = np.array(shape["points"], dtype=np.float32)
                st  = shape.get("shape_type", "polygon")
                if st in ("polygon", "linestrip"):
                    cv2.fillPoly(m, [pts.astype(np.int32)], 1)
                elif st == "rectangle":
                    (x1, y1), (x2, y2) = pts[0], pts[1]
                    cv2.rectangle(m,
                                  (int(min(x1, x2)), int(min(y1, y2))),
                                  (int(max(x1, x2)), int(max(y1, y2))),
                                  1, thickness=-1)
                elif st == "circle":
                    cx, cy = pts[0]; ex, ey = pts[1]
                    cv2.circle(m, (int(cx), int(cy)),
                               int(np.hypot(ex - cx, ey - cy)), 1, thickness=-1)
                if not m.any():
                    continue
                combined |= m
                individuals.append(m.astype(bool))

            if not needs_resize:
                return individuals, combined.astype(bool)

            def _resize(arr):
                return cv2.resize(arr.astype(np.uint8), (W, H),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            return [_resize(ind) for ind in individuals], _resize(combined)
        except Exception:
            traceback.print_exc()
            return None, None

    def _compute_metrics(self, gt_individuals, gt_combined):
        pred     = self.pred_union
        inter    = int((pred & gt_combined).sum())
        union_px = int((pred | gt_combined).sum())
        pred_sum = int(pred.sum())
        gt_sum   = int(gt_combined.sum())
        gt_metrics = {
            "dice":       2 * inter / max(pred_sum + gt_sum, 1),
            "iou":        inter / max(union_px, 1),
            "precision":  inter / max(pred_sum, 1),
            "recall":     inter / max(gt_sum, 1),
            "pred_px":    pred_sum,
            "gt_px":      gt_sum,
            "per_lesion": [],
        }
        if len(self.pred_masks) > 1 and len(gt_individuals) > 1:
            n_p, n_g = len(self.pred_masks), len(gt_individuals)
            iou_mat  = np.zeros((n_p, n_g))
            for i, pm in enumerate(self.pred_masks):
                for j, gm in enumerate(gt_individuals):
                    ii = int((pm & gm).sum())
                    uu = int((pm | gm).sum())
                    iou_mat[i, j] = ii / max(uu, 1)
            matches, used_gt = {}, set()
            for flat_idx in np.argsort(iou_mat.ravel())[::-1]:
                i, j = divmod(int(flat_idx), n_g)
                if i not in matches and j not in used_gt:
                    matches[i] = j
                    used_gt.add(j)
                if len(matches) == min(n_p, n_g):
                    break
            for pred_idx, gt_idx in sorted(matches.items()):
                pm, gm = self.pred_masks[pred_idx], gt_individuals[gt_idx]
                i2 = int((pm & gm).sum()); u2 = int((pm | gm).sum())
                ps = int(pm.sum());        gs = int(gm.sum())
                gt_metrics["per_lesion"].append({
                    "pred_idx":  pred_idx, "gt_idx":    gt_idx,
                    "dice":      2 * i2 / max(ps + gs, 1),
                    "iou":       i2 / max(u2, 1),
                    "precision": i2 / max(ps, 1),
                    "recall":    i2 / max(gs, 1),
                    "pred_px":   ps, "gt_px": gs,
                })
        return gt_metrics

    def _build_overlay(self, gt_mask):
        overlay = self.img_np.copy()
        for i, mask in enumerate(self.pred_masks):
            color_rgb = BOX_COLORS_RGB[i % len(BOX_COLORS_RGB)]
            color_bgr = color_rgb[::-1]
            colored   = np.zeros_like(overlay)
            colored[mask] = color_rgb
            overlay = cv2.addWeighted(overlay, 1.0, colored, 0.45, 0)
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, color_bgr, 2)

        gt_colored = np.zeros_like(overlay)
        gt_colored[gt_mask] = (255, 230, 0)
        overlay = cv2.addWeighted(overlay, 1.0, gt_colored, 0.30, 0)
        gt_contours, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, gt_contours, -1, (255, 230, 0), 3)

        lh, lw   = 26, 160
        margin   = 8
        legend_y = margin

        def draw_legend_row(img, y, color_bgr, text):
            cv2.rectangle(img, (margin, y), (margin + 18, y + 18), color_bgr, -1)
            cv2.putText(img, text, (margin + 24, y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        n_rows   = len(self.pred_masks) + 1
        legend_h = margin + n_rows * lh + margin
        roi = overlay[margin:margin + legend_h, margin:margin + lw]
        overlay[margin:margin + legend_h, margin:margin + lw] = (
            cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
        )
        for i in range(len(self.pred_masks)):
            color_bgr = BOX_COLORS_RGB[i % len(BOX_COLORS_RGB)][::-1]
            draw_legend_row(overlay, legend_y + i * lh, color_bgr, f"Pred #{i + 1}")
        draw_legend_row(overlay, legend_y + len(self.pred_masks) * lh,
                        (0, 230, 255), "Ground Truth")
        return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MedSAM2 — Lesion Segmentation Demo")
        self.resize(1100, 750)

        self._predictor              = None
        self._device                 = "cpu"
        self._img_path: str | None   = None
        self._bboxes:  list          = []
        self._mm_per_px: float | None = None
        self._thread: InferenceThread | None = None
        self._gt_thread: GTThread | None = None
        self._pred_union: np.ndarray | None = None
        self._pred_areas: list = []
        self._pred_masks: list = []
        self._img_np: np.ndarray | None = None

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

        root.addWidget(QLabel(
            "<b>Input</b> — drag to draw a box around each lesion "
            "(scroll to zoom · middle-click drag to pan):"
        ))

        # ── canvas + result panel in a draggable vertical splitter ──────────────
        splitter = QSplitter(Qt.Vertical)
        splitter.setHandleWidth(6)
        splitter.setStyleSheet(
            "QSplitter::handle { background: #374151; }"
            "QSplitter::handle:hover { background: #6b7280; }"
        )

        self.canvas = ImageCanvas()
        self.canvas.boxes_changed.connect(self._on_boxes_changed)
        splitter.addWidget(self.canvas)

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setFont(QFont("Courier New", 14))
        self.result_box.setStyleSheet(
            "QTextEdit {"
            "  background: #111827;"
            "  color: #f3f4f6;"
            "  border: 1px solid #374151;"
            "  padding: 8px;"
            "}"
        )
        self.result_box.setPlaceholderText(
            "Measurement results will appear here after segmentation…"
        )
        splitter.addWidget(self.result_box)

        splitter.setSizes([480, 220])
        splitter.setCollapsible(0, False)   # canvas cannot be collapsed to zero
        splitter.setCollapsible(1, False)   # result box cannot be collapsed to zero
        root.addWidget(splitter, stretch=1)

        # ── button row ────────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self.open_btn  = QPushButton("Open Image…")
        self.undo_btn  = QPushButton("Undo Last Box")
        self.clear_btn = QPushButton("Clear All Boxes")
        zoom_out_btn   = QPushButton("  −  ")
        zoom_in_btn    = QPushButton("  +  ")
        zoom_reset_btn = QPushButton("Reset Zoom")

        self.open_btn.clicked.connect(self._open_image)
        self.undo_btn.clicked.connect(self._undo_box)
        self.clear_btn.clicked.connect(self._clear_boxes)
        zoom_out_btn.clicked.connect(self.canvas.zoom_out)
        zoom_in_btn.clicked.connect(self.canvas.zoom_in)
        zoom_reset_btn.clicked.connect(self.canvas.zoom_reset)

        self.gt_btn = QPushButton("Upload GT Mask…")
        self.gt_btn.setEnabled(False)
        self.gt_btn.setToolTip("Upload a ground-truth mask to evaluate segmentation accuracy")
        self.gt_btn.clicked.connect(self._upload_gt_mask)

        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.undo_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addWidget(self.gt_btn)
        btn_row.addStretch()
        btn_row.addWidget(zoom_out_btn)
        btn_row.addWidget(zoom_in_btn)
        btn_row.addWidget(zoom_reset_btn)
        root.addLayout(btn_row)

        self.status_lbl = QLabel("Open an image to begin.")
        self.status_lbl.setStyleSheet("color: #aaa; font-size: 11px;")
        root.addWidget(self.status_lbl)

        self.scale_lbl = QLabel("Scale: —")
        self.scale_lbl.setStyleSheet("color: #aaa; font-size: 11px;")
        root.addWidget(self.scale_lbl)

    def _build_model_bar(self) -> QGroupBox:
        box = QGroupBox("Model Settings")
        h   = QHBoxLayout(box)

        h.addWidget(QLabel("Config:"))
        self.config_combo = QComboBox()
        cfg_dir = os.path.join(script_dir, "sam2", "configs")
        if os.path.isdir(cfg_dir):
            for f in sorted(os.listdir(cfg_dir)):
                if f.endswith(".yaml"):
                    self.config_combo.addItem(os.path.splitext(f)[0])
        idx = self.config_combo.findText("medsam2_2021_no_lora")
        if idx >= 0:
            self.config_combo.setCurrentIndex(idx)
        h.addWidget(self.config_combo)

        h.addWidget(QLabel("Checkpoint:"))
        self.ckpt_edit = QLineEdit()
        default_ckpt   = os.path.join(
            script_dir, "exp_log", "medsam2_2021_no_lora",
            "checkpoints", "checkpoint.pt",
        )
        self.ckpt_edit.setText(default_ckpt)
        self.ckpt_edit.setMinimumWidth(280)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_ckpt)
        h.addWidget(self.ckpt_edit)
        h.addWidget(browse_btn)

        self.cuda_radio = QRadioButton("CUDA")
        self.cpu_radio  = QRadioButton("CPU")
        self.cuda_radio.toggled.connect(self._on_device_changed)
        h.addWidget(self.cuda_radio)
        h.addWidget(self.cpu_radio)

        self.load_btn     = QPushButton("Load Model")
        self.load_btn.clicked.connect(self._load_model)
        self.model_status = QLabel("Not loaded")
        self.model_status.setStyleSheet("color: #888;")
        h.addWidget(self.load_btn)
        h.addWidget(self.model_status)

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

    def _browse_ckpt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select checkpoint", "", "PyTorch (*.pt *.pth)"
        )
        if path:
            self.ckpt_edit.setText(path)

    def _load_model(self):
        config = self.config_combo.currentText().strip()
        ckpt   = self.ckpt_edit.text().strip()
        if not config:
            self._set_model_status("Select a config first.", "red")
            return
        if not os.path.isfile(ckpt):
            self._set_model_status("Checkpoint file not found.", "red")
            return

        self._set_model_status("Loading…", "#f59e0b")
        self.load_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            self._predictor = load_model(config, ckpt, self._device)
            self._set_model_status(f"Loaded  ({self._device.upper()})", "green")
        except Exception:
            self._predictor = None
            self._set_model_status("Load failed — see console.", "red")
            traceback.print_exc()
        finally:
            self.load_btn.setEnabled(True)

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
        self._pred_union = None
        self._pred_areas = []
        self._pred_masks = []
        self._img_np     = None
        self.gt_btn.setEnabled(False)
        self.result_box.clear()
        img_np = np.array(Image.open(path).convert("RGB"))
        self._img_np = img_np
        self.canvas.load_image(img_np)
        self.status_lbl.setText(
            "Drag to draw a box around each lesion. Each new drag adds another box."
        )
        self._run_ruler_detection(img_np)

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
            self._mm_per_px = mm_per_px
            self.scale_lbl.setText(
                f"Scale: {mm_per_px:.4f} mm/px  "
                f"({1/mm_per_px:.1f} px/mm, spacing {sp:.1f} px)  "
                f"[{method}, {n} ticks]"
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
            self.canvas.clear_overlay()
        elif n == 1:
            x1, y1, x2, y2 = bboxes[0]
            self.status_lbl.setText(
                f"1 box: ({x1},{y1})→({x2},{y2})  [{x2-x1}×{y2-y1}px]"
                "  —  drag again to add another box."
            )
        else:
            self.status_lbl.setText(f"{n} boxes drawn  —  segmenting…")

        if self._predictor is not None and self._img_path is not None and n > 0:
            self._run_segment()

    def _undo_box(self):
        self.canvas.remove_last_box()

    def _clear_boxes(self):
        self._bboxes = []
        self.canvas.clear_boxes()
        self.status_lbl.setText("All boxes cleared.")

    def _run_segment(self):
        if self._thread and self._thread.isRunning():
            return
        n = len(self._bboxes)
        self.status_lbl.setText(f"Segmenting {n} lesion{'s' if n > 1 else ''}…")
        QApplication.processEvents()

        self._thread = InferenceThread(
            self._predictor, self._img_path, self._bboxes, self._device
        )
        self._thread.finished.connect(self._on_done)
        self._thread.error.connect(self._on_error)
        self._thread.start()

    def _on_done(self, overlay_img: np.ndarray, pred_masks: list, pred_areas: list):
        self.canvas.show_overlay(overlay_img)

        # Store masks for GT comparison and re-overlay
        self._pred_masks = pred_masks
        self._pred_areas = pred_areas
        if pred_masks:
            union = pred_masks[0].copy()
            for m in pred_masks[1:]:
                union |= m
            self._pred_union = union
        self.gt_btn.setEnabled(bool(pred_masks))

        self.result_box.setPlainText(self._build_result_text(pred_areas))

        n       = len(pred_masks)
        orig_px = self.canvas._orig_w * self.canvas._orig_h
        frac    = sum(pred_areas) / max(1, orig_px) * 100
        self.status_lbl.setText(
            f"Done — {n} lesion(s), {sum(pred_areas):,} px ({frac:.2f}%)"
        )

    def _build_result_text(self, pred_areas: list, gt_metrics: dict | None = None) -> str:
        scale     = self._mm_per_px
        px_per_mm = 1.0 / scale if scale else None

        def fmt_area(px: int) -> str:
            if px_per_mm:
                mm2 = px / px_per_mm ** 2
                cm2 = mm2 / 100
                return f"{px:>10,} px   {mm2:>9.2f} mm²   {cm2:>8.4f} cm²"
            return f"{px:>10,} px"

        sep  = "─" * 58
        sep2 = "═" * 58
        lines = [sep]

        if scale:
            lines.append(
                f"  Scale : {scale:.4f} mm/px  ({1/scale:.1f} px/mm)"
            )
            lines.append(sep)

        lines.append(f"  {'':8}  {'Pixels':>10}   {'Area (mm²)':>9}   {'Area (cm²)':>8}")
        lines.append(sep)

        for i, px in enumerate(pred_areas):
            lines.append(f"  Lesion #{i + 1}  {fmt_area(px)}")

        if len(pred_areas) > 1:
            lines.append(sep2)
            lines.append(f"  TOTAL    {fmt_area(sum(pred_areas))}")

        lines.append(sep)

        if gt_metrics:
            lines.append("")
            lines.append("  Ground Truth Accuracy")
            lines.append(sep)

            per = gt_metrics.get("per_lesion", [])
            if per:
                lines.append("  Per-Lesion  (matched by highest IoU)")
                lines.append(sep)
                for m in per:
                    pi = m["pred_idx"] + 1
                    gi = m["gt_idx"]  + 1
                    lines.append(f"  Lesion #{pi} ↔ GT shape #{gi}")
                    lines.append(
                        f"    Dice {m['dice']:.4f}   IoU {m['iou']:.4f}"
                        f"   Prec {m['precision']:.4f}   Rec {m['recall']:.4f}"
                    )
                    diff = (m['pred_px'] - m['gt_px']) / max(1, m['gt_px']) * 100
                    sign = "+" if diff >= 0 else ""
                    lines.append(
                        f"    GT {fmt_area(m['gt_px'])}  |  "
                        f"Pred {fmt_area(m['pred_px'])}  |  Δ {sign}{diff:.1f} %"
                    )
                lines.append(sep2)
                lines.append("  Overall  (all lesions combined)")
                lines.append(sep)

            lines.append(f"  Dice Coefficient :  {gt_metrics['dice']:.4f}   ({gt_metrics['dice']*100:.2f} %)")
            lines.append(f"  IoU  (Jaccard)   :  {gt_metrics['iou']:.4f}   ({gt_metrics['iou']*100:.2f} %)")
            lines.append(f"  Precision        :  {gt_metrics['precision']:.4f}   ({gt_metrics['precision']*100:.2f} %)")
            lines.append(f"  Recall           :  {gt_metrics['recall']:.4f}   ({gt_metrics['recall']*100:.2f} %)")
            lines.append(sep)
            lines.append(f"  GT area          :  {fmt_area(gt_metrics['gt_px'])}")
            lines.append(f"  Pred area        :  {fmt_area(gt_metrics['pred_px'])}")
            diff_pct = (gt_metrics['pred_px'] - gt_metrics['gt_px']) / max(1, gt_metrics['gt_px']) * 100
            sign = "+" if diff_pct >= 0 else ""
            lines.append(f"  Area difference  :  {sign}{diff_pct:.2f} %")
            lines.append(sep)

        return "\n".join(lines)

    def _upload_gt_mask(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Ground Truth", "",
            "LabelMe JSON (*.json);;Images (*.png *.bmp *.tiff *.tif)"
        )
        if not path or self._pred_union is None:
            return
        if self._gt_thread and self._gt_thread.isRunning():
            return

        self.status_lbl.setText("Loading GT mask…")
        self.gt_btn.setEnabled(False)
        QApplication.processEvents()

        self._gt_thread = GTThread(
            self._img_np, path, self._pred_masks, self._pred_union
        )
        self._gt_thread.finished.connect(self._on_gt_done)
        self._gt_thread.error.connect(self._on_gt_error)
        self._gt_thread.start()

    def _on_gt_done(self, overlay_img: np.ndarray, gt_metrics: dict):
        self.canvas.show_overlay(overlay_img)
        self.result_box.setPlainText(
            self._build_result_text(self._pred_areas, gt_metrics)
        )
        self.gt_btn.setEnabled(True)
        self.status_lbl.setText(
            f"GT loaded — Dice {gt_metrics['dice']:.4f},  "
            f"IoU {gt_metrics['iou']:.4f}"
        )

    def _on_gt_error(self, err: str):
        self.status_lbl.setText("GT load failed — check console.")
        self.gt_btn.setEnabled(True)
        print(err)

    def _on_error(self, err: str):
        self.status_lbl.setText("Segmentation failed — check console.")
        print(err)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _set_model_status(self, text: str, color: str):
        self.model_status.setText(text)
        self.model_status.setStyleSheet(f"color: {color};")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
