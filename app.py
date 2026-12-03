"""
NE111 Plot Digitizer
====================

A single-page Streamlit app that extracts x-y data from an image of a graph.

Workflow
  1. Upload an image (png, jpg, gif, tiff, bmp, webp; colour or greyscale).
  2. Calibrate: click 3 reference points (A = where the axes meet, B = a point
     on the x-axis, C = a point on the y-axis) and type their real values.
     Linear, log and semi-log axes are supported, and so are rotated scans,
     because the calibration is a full 2D affine fit (see `fit_calibration`).
  3. Digitize: click data points. Each dataset gets its own colour. Points can
     be undone, edited or deleted in a live table, and datasets can be
     renamed or deleted.
  4. Export: download a CSV (row 1 = dataset names, row 2 = axis labels,
     then the x-y values).

Run locally:   streamlit run app.py
"""

from __future__ import annotations

import colorsys
import copy
import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

APP_DIR = Path(__file__).parent
SAMPLES = {
    "Linear plot (rotated scan)": APP_DIR / "samples" / "sample_linear_rotated.png",
    "Semi-log plot (greyscale)": APP_DIR / "samples" / "sample_semilog_grey.png",
}
UPLOAD_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]

# Marker colours for datasets 1-8 (red, blue, green, orange, purple, brown,
# yellow, black). Later datasets get generated colours (see dataset_color).
PALETTE = ["#DD2E44", "#1F6FE5", "#2E9E44", "#F28C00", "#8E44D9", "#9C5A2E", "#E5B000", "#222222"]
CAL_COLOR = (230, 0, 126)  # magenta, used for calibration markers


def dataset_color(idx: int):
    """Hex colour for dataset colour number idx. After the 8 named
    colours, new hues are generated so every dataset gets its own colour."""
    if idx < len(PALETTE):
        return PALETTE[idx]
    hue = (idx * 0.618034) % 1.0  # golden-ratio steps spread the hues out
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.80)
    return "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))
CAL_INFO = {
    "A": "where the axes meet (origin)",
    "B": "a point on the x-axis",
    "C": "a point on the y-axis",
}
MAX_IMAGE_SIDE = 4000  # very large scans are downsized to keep the app fast
VIEW_MAX_SIDE = 1400  # resolution of the image sent to the browser
HISTORY_LIMIT = 200
ZOOM_LEVELS = [1, 1.5, 2, 3, 4, 6, 8]


# ----------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any Pillow image mode to 8-bit RGB.

    Handles greyscale ("L"), 1-bit ("1"), palette ("P", e.g. GIF), images with
    transparency, CMYK JPEGs and 16/32-bit greyscale TIFFs (which Pillow cannot
    convert to RGB directly without clipping everything to white).
    """
    mode = img.mode
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(np.nan_to_num(arr).astype(np.uint8))  # 2-D uint8 -> "L"
        mode = "L"
    if mode == "P":
        img = img.convert("RGBA") if "transparency" in img.info else img.convert("RGB")
        mode = img.mode
    if mode in ("RGBA", "LA", "PA", "La", "RGBa"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")


def load_image(data: bytes) -> Image.Image:
    """Open uploaded bytes as an RGB Pillow image (first frame of GIF/TIFF)."""
    img = Image.open(io.BytesIO(data))
    try:
        img.seek(0)  # first frame of animated GIFs / multi-page TIFFs
    except (EOFError, AttributeError):
        pass
    try:
        img = ImageOps.exif_transpose(img)  # phone photos store rotation in EXIF
    except Exception:
        pass
    img = to_rgb(img)
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    return img


# ----------------------------------------------------------------------------
# Calibration maths
# ----------------------------------------------------------------------------


@dataclass
class Calibration:
    """Affine map between image pixels and (linearised) data coordinates.

    [u, v] = M @ [px, py] + c
    where u = x (or log10 x for a log axis) and v = y (or log10 y).
    A full 2x2 matrix means the x and y directions on the image can point any
    way, so rotated (and slightly skewed) scans are handled automatically.
    """

    M: np.ndarray
    c: np.ndarray
    xlog: bool
    ylog: bool
    rotation_deg: float
    axes_angle_deg: float
    x_tol: float = 0.0  # values smaller than this are rounding noise -> 0
    y_tol: float = 0.0

    def to_data(self, pix) -> np.ndarray:
        pix = np.atleast_2d(np.asarray(pix, dtype=float))
        uv = pix @ self.M.T + self.c
        x = 10.0 ** uv[:, 0] if self.xlog else uv[:, 0]
        y = 10.0 ** uv[:, 1] if self.ylog else uv[:, 1]
        if not self.xlog:
            x = np.where(np.abs(x) < self.x_tol, 0.0, x)
        if not self.ylog:
            y = np.where(np.abs(y) < self.y_tol, 0.0, y)
        return np.column_stack([x, y])

    def to_pixel(self, data) -> np.ndarray:
        data = np.atleast_2d(np.asarray(data, dtype=float))
        u = np.log10(data[:, 0]) if self.xlog else data[:, 0]
        v = np.log10(data[:, 1]) if self.ylog else data[:, 1]
        uv = np.column_stack([u, v])
        return (uv - self.c) @ np.linalg.inv(self.M).T


def parse_number(text) -> float | None:
    """Parse user-typed numbers like '2.5', '-3', '1e-4', '10^-3', '1,000'."""
    if text is None:
        return None
    s = str(text).strip().replace("−", "-").replace(" ", "").replace(",", "")
    if not s:
        return None
    m = re.fullmatch(r"10\^\(?([-+]?\d+(?:\.\d+)?)\)?", s)
    if m:
        return 10.0 ** float(m.group(1))
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def fit_calibration(cal_pix: dict, values: dict, xlog: bool, ylog: bool, image_size):
    """Fit the pixel -> data mapping.

    cal_pix: {"A": (px, py) | None, "B": ..., "C": ...}
    values:  {"x0": float|None, "y0": ..., "x1": ..., "y1": ...}
             A = (x0, y0), B = (x1, y0), C = (x0, y1)
    Returns (Calibration | None, list_of_problems, list_of_warnings).
    """
    problems, warnings = [], []
    missing = [k for k in "ABC" if cal_pix.get(k) is None]
    if missing:
        problems.append("Click on the image to place point " + ", ".join(missing) + ".")
    names = {"x0": "x value of A", "y0": "y value of A", "x1": "x value of B", "y1": "y value of C"}
    for key, label in names.items():
        if values.get(key) is None:
            problems.append(f"Type the {label}.")
    if problems:
        return None, problems, warnings

    x0, y0, x1, y1 = (values[k] for k in ("x0", "y0", "x1", "y1"))
    if x1 == x0:
        problems.append("Point B needs a different x value from point A.")
    if y1 == y0:
        problems.append("Point C needs a different y value from point A.")
    if xlog and (x0 <= 0 or x1 <= 0):
        problems.append("A logarithmic x-axis needs x values greater than 0 (e.g. 1, 10, 0.01).")
    if ylog and (y0 <= 0 or y1 <= 0):
        problems.append("A logarithmic y-axis needs y values greater than 0 (e.g. 1, 10, 0.01).")
    if problems:
        return None, problems, warnings

    P = np.array([cal_pix["A"], cal_pix["B"], cal_pix["C"]], dtype=float)
    width, height = image_size
    diag2 = float(width) ** 2 + float(height) ** 2
    ab, ac = P[1] - P[0], P[2] - P[0]
    area = abs(ab[0] * ac[1] - ab[1] * ac[0]) / 2.0
    if area < 1e-4 * diag2:
        problems.append("Points A, B and C are (almost) in a straight line. Put B along the x-axis and C along the y-axis, away from A.")
        return None, problems, warnings

    def lin(v, is_log):
        return math.log10(v) if is_log else v

    U = np.array([[lin(x0, xlog), lin(y0, ylog)],
                  [lin(x1, xlog), lin(y0, ylog)],
                  [lin(x0, xlog), lin(y1, ylog)]])
    design = np.column_stack([P, np.ones(3)])  # [px, py, 1]
    coef = np.linalg.solve(design, U)  # 3x2 -> rows: px, py, 1
    M = coef[:2, :].T
    c = coef[2, :]

    rotation = math.degrees(math.atan2(-ab[1], ab[0]))
    cosang = float(np.dot(ab, ac) / (np.linalg.norm(ab) * np.linalg.norm(ac)))
    axes_angle = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
    if not 15 <= axes_angle <= 165:
        problems.append(f"The lines A→B and A→C are only {min(axes_angle, 180 - axes_angle):.0f}° apart. "
                        "Put B along the x-axis and C along the y-axis.")
        return None, problems, warnings

    if min(np.linalg.norm(ab), np.linalg.norm(ac)) < 0.15 * min(width, height):
        warnings.append("B or C is close to A. Points spread further apart give more accurate results.")
    if abs(axes_angle - 90) > 5:
        warnings.append(f"The x and y axes you clicked are {axes_angle:.1f}° apart (normally 90°). Check that B is on the x-axis and C is on the y-axis.")

    x_tol = 1e-9 * max(abs(x0), abs(x1))
    y_tol = 1e-9 * max(abs(y0), abs(y1))
    return Calibration(M, c, xlog, ylog, rotation, axes_angle, x_tol, y_tol), problems, warnings


# ----------------------------------------------------------------------------
# CSV export
# ----------------------------------------------------------------------------


def format_number(value: float, sig: int) -> str:
    if value is None or not math.isfinite(value):
        return ""
    if value == 0:
        return "0"
    return f"{value:.{sig}g}"


def build_export_rows(datasets, calib: Calibration, xlabel: str, ylabel: str,
                      sort_by_x: bool = False, sig: int = 6):
    """Rows of the CSV: names, axis labels, then x/y pairs (padded with blanks)."""
    columns = []
    for i, ds in enumerate(datasets, start=1):
        if not ds["points"]:
            continue
        data = calib.to_data(ds["points"])
        if sort_by_x:
            data = data[np.argsort(data[:, 0], kind="stable")]
        columns.append((ds["name"].strip() or f"Dataset {i}", data))
    if not columns:
        return []
    rows = [
        [cell for name, _ in columns for cell in (name, "")],
        [cell for _ in columns for cell in (xlabel or "x", ylabel or "y")],
    ]
    n_rows = max(len(data) for _, data in columns)
    for r in range(n_rows):
        row = []
        for _, data in columns:
            if r < len(data):
                row += [format_number(data[r, 0], sig), format_number(data[r, 1], sig)]
            else:
                row += ["", ""]
        rows.append(row)
    return rows


def rows_to_csv(rows) -> bytes:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    # utf-8-sig adds a BOM so Excel shows symbols like ° or µ correctly
    return buffer.getvalue().encode("utf-8-sig")


def excel_column_name(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------


def hex_to_rgb(hex_color: str):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


@st.cache_resource
def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def compute_view(image_size, zoom: float, center_x_pct: float, center_y_pct: float):
    """Which part of the image is shown, and at what scale.

    Returns a dict: crop box (x0, y0, x1, y1) in image pixels, the scale from
    image pixels to view pixels, and the view size.
    """
    width, height = image_size
    crop_w = max(1, round(width / zoom))
    crop_h = max(1, round(height / zoom))
    cx = center_x_pct / 100 * width
    cy = center_y_pct / 100 * height
    x0 = int(round(min(max(cx - crop_w / 2, 0), width - crop_w)))
    y0 = int(round(min(max(cy - crop_h / 2, 0), height - crop_h)))
    scale = VIEW_MAX_SIDE / max(crop_w, crop_h)
    view_w = max(1, round(crop_w * scale))
    view_h = max(1, round(crop_h * scale))
    return {"box": (x0, y0, x0 + crop_w, y0 + crop_h), "scale": scale,
            "vw": view_w, "vh": view_h}


def render_view(base: Image.Image, view: dict, datasets, active_id, cal_pix,
                calib: Calibration | None, show_axes: bool, connect: bool) -> Image.Image:
    """Crop/resize the image and draw calibration markers and data points."""
    x0, y0 = view["box"][0], view["box"][1]
    scale, vw, vh = view["scale"], view["vw"], view["vh"]
    img = base.crop(view["box"]).resize((vw, vh), Image.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    r = max(4, min(9, round(max(vw, vh) / 160)))

    def to_view(p):
        return ((p[0] - x0) * scale, (p[1] - y0) * scale)

    # Calibrated axis lines (A->B and A->C), helps the user check calibration
    if calib is not None and show_axes:
        a = to_view(cal_pix["A"])
        for key in ("B", "C"):
            draw.line([a, to_view(cal_pix[key])], fill=CAL_COLOR + (140,), width=2)

    # Data points: white halo + coloured dot, so they show on any background
    for ds in datasets:
        color = hex_to_rgb(dataset_color(ds["color_idx"]))
        pts = [to_view(p) for p in ds["points"]]
        rr = r + 1 if ds["id"] == active_id else r
        if connect and len(pts) > 1:
            draw.line(pts, fill=color + (190,), width=2)
        for x, y in pts:
            if -2 * rr <= x <= vw + 2 * rr and -2 * rr <= y <= vh + 2 * rr:
                draw.ellipse([x - rr - 2, y - rr - 2, x + rr + 2, y + rr + 2], fill=(255, 255, 255, 235))
                draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=color + (255,))

    # Calibration crosshairs with labels
    font = get_font(max(14, r * 3))
    for key in "ABC":
        p = cal_pix.get(key)
        if p is None:
            continue
        x, y = to_view(p)
        arm = r * 3
        for width_px, col in ((5, (255, 255, 255, 230)), (2, CAL_COLOR + (255,))):
            draw.line([(x - arm, y), (x + arm, y)], fill=col, width=width_px)
            draw.line([(x, y - arm), (x, y + arm)], fill=col, width=width_px)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=CAL_COLOR + (255,), width=2)
        draw.text((x + arm * 0.5, y - arm * 1.6), key, font=font, fill=CAL_COLOR + (255,),
                  stroke_width=3, stroke_fill=(255, 255, 255, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


def render_overview(base: Image.Image, view: dict, max_side: int = 360) -> Image.Image:
    """Small thumbnail of the whole image with the zoomed region outlined."""
    thumb = base.copy()
    thumb.thumbnail((max_side, max_side), Image.LANCZOS)
    s = thumb.width / base.width
    x0, y0, x1, y1 = (v * s for v in view["box"])
    draw = ImageDraw.Draw(thumb)
    draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=4)
    draw.rectangle([x0, y0, x1, y1], outline=(31, 111, 229), width=2)
    return thumb


# ----------------------------------------------------------------------------
# Session state ("the document": calibration clicks + datasets)
# ----------------------------------------------------------------------------

ss = st.session_state
PERSISTENT_KEYS = [
    "step", "cal_target", "xlabel", "ylabel", "xscale", "yscale",
    "cal_x0", "cal_y0", "cal_x1", "cal_y1", "zoom", "zoom_cx", "zoom_cy",
    "connect", "show_axes", "panel_ratio", "sort_x", "sig_figs",
]


def init_state():
    defaults = {
        "img_hash": None, "image": None, "image_name": "", "sample_path": None,
        "uploader_ver": 0, "ver": 0, "flash": [], "last_click_time": None,
        "last_click": None, "view_meta": None,
        # widget-backed values
        "step": "calibrate", "prev_step": "calibrate", "cal_target": "A",
        "xlabel": "x", "ylabel": "y", "xscale": "Linear", "yscale": "Linear",
        "cal_x0": "0", "cal_y0": "0", "cal_x1": "", "cal_y1": "",
        "zoom": 1, "zoom_cx": 50, "zoom_cy": 50,
        "connect": False, "show_axes": True, "panel_ratio": "Balanced",
        "sort_x": False, "sig_figs": 6,
    }
    for key, value in defaults.items():
        if key not in ss:
            ss[key] = value
    # Streamlit forgets a widget's value when that widget is not drawn in a
    # run (e.g. the calibration inputs while you are on the Export step).
    # Re-assigning the keys turns them into normal state that persists.
    for key in PERSISTENT_KEYS:
        if key in ss:
            ss[key] = ss[key]
    if "datasets" not in ss:
        reset_document()


def new_dataset(name: str | None = None) -> dict:
    used = {ds["color_idx"] for ds in ss.get("datasets", [])}
    color_idx = next(i for i in range(len(used) + 1) if i not in used)  # never reuse a colour
    ds = {"id": ss.next_id, "name": name or f"Dataset {len(ss.get('datasets', [])) + 1}",
          "color_idx": color_idx, "points": []}
    ss.next_id += 1
    return ds


def reset_document():
    ss.next_id = 1
    ss.datasets = []
    ss.cal_pix = {"A": None, "B": None, "C": None}
    first = new_dataset("Dataset 1")
    ss.datasets = [first]
    ss.active = first["id"]
    ss.history, ss.redo = [], []
    ss.last_click = None
    ss.ver = ss.get("ver", 0) + 1


def snapshot() -> dict:
    return copy.deepcopy({"cal_pix": ss.cal_pix, "datasets": ss.datasets,
                          "active": ss.active, "next_id": ss.next_id})


def restore(snap: dict):
    ss.cal_pix = snap["cal_pix"]
    ss.datasets = snap["datasets"]
    ss.next_id = snap["next_id"]
    ids = [d["id"] for d in ss.datasets]
    ss.active = snap["active"] if snap["active"] in ids else ids[-1]
    ss.last_click = None
    ss.ver += 1  # rebuild widgets that mirror the document


def push_history():
    ss.history.append(snapshot())
    del ss.history[:-HISTORY_LIMIT]
    ss.redo = []


def flash(message: str, icon: str = ":material/check_circle:"):
    ss.flash.append((message, icon))


def active_dataset() -> dict:
    for ds in ss.datasets:
        if ds["id"] == ss.active:
            return ds
    ss.active = ss.datasets[0]["id"]
    return ss.datasets[0]


def current_calibration():
    values = {k: parse_number(ss.get(f"cal_{k}")) for k in ("x0", "y0", "x1", "y1")}
    size = ss.image.size if ss.image is not None else (1, 1)
    return fit_calibration(ss.cal_pix, values, ss.xscale == "Logarithmic",
                           ss.yscale == "Logarithmic", size)


def color_dot(ds) -> str:
    """Small HTML circle in the dataset's colour (for labels and banners)."""
    return f"<span class='dot' style='background:{dataset_color(ds['color_idx'])}'></span>"


# Simple line icons (inline SVG) used in the instruction banner above the image
_SVG = ("<svg viewBox='0 0 24 24' width='20' height='20' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{}</svg>")
ICON_TARGET = _SVG.format("<circle cx='12' cy='12' r='7'/><circle cx='12' cy='12' r='1.5'/>"
                          "<path d='M12 2v3M12 19v3M2 12h3M19 12h3'/>")
ICON_WARN = _SVG.format("<path d='M12 3 2 20h20L12 3z'/><path d='M12 10v4M12 17h.01'/>")
ICON_INFO = _SVG.format("<circle cx='12' cy='12' r='9'/><path d='M12 11v5M12 8h.01'/>")


# ----------------------------------------------------------------------------
# Callbacks (run before the script re-executes, so they may change widgets)
# ----------------------------------------------------------------------------


def on_main_click():
    value = ss.get("main_img")
    meta = ss.get("view_meta")
    if not value or meta is None or "x" not in value or not value.get("width"):
        return
    if value.get("unix_time") == ss.last_click_time:
        return  # same click reported again, never add it twice
    ss.last_click_time = value.get("unix_time")

    # rendered pixels -> view pixels -> original image pixels
    vx = value["x"] * meta["vw"] / value["width"]
    vy = value["y"] * meta["vh"] / value["height"]
    px = meta["box"][0] + vx / meta["scale"]
    py = meta["box"][1] + vy / meta["scale"]
    width, height = ss.image.size
    px = min(max(px, 0.0), width - 1e-6)
    py = min(max(py, 0.0), height - 1e-6)

    if ss.step == "calibrate":
        target = ss.cal_target
        push_history()
        ss.cal_pix[target] = [px, py]
        order = ["A", "B", "C"]
        start = order.index(target)
        nxt = next((k for k in order[start + 1:] + order[:start] if ss.cal_pix[k] is None), None)
        if nxt:
            ss.cal_target = nxt
        ss.last_click = {"pixel": (px, py), "data": None}
    elif ss.step == "digitize":
        calib, _, _ = current_calibration()
        if calib is None:
            flash("Finish calibrating the axes before adding points.", ":material/warning:")
            return
        push_history()
        ds = active_dataset()
        ds["points"].append([px, py])
        ss.ver += 1
        x, y = calib.to_data([px, py])[0]
        ss.last_click = {"pixel": (px, py), "data": (x, y), "dataset": ds["name"]}
    else:
        flash("Go to Calibrate or Digitize to click on the image.", ":material/info:")


def on_overview_click():
    value = ss.get("overview_img")
    if value and value.get("width"):
        ss.zoom_cx = int(round(100 * value["x"] / value["width"]))
        ss.zoom_cy = int(round(100 * value["y"] / value["height"]))


def on_step_change():
    if ss.step is None:  # segmented control was clicked "off"
        ss.step = ss.prev_step
    ss.prev_step = ss.step


def go_to_step(step: str):
    ss.step = step
    ss.prev_step = step


def do_undo():
    if ss.history:
        ss.redo.append(snapshot())
        restore(ss.history.pop())
        flash("Undone", ":material/undo:")


def do_redo():
    if ss.redo:
        ss.history.append(snapshot())
        restore(ss.redo.pop())
        flash("Redone", ":material/redo:")


def add_dataset():
    push_history()
    ds = new_dataset()
    ss.datasets.append(ds)
    ss.active = ds["id"]
    ss.ver += 1
    flash(f"Created {ds['name']}. New clicks go here.", ":material/add_circle:")


def delete_dataset():
    ds = active_dataset()
    push_history()
    ss.datasets = [d for d in ss.datasets if d["id"] != ds["id"]]
    if not ss.datasets:
        ss.datasets = [new_dataset("Dataset 1")]
    ss.active = ss.datasets[-1]["id"]
    ss.ver += 1
    flash(f"Deleted {ds['name']} (press Undo to bring it back).", ":material/delete:")


def remove_last_point():
    ds = active_dataset()
    if ds["points"]:
        push_history()
        ds["points"].pop()
        ss.ver += 1


def clear_points():
    ds = active_dataset()
    if ds["points"]:
        push_history()
        ds["points"] = []
        ss.ver += 1
        flash(f"Cleared all points in {ds['name']}.", ":material/clear_all:")


def rename_dataset(ds_id: int, widget_key: str):
    new_name = (ss.get(widget_key) or "").strip()
    for ds in ss.datasets:
        if ds["id"] == ds_id and new_name and new_name != ds["name"]:
            push_history()
            ds["name"] = new_name


def select_dataset(widget_key: str):
    ss.active = ss[widget_key]


def start_over():
    push_history()
    history = ss.history
    ss.cal_pix = {"A": None, "B": None, "C": None}
    ss.next_id = 1
    ss.datasets = []
    first = new_dataset("Dataset 1")
    ss.datasets = [first]
    ss.active = first["id"]
    ss.history = history
    ss.ver += 1
    ss.cal_target = "A"
    go_to_step("calibrate")
    flash("Cleared calibration and all datasets (Undo is still available).", ":material/restart_alt:")


def load_sample(path: str):
    ss.sample_path = path
    ss.uploader_ver += 1  # clears the file uploader so the sample is used


# ----------------------------------------------------------------------------
# UI sections
# ----------------------------------------------------------------------------

CSS = """
<style>
/* Mostly-white background with soft red, orange, pink and blue glows that
   drift slowly around the edges. Two large layers each carry two colour blobs
   and rotate in opposite directions (transform-only, so it stays smooth). */
[data-testid="stApp"] {background: #ffffff;}
[data-testid="stApp"]::before, [data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; top: 50%; left: 50%; width: 150vmax; height: 150vmax;
  pointer-events: none; z-index: 0; will-change: transform; background-repeat: no-repeat;
}
[data-testid="stApp"]::before {
  background-image:
    radial-gradient(circle at 26% 26%, rgba(255, 64, 80, 0.42), rgba(255, 64, 80, 0) 24%),
    radial-gradient(circle at 74% 74%, rgba(56, 128, 255, 0.42), rgba(56, 128, 255, 0) 24%);
  animation: drift-a 38s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::before {
  background-image:
    radial-gradient(circle at 74% 26%, rgba(255, 150, 30, 0.40), rgba(255, 150, 30, 0) 23%),
    radial-gradient(circle at 26% 74%, rgba(255, 92, 170, 0.38), rgba(255, 92, 170, 0) 23%);
  animation: drift-b 46s ease-in-out infinite alternate;
}
@keyframes drift-a {
  0%   {transform: translate(-50%, -50%) rotate(0deg) scale(1);}
  50%  {transform: translate(-46%, -53%) rotate(70deg) scale(1.08);}
  100% {transform: translate(-53%, -47%) rotate(140deg) scale(0.96);}
}
@keyframes drift-b {
  0%   {transform: translate(-50%, -50%) rotate(0deg) scale(1.04);}
  50%  {transform: translate(-54%, -48%) rotate(-80deg) scale(0.95);}
  100% {transform: translate(-47%, -52%) rotate(-150deg) scale(1.06);}
}
@media (prefers-reduced-motion: reduce) {
  [data-testid="stApp"]::before, [data-testid="stAppViewContainer"]::before {animation: none;}
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMain"] {position: relative; z-index: 1;}
.hero {text-align: center; margin-bottom: 0.4rem;}
.hero h1 {font-size: 3rem; padding: 0; margin: 0 !important;}
.hero .subtitle {margin: 0.2rem 0 0 0;}
.dot {display: inline-block; width: 0.7em; height: 0.7em; border-radius: 50%;
      vertical-align: 0.05em; margin: 0 0.15em; box-shadow: 0 0 0 2px #fff, 0 0 0 3px rgba(0,0,0,.12);}
.chips {display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.1rem 0 0.6rem 0;}
.chip {font-size: 0.8rem; padding: 0.15rem 0.6rem; border-radius: 999px; background: rgba(255,255,255,.8);
       border: 1px solid #E0E3E8; color: #374151;}
.chip.active {border-color: #1F6FE5; color: #123a8a; font-weight: 600;}
/* Panels get a frosted white card so text stays easy to read over the colours */
[data-testid="stExpander"] details, .st-key-calgrid {
  background: rgba(255, 255, 255, 0.78); backdrop-filter: blur(6px); border-radius: 0.6rem;
}
h1 {font-weight: 700 !important; letter-spacing: -0.02em;}
.block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1500px;}
h1 {margin-bottom: 0 !important;}
.subtitle {color: #5b6472; margin-top: -0.3rem; margin-bottom: 0.8rem;}
.banner {padding: 0.55rem 0.9rem; border-radius: 0.5rem; margin-bottom: 0.5rem;
         font-size: 1.02rem; border: 1px solid; display: flex; align-items: center; gap: 0.55rem;}
.banner svg {flex-shrink: 0;}
.banner.go   {background: rgba(238, 244, 255, 0.92); border-color: #BFD3FF; color: #123a8a;}
.banner.warn {background: rgba(255, 246, 229, 0.92); border-color: #FFD999; color: #7a4b00;}
.banner.off  {background: rgba(243, 244, 246, 0.92); border-color: #E0E3E8; color: #4b5563;}
.howto li {margin-bottom: 0.25rem;}
.grid-head {font-size: 0.8rem; color: #6b7280; font-weight: 600;}
.point-desc {font-size: 0.78rem; color: #6b7280; line-height: 1.1;}
.same-as {font-size: 0.85rem; color: #9ca3af; font-style: italic; padding-left: 0.3rem;}
div[data-testid="stCaptionContainer"] {color: #5b6472;}
</style>
"""

HOW_TO = """
<ol class="howto">
<li><b>Upload</b> a picture of a graph (PNG, JPG, GIF, TIFF, BMP, WebP; colour or greyscale).</li>
<li><b>Calibrate:</b> click <b>A</b> where the axes meet, <b>B</b> on a labelled tick of the x-axis and
<b>C</b> on a labelled tick of the y-axis, then type their values. Pick log scale for log axes.
Rotated scans are handled automatically.</li>
<li><b>Digitize:</b> click on the data. Use <b>New dataset</b> for each line or curve; every dataset gets its own colour.
Fix mistakes with <b>Undo</b> or edit the table directly.</li>
<li><b>Export:</b> name your axes and download the CSV.</li>
</ol>
"""


def section_upload():
    loaded = ss.image is not None
    label = f"Image: **{ss.image_name}** ({ss.image.width}×{ss.image.height} px). Upload a different image" if loaded else "Upload an image"
    with st.expander(label, expanded=not loaded, icon=":material/image:" if loaded else ":material/upload:"):
        uploaded = st.file_uploader(
            "Choose an image of a plot",
            type=UPLOAD_TYPES,
            key=f"uploader_{ss.uploader_ver}",
            help="PNG, JPG, GIF, TIFF, BMP or WebP. Colour and greyscale both work.",
        )
        available = {k: v for k, v in SAMPLES.items() if v.exists()}
        if available:
            st.caption("No plot handy? Try a sample:")
            cols = st.columns(len(available))
            for col, (name, path) in zip(cols, available.items()):
                col.button(name, on_click=load_sample, args=(str(path),), width="stretch")

    data, name = None, ""
    if uploaded is not None:
        data, name = uploaded.getvalue(), uploaded.name
    elif ss.sample_path and Path(ss.sample_path).exists():
        data, name = Path(ss.sample_path).read_bytes(), Path(ss.sample_path).name

    if data is not None:
        digest = hashlib.md5(data).hexdigest()
        if digest != ss.img_hash:
            try:
                img = load_image(data)
            except Exception as exc:  # noqa: BLE001 - show any decoding problem to the user
                st.error(f"Sorry, that file could not be opened as an image ({exc}). Try saving it as PNG or JPG.")
                return
            ss.image, ss.image_name, ss.img_hash = img, name, digest
            reset_document()
            # a new plot needs its own calibration: never reuse old values silently
            for key, value in {"cal_x0": "0", "cal_y0": "0", "cal_x1": "", "cal_y1": "",
                               "xscale": "Linear", "yscale": "Linear",
                               "xlabel": "x", "ylabel": "y"}.items():
                ss[key] = value
            ss.zoom, ss.zoom_cx, ss.zoom_cy = 1, 50, 50
            ss.cal_target = "A"
            go_to_step("calibrate")
            st.rerun()


def step_label(step: str, calib_ok: bool) -> str:
    n_points = sum(len(d["points"]) for d in ss.datasets)
    if step == "calibrate":
        return ":material/tune: Calibrate" + (" :material/check:" if calib_ok else "")
    if step == "digitize":
        return f":material/ads_click: Digitize ({n_points})"
    return ":material/download: Export"


def panel_calibrate(calib, problems, warnings):
    st.markdown("**Axis names** (used in the CSV)")
    c1, c2 = st.columns(2)
    c1.text_input("x-axis label", key="xlabel", placeholder="e.g. Time (s)")
    c2.text_input("y-axis label", key="ylabel", placeholder="e.g. Voltage (V)")

    st.markdown("**Axis scales**")
    c1, c2 = st.columns(2)
    c1.radio("x-axis scale", ["Linear", "Logarithmic"], key="xscale", horizontal=True)
    c2.radio("y-axis scale", ["Linear", "Logarithmic"], key="yscale", horizontal=True)

    st.markdown("**Reference points**")
    st.caption("Click each point on the image, then type its real value. "
               "Points on labelled tick marks, far apart, give the best accuracy.")
    st.radio("Your next click places:", ["A", "B", "C"], key="cal_target", horizontal=True,
             format_func=lambda k: f"Point {k}" + (" ✓" if ss.cal_pix[k] else ""))

    widths = [1.25, 1, 1]
    with st.container(border=True, key="calgrid"):
        h0, h1, h2 = st.columns(widths, vertical_alignment="bottom")
        h0.markdown("<span class='grid-head'>Point</span>", unsafe_allow_html=True)
        h1.markdown(f"<span class='grid-head'>x value ({ss.xlabel or 'x'})</span>", unsafe_allow_html=True)
        h2.markdown(f"<span class='grid-head'>y value ({ss.ylabel or 'y'})</span>", unsafe_allow_html=True)
        same = "<div class='same-as'>same as A</div>"
        for key in "ABC":
            placed = ss.cal_pix[key] is not None
            c0, c1, c2 = st.columns(widths, vertical_alignment="center")
            mark = ":green[:material/check_circle:]" if placed else ":gray[:material/radio_button_unchecked:]"
            c0.markdown(f"{mark} **{key}**  \n"
                        f"<span class='point-desc'>{CAL_INFO[key]}</span>", unsafe_allow_html=True)
            if key == "A":
                c1.text_input("x value at A", key="cal_x0", placeholder="e.g. 0", label_visibility="collapsed")
                c2.text_input("y value at A", key="cal_y0", placeholder="e.g. 0", label_visibility="collapsed")
            elif key == "B":
                c1.text_input("x value at B", key="cal_x1", placeholder="e.g. 10", label_visibility="collapsed")
                c2.markdown(same, unsafe_allow_html=True)
            else:
                c1.markdown(same, unsafe_allow_html=True)
                c2.text_input("y value at C", key="cal_y1", placeholder="e.g. 100", label_visibility="collapsed")

    if calib is not None:
        st.success(f"Calibrated. Image rotation ≈ {calib.rotation_deg:+.1f}°, "
                   f"axes {calib.axes_angle_deg:.1f}° apart.", icon=":material/check_circle:")
        for w in warnings:
            st.warning(w, icon=":material/warning:")
        st.button("Start digitizing", icon=":material/arrow_forward:", type="primary", width="stretch",
                  on_click=go_to_step, args=("digitize",))
    else:
        st.info("**To finish calibration:**\n" + "\n".join(f"- {p}" for p in problems))
    st.caption("Log axes: type the real value at the tick (e.g. `0.001` or `10^-3`), not the exponent.")


def panel_digitize(calib):
    if calib is None:
        st.warning("Calibrate the axes first so clicks can be turned into numbers.", icon=":material/warning:")
        st.button("Go to calibration", icon=":material/arrow_back:", on_click=go_to_step, args=("calibrate",))
        return

    ds = active_dataset()
    ids = [d["id"] for d in ss.datasets]
    lookup = {d["id"]: d for d in ss.datasets}
    select_key = f"ds_select_{ss.ver}"
    st.selectbox(
        "Dataset you are clicking on",
        ids,
        index=ids.index(ds["id"]),
        key=select_key,
        format_func=lambda i: f"{lookup[i]['name']}  ·  {len(lookup[i]['points'])} points",
        on_change=select_dataset,
        args=(select_key,),
    )
    chips = "".join(f"<span class='chip{' active' if d['id'] == ds['id'] else ''}'>{color_dot(d)}{d['name']} "
                    f"({len(d['points'])})</span>" for d in ss.datasets)
    st.markdown(f"<div class='chips'>{chips}</div>", unsafe_allow_html=True)
    name_key = f"ds_name_{ds['id']}_{ss.ver}"
    st.text_input("Dataset name", value=ds["name"], key=name_key,
                  on_change=rename_dataset, args=(ds["id"], name_key))

    c1, c2 = st.columns(2)
    c1.button("New dataset", icon=":material/add:", on_click=add_dataset, width="stretch", type="primary")
    c2.button("Delete this dataset", icon=":material/delete:", on_click=delete_dataset, width="stretch")
    c1, c2 = st.columns(2)
    c1.button("Remove last point", icon=":material/backspace:", on_click=remove_last_point, width="stretch",
              disabled=not ds["points"])
    c2.button("Clear all points", icon=":material/clear_all:", on_click=clear_points, width="stretch",
              disabled=not ds["points"])

    st.markdown(f"**Points in** {color_dot(ds)} **{ds['name']}**", unsafe_allow_html=True)
    st.caption("Edit a value to move its marker. Select rows and press Delete to remove them, "
               "or add a row at the bottom to type in a point.")
    pts = np.asarray(ds["points"], dtype=float).reshape(-1, 2)
    data = calib.to_data(pts) if len(pts) else np.empty((0, 2))
    df = pd.DataFrame({"#": np.arange(1, len(data) + 1), "x": data[:, 0], "y": data[:, 1]})
    edited = st.data_editor(
        df,
        key=f"editor_{ds['id']}_{ss.ver}",
        num_rows="dynamic",
        hide_index=True,
        disabled=["#"],
        width="stretch",
        height=min(420, 38 + 35 * (len(df) + 1)),
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "x": st.column_config.NumberColumn(ss.xlabel or "x", format="%.5g"),
            "y": st.column_config.NumberColumn(ss.ylabel or "y", format="%.5g"),
        },
    )
    new_vals = edited[["x", "y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    changed = new_vals.shape != data.shape or not np.allclose(new_vals, data, rtol=1e-12, atol=0, equal_nan=True)
    if changed:
        complete = ~np.isnan(new_vals).any(axis=1)
        if not complete.all():
            st.caption("Type both an x and a y value to add the new point.")
        elif (calib.xlog and (new_vals[:, 0] <= 0).any()) or (calib.ylog and (new_vals[:, 1] <= 0).any()):
            st.error("Values on a logarithmic axis must be greater than 0.")
        else:
            push_history()
            ds["points"] = calib.to_pixel(new_vals).tolist() if len(new_vals) else []
            ss.ver += 1
            st.rerun()

    rows = build_export_rows(ss.datasets, calib, ss.xlabel, ss.ylabel, ss.sort_x, int(ss.sig_figs))
    with st.expander("Live CSV table (all datasets)", expanded=True, icon=":material/table_chart:"):
        if rows:
            st.dataframe(pd.DataFrame(rows, columns=[excel_column_name(i) for i in range(len(rows[0]))]),
                         hide_index=True, width="stretch", height=min(320, 38 + 35 * len(rows)))
            st.caption("Updates as you click or edit points. Download it in the Export step.")
        else:
            st.caption("Click on the plot to add points; they appear here as CSV rows.")


def panel_export(calib, problems):
    if calib is None:
        st.warning("Calibrate the axes first. Export needs a calibration to turn clicks into numbers.", icon=":material/warning:")
        st.button("Go to calibration", icon=":material/arrow_back:", on_click=go_to_step, args=("calibrate",), key="exp_to_cal")
        return

    c1, c2 = st.columns(2)
    c1.text_input("x-axis label", key="xlabel")
    c2.text_input("y-axis label", key="ylabel")
    c1, c2 = st.columns(2)
    c1.checkbox("Sort each dataset by x", key="sort_x",
                help="Off = points stay in the order you clicked them.")
    c2.number_input("Significant figures", min_value=2, max_value=12, step=1, key="sig_figs")

    rows = build_export_rows(ss.datasets, calib, ss.xlabel, ss.ylabel, ss.sort_x, int(ss.sig_figs))
    empty = [d["name"] for d in ss.datasets if not d["points"]]
    if not rows:
        st.info("No points yet. Go to **Digitize** and click on your data.", icon=":material/info:")
        return

    st.markdown("**Preview** (exactly what the CSV file will contain)")
    preview = pd.DataFrame(rows, columns=[excel_column_name(i) for i in range(len(rows[0]))])
    st.dataframe(preview, hide_index=True, width="stretch",
                 height=min(420, 38 + 35 * len(preview)))
    st.caption("Row 1: dataset names · Row 2: axis labels · Rows 3+: x, y values")
    if empty:
        st.caption("Not included (no points): " + ", ".join(empty))

    stem = Path(ss.image_name).stem or "plot"
    filename = st.text_input("File name", value=f"{stem}_digitized.csv", key="csv_name")
    if not filename.lower().endswith(".csv"):
        filename += ".csv"
    st.download_button("Download CSV", icon=":material/download:", data=rows_to_csv(rows), file_name=filename,
                       mime="text/csv", type="primary", width="stretch",
                       on_click="ignore")

    full = {"box": (0, 0, ss.image.width, ss.image.height), "scale": 1.0,
            "vw": ss.image.width, "vh": ss.image.height}
    marked = render_view(ss.image, full, ss.datasets, ss.active, ss.cal_pix, calib,
                         ss.show_axes, ss.connect)
    buffer = io.BytesIO()
    marked.save(buffer, format="PNG")
    st.download_button("Download marked-up image (PNG)", icon=":material/image:", data=buffer.getvalue(),
                       file_name=f"{stem}_marked.png", mime="image/png",
                       width="stretch", on_click="ignore")


def image_area(calib):
    # --- what will a click do? -------------------------------------------
    if ss.step == "calibrate":
        target = ss.cal_target
        verb = "move" if ss.cal_pix[target] else "place"
        banner = f"{ICON_TARGET}<span>Click to {verb} <b>point {target}</b>: {CAL_INFO[target]}</span>"
        kind = "go"
    elif ss.step == "digitize":
        if calib is None:
            banner, kind = f"{ICON_WARN}<span>Calibrate the axes first, then add points.</span>", "warn"
        else:
            ds = active_dataset()
            banner = f"{ICON_TARGET}<span>Click on the data to add points to {color_dot(ds)}<b>{ds['name']}</b></span>"
            kind = "go"
    else:
        banner, kind = f"{ICON_INFO}<span>Clicking on the image is off while you export.</span>", "off"
    st.markdown(f"<div class='banner {kind}'>{banner}</div>", unsafe_allow_html=True)

    # --- toolbar ------------------------------------------------------------
    c1, c2, c3, c4 = st.columns([1, 1, 2.6, 1], vertical_alignment="bottom")
    c1.button("Undo", icon=":material/undo:", on_click=do_undo, disabled=not ss.history, width="stretch")
    c2.button("Redo", icon=":material/redo:", on_click=do_redo, disabled=not ss.redo, width="stretch")
    c3.select_slider(":material/zoom_in: Zoom", options=ZOOM_LEVELS, key="zoom", format_func=lambda z: f"{z:g}×")
    with c4.popover("View", icon=":material/tune:", width="stretch"):
        view_options()

    view = compute_view(ss.image.size, ss.zoom, ss.zoom_cx, ss.zoom_cy)
    if ss.zoom > 1:
        c1, c2 = st.columns([1, 2], vertical_alignment="center")
        with c1:
            streamlit_image_coordinates(render_overview(ss.image, view), key="overview_img",
                                        width="stretch", on_click=on_overview_click,
                                        cursor="pointer", image_format="JPEG", jpeg_quality=80)
        with c2:
            st.caption("Click the small map to jump there, or use the sliders.")
            st.slider("Pan left ↔ right", 0, 100, key="zoom_cx", format="%d%%")
            st.slider("Pan up ↕ down", 0, 100, key="zoom_cy", format="%d%%")
        view = compute_view(ss.image.size, ss.zoom, ss.zoom_cx, ss.zoom_cy)

    # --- the clickable image -----------------------------------------------
    picture = render_view(ss.image, view, ss.datasets, ss.active, ss.cal_pix, calib,
                          ss.show_axes, ss.connect)
    ss.view_meta = view
    streamlit_image_coordinates(picture, key="main_img", width="stretch",
                                on_click=on_main_click, cursor="crosshair",
                                image_format="JPEG", jpeg_quality=90)

    last = ss.last_click
    if last:
        px, py = last["pixel"]
        if last.get("data") is not None:
            x, y = last["data"]
            st.caption(f"Last point → {ss.xlabel or 'x'} = **{x:.5g}**, {ss.ylabel or 'y'} = **{y:.5g}** "
                       f"(pixel {px:.1f}, {py:.1f})")
        else:
            st.caption(f"Last click → pixel ({px:.1f}, {py:.1f})")


def view_options():
    st.radio("Image panel size", ["Compact", "Balanced", "Large"], key="panel_ratio",
             horizontal=True, help="Make the image bigger or smaller compared with the controls.")
    st.toggle("Connect points with lines", key="connect")
    st.toggle("Show calibrated axes", key="show_axes")
    st.divider()
    st.button("Start over on this image", icon=":material/restart_alt:", on_click=start_over, width="stretch",
              help="Clears calibration and all datasets. Undo still works.")


def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon=":material/insights:", layout="wide")
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)

    for message, icon in ss.flash:
        try:
            st.toast(message, icon=icon)
        except Exception:  # never let a pop-up crash the app
            st.toast(message)
    ss.flash = []

    _, t1, t2 = st.columns([1, 4, 1], vertical_alignment="center")
    with t1:
        st.markdown("<div class='hero'><h1>Plot Digitizer</h1><div class='subtitle'>Turn a picture of a graph "
                    "back into numbers: upload → calibrate → click → download CSV.</div></div>",
                    unsafe_allow_html=True)
    with t2:
        with st.popover("How to use", icon=":material/help:", width="stretch"):
            st.markdown(HOW_TO, unsafe_allow_html=True)
            st.caption("Tips: zoom in for precise clicks. Undo covers clicks, edits, renames and deletions.")

    section_upload()

    if ss.image is None:
        st.markdown("#### How it works")
        st.markdown(HOW_TO, unsafe_allow_html=True)
        return

    calib, problems, warnings = current_calibration()
    ratio = {"Compact": [1.1, 1], "Balanced": [1.6, 1], "Large": [2.4, 1]}[ss.panel_ratio]
    left, right = st.columns(ratio, gap="large")

    # Controls are drawn first so the image below reflects their latest values.
    with right:
        st.segmented_control(
            "Step", ["calibrate", "digitize", "export"], key="step",
            format_func=lambda s: step_label(s, calib is not None),
            on_change=on_step_change, label_visibility="collapsed",
        )
        if ss.step == "calibrate":
            panel_calibrate(calib, problems, warnings)
        elif ss.step == "digitize":
            panel_digitize(calib)
        else:
            panel_export(calib, problems)

    with left:
        image_area(calib)


if __name__ == "__main__":
    main()
