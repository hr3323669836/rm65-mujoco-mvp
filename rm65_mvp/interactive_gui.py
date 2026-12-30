"""Persistent Tkinter + Pillow interactive control panel paired with MuJoCo 3D viewer."""

from __future__ import annotations

from pathlib import Path
import time
import tkinter as tk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from rm65_mvp.config import (
    CHESSBOARD_SIZE,
    CYLINDER_COLORS,
    SORTING_SCENE_XML,
    SORTING_WORKMAT_CENTER_XY,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_OUTER_SIZE,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import WorkspaceDetectionResult
from rm65_mvp.sorting_pipeline import (
    InteractiveSortingSession,
    chessboard_coord_to_world_xy,
    list_reachable_chessboard_coords,
    world_xy_to_nearest_chessboard_coord,
)
from scripts.build_assets import build_all_assets

_VALID_COLS: str = "ABCDEFGHIJKLMNO"
_STAR_POINTS: tuple[str, ...] = ("D4", "D12", "H8", "L4", "L12")

_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
_FONT_CANDIDATES_REG: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)

_COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "red": (235, 58, 58),
    "yellow": (244, 214, 34),
    "blue": (46, 128, 245),
}
_COLOR_DARK_RGB: dict[str, tuple[int, int, int]] = {
    "red": (130, 26, 26),
    "yellow": (140, 118, 12),
    "blue": (20, 62, 140),
}
_COLOR_CN: dict[str, str] = {
    "red": "红",
    "yellow": "黄",
    "blue": "蓝",
}


def load_cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load an anti-aliased CJK TrueType font (avoiding Conda X11 core font tofu)."""
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for path_str in candidates:
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines() or [""]:
        cur = ""
        for ch in raw_line:
            trial = cur + ch
            bbox = draw.textbbox((0, 0), trial, font=font)
            if cur and (bbox[2] - bbox[0]) > max_width:
                lines.append(cur)
                cur = ch
            else:
                cur = trial
        lines.append(cur)
    return lines


def _render_button_image(
    text: str,
    width: int,
    height: int,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int] = (242, 246, 252),
    border_rgb: tuple[int, int, int] | None = None,
    border_width: int = 2,
    font_size: int = 14,
    bold: bool = True,
) -> Image.Image:
    img = Image.new("RGB", (width, height), (28, 32, 40))
    draw = ImageDraw.Draw(img)
    outline = border_rgb if border_rgb is not None else bg_rgb
    draw.rounded_rectangle(
        (1, 1, width - 2, height - 2),
        radius=7,
        fill=bg_rgb,
        outline=outline,
        width=border_width,
    )
    font = load_cjk_font(font_size, bold=bold)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (width - tw) * 0.5 - bbox[0]
    ty = (height - th) * 0.5 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fg_rgb)
    return img


class BoardMapRenderer:
    """Pure-Pillow interactive 15x15 chessboard + 3 touching 100x100mm supply boxes renderer & hit-tester."""

    def __init__(
        self,
        width: int = 520,
        height: int = 620,
        reachable_coords: set[str] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.reachable_coords: set[str] = set() if reachable_coords is None else set(reachable_coords)

        # Chessboard layout matching wrist camera orientation:
        # Row 1..15 (+X) left-to-right, Col A..O (-Y) top-to-bottom, B0|B1|B2 flush below Col O
        self._board_size = 406.0
        self._board_x0 = 66.0
        self._board_y0 = 50.0
        self._board_x1 = self._board_x0 + self._board_size
        self._board_y1 = self._board_y0 + self._board_size
        self._step = self._board_size / 14.0

        # Supply box strip aligned with 300 mm board span (X in [0.140, 0.440] m)
        self._box_side = self._board_size / 3.0
        self._box_y0 = self._board_y1 + 14.0
        self._box_y1 = self._box_y0 + self._box_side * 0.80

        self._font_title = load_cjk_font(16, bold=True)
        self._font_label = load_cjk_font(12, bold=True)
        self._font_small = load_cjk_font(11, bold=False)

        self._last_token_centers: dict[str, tuple[float, float]] = {}

    def _coord_to_px(self, col_idx: int, row_idx: int) -> tuple[float, float]:
        px = self._board_x0 + row_idx * self._step
        py = self._board_y0 + col_idx * self._step
        return (px, py)

    def _world_to_px(self, xy: tuple[float, float] | np.ndarray, zone: str) -> tuple[float, float]:
        wx, wy = float(xy[0]), float(xy[1])
        half_board = 0.5 * CHESSBOARD_SIZE
        cx, cy = SORTING_WORKMAT_CENTER_XY
        x_min = cx - half_board
        u = (wx - x_min) / CHESSBOARD_SIZE

        if zone == "box":
            by_center = SUPPLY_BOX_CENTERS_XY[0][1]
            v = (by_center + 0.5 * SUPPLY_BOX_OUTER_SIZE - wy) / SUPPLY_BOX_OUTER_SIZE
            return (
                self._board_x0 + u * self._board_size,
                self._box_y0 + v * (self._box_y1 - self._box_y0),
            )
        y_max = cy + half_board
        v = (y_max - wy) / CHESSBOARD_SIZE
        return (
            self._board_x0 + u * self._board_size,
            self._board_y0 + v * self._board_size,
        )

    def _box_rect(self, box_idx: int) -> tuple[float, float, float, float]:
        x0 = self._board_x0 + box_idx * self._box_side + 2.0
        x1 = self._board_x0 + (box_idx + 1) * self._box_side - 2.0
        return (x0, self._box_y0, x1, self._box_y1)

    def render(
        self,
        scan: WorkspaceDetectionResult | None,
        selected_color: str = "red",
        selected_target: str | None = None,
    ) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (28, 32, 40))
        draw = ImageDraw.Draw(img)

        # Header
        draw.text(
            (22, 14),
            "15×15 棋盘与三联放置盒交互图（与腕部相机同向）",
            font=self._font_title,
            fill=(235, 240, 248),
        )

        # Wood workmat border around chessboard
        pad = 14.0
        draw.rounded_rectangle(
            (self._board_x0 - pad, self._board_y0 - pad, self._board_x1 + pad, self._board_y1 + pad),
            radius=6,
            fill=(218, 188, 142),
            outline=(152, 124, 86),
            width=2,
        )

        # Grid lines + axis labels
        grid_color = (95, 75, 55)
        for i in range(15):
            # Vertical lines (Row 1..15, +X left->right)
            gx = self._board_x0 + i * self._step
            draw.line((gx, self._board_y0, gx, self._board_y1), fill=grid_color, width=1)
            row_txt = str(i + 1)
            rb = draw.textbbox((0, 0), row_txt, font=self._font_small)
            draw.text(
                (gx - (rb[2] - rb[0]) * 0.5, self._board_y0 - 29),
                row_txt,
                font=self._font_small,
                fill=(200, 208, 220),
            )

            # Horizontal lines (Col A..O, -Y top->bottom)
            gy = self._board_y0 + i * self._step
            draw.line((self._board_x0, gy, self._board_x1, gy), fill=grid_color, width=1)
            col_txt = _VALID_COLS[i]
            cb = draw.textbbox((0, 0), col_txt, font=self._font_small)
            draw.text(
                (self._board_x0 - 30 - (cb[2] - cb[0]) * 0.5, gy - (cb[3] - cb[1]) * 0.5 - 2),
                col_txt,
                font=self._font_small,
                fill=(200, 208, 220),
            )

        # Subtle gray markers on unreachable dead-zone intersections
        for col_idx, col_ch in enumerate(_VALID_COLS):
            for row_idx in range(15):
                coord = f"{col_ch}{row_idx + 1}"
                if coord not in self.reachable_coords:
                    px, py = self._coord_to_px(col_idx, row_idx)
                    r = 4.0
                    draw.line((px - r, py - r, px + r, py + r), fill=(125, 118, 108), width=2)
                    draw.line((px - r, py + r, px + r, py - r), fill=(125, 118, 108), width=2)

        # Star points (D4, D12, H8, L4, L12)
        for coord in _STAR_POINTS:
            col_idx = _VALID_COLS.index(coord[0])
            row_idx = int(coord[1:]) - 1
            px, py = self._coord_to_px(col_idx, row_idx)
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(68, 52, 36))

        # 3 touching 100x100mm shallow supply boxes beneath chessboard
        for b_idx in range(3):
            x0, y0, x1, y1 = self._box_rect(b_idx)
            is_sel_box = selected_target == f"B{b_idx}"
            outline_col = (255, 225, 90) if is_sel_box else (165, 174, 188)
            draw.rounded_rectangle(
                (x0, y0, x1, y1),
                radius=4,
                fill=(108, 114, 124),
                outline=outline_col,
                width=3 if is_sel_box else 2,
            )
            draw.rectangle(
                (x0 + 6, y0 + 6, x1 - 6, y1 - 6),
                fill=(86, 92, 102),
                outline=(72, 76, 84),
                width=1,
            )
            draw.text(
                (x0 + 10, y1 - 21),
                f"B{b_idx} (100×100)",
                font=self._font_small,
                fill=(216, 222, 232),
            )

        # Target crosshair highlight on selected chessboard intersection
        if selected_target and selected_target not in ("BOX", "B0", "B1", "B2"):
            tok = selected_target.strip().upper()
            if len(tok) >= 2 and tok[0] in _VALID_COLS and tok[1:].isdigit():
                row_n = int(tok[1:])
                if 1 <= row_n <= 15:
                    tx, ty = self._coord_to_px(_VALID_COLS.index(tok[0]), row_n - 1)
                    rr = 14
                    draw.ellipse((tx - rr, ty - rr, tx + rr, ty + rr), outline=(255, 235, 90), width=3)
                    draw.line((tx - 18, ty, tx + 18, ty), fill=(255, 235, 90), width=2)
                    draw.line((tx, ty - 18, tx, ty + 18), fill=(255, 235, 90), width=2)

        # Live detected red/yellow/blue cylinder tokens
        self._last_token_centers.clear()
        if scan is not None and scan.ok:
            for color in CYLINDER_COLORS:
                det = scan.detections.get(color)
                if det is None:
                    continue
                px, py = self._world_to_px(det.xy_world, det.zone)
                self._last_token_centers[color] = (px, py)
                r_tok = 14.0
                if color == selected_color:
                    draw.ellipse(
                        (px - r_tok - 4, py - r_tok - 4, px + r_tok + 4, py + r_tok + 4),
                        outline=(255, 240, 120),
                        width=3,
                    )
                draw.ellipse(
                    (px - r_tok, py - r_tok, px + r_tok, py + r_tok),
                    fill=_COLOR_RGB[color],
                    outline=_COLOR_DARK_RGB[color],
                    width=2,
                )
                label = _COLOR_CN[color]
                lb = draw.textbbox((0, 0), label, font=self._font_label)
                txt_col = (24, 24, 28) if color == "yellow" else (255, 255, 255)
                draw.text(
                    (px - (lb[2] - lb[0]) * 0.5 - lb[0], py - (lb[3] - lb[1]) * 0.5 - lb[1]),
                    label,
                    font=self._font_label,
                    fill=txt_col,
                )

        # Bottom legend
        draw.text(
            (22, self.height - 28),
            "单击圆柱选颜色 | 单击格点/盒填指令 | 双击格点/盒立即抓取 | 灰×=臂展死区",
            font=self._font_small,
            fill=(172, 182, 198),
        )
        return img

    def hit_test(self, px: int, py: int) -> tuple[str, str] | None:
        """Map canvas click (px, py) to ('cylinder', color) | ('board', coord) | ('unreachable', coord) | ('box', 'B0..B2')."""
        # 1. Check detected cylinder tokens first for easy color selection
        best_tok: tuple[float, str] | None = None
        for color, (tx, ty) in self._last_token_centers.items():
            d = float(np.hypot(px - tx, py - ty))
            if d <= 18.0 and (best_tok is None or d < best_tok[0]):
                best_tok = (d, color)
        if best_tok is not None:
            return ("cylinder", best_tok[1])

        # 2. Check supply boxes B0..B2
        for b_idx in range(3):
            x0, y0, x1, y1 = self._box_rect(b_idx)
            if x0 <= px <= x1 and y0 <= py <= y1:
                return ("box", f"B{b_idx}")

        # 3. Check 15x15 chessboard intersections
        half_step = 0.5 * self._step
        if (
            self._board_x0 - half_step <= px <= self._board_x1 + half_step
            and self._board_y0 - half_step <= py <= self._board_y1 + half_step
        ):
            row_idx = int(round((px - self._board_x0) / self._step))
            col_idx = int(round((py - self._board_y0) / self._step))
            if 0 <= row_idx < 15 and 0 <= col_idx < 15:
                coord = f"{_VALID_COLS[col_idx]}{row_idx + 1}"
                if coord in self.reachable_coords:
                    return ("board", coord)
                return ("unreachable", coord)

        return None


class InteractiveSortingApp:
    """Single-thread main-loop Tkinter + MuJoCo 3D viewer interactive sorting console."""

    def __init__(
        self,
        seed: int = 42,
        enable_3d_viewer: bool = True,
        realtime_viewer: bool = True,
    ) -> None:
        if not SORTING_SCENE_XML.exists():
            build_all_assets()

        self._kin = ArmKinematics()
        self._reachable_coords = list_reachable_chessboard_coords(self._kin)
        self._selected_color: str = "red"
        self._selected_target: str | None = "H8"
        self._instant_click_mode: bool = False
        self._busy: bool = False
        self._closed: bool = False
        self._pump_counter: int = 0
        self._status_message: str = "正在初始化三维场景与视觉扫描..."

        # Build Tk root on the SAME main thread that owns OpenGL/MuJoCo contexts
        self._root = tk.Tk()
        self._root.title("RM65-6fb Multicolor Sorting Console")
        self._root.configure(bg="#1c2028")
        self._root.resizable(False, False)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close_request)

        self._board_renderer = BoardMapRenderer(
            width=520,
            height=620,
            reachable_coords=self._reachable_coords,
        )
        self._command_var = tk.StringVar(value="red:H8")
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        self._button_labels: dict[str, tk.Label] = {}

        self._build_layout()

        self._backend = MuJoCoArmBackend(
            xml_path=SORTING_SCENE_XML,
            enable_viewer=enable_3d_viewer,
            realtime_viewer=realtime_viewer,
            step_callback=self.pump_ui,
        )
        self.session = InteractiveSortingSession(
            self._backend,
            kinematics=self._kin,
            seed=seed,
            on_status=self._on_session_status,
        )

    def _make_img_button(
        self,
        parent: tk.Widget,
        key: str,
        command: Callable[[], None],
        width: int,
        height: int,
        text: str,
        bg_rgb: tuple[int, int, int],
        fg_rgb: tuple[int, int, int] = (242, 246, 252),
        border_rgb: tuple[int, int, int] | None = None,
    ) -> tk.Label:
        pil_img = _render_button_image(
            text, width, height, bg_rgb=bg_rgb, fg_rgb=fg_rgb, border_rgb=border_rgb
        )
        photo = ImageTk.PhotoImage(pil_img)
        self._photos[f"btn_{key}"] = photo
        lbl = tk.Label(parent, image=photo, bg="#1c2028", bd=0, cursor="hand2")
        lbl.bind("<Button-1>", lambda _e: command())
        self._button_labels[key] = lbl
        return lbl

    def _update_button_visual(
        self,
        key: str,
        text: str,
        width: int,
        height: int,
        bg_rgb: tuple[int, int, int],
        fg_rgb: tuple[int, int, int] = (242, 246, 252),
        border_rgb: tuple[int, int, int] | None = None,
    ) -> None:
        pil_img = _render_button_image(
            text, width, height, bg_rgb=bg_rgb, fg_rgb=fg_rgb, border_rgb=border_rgb
        )
        photo = ImageTk.PhotoImage(pil_img)
        self._photos[f"btn_{key}"] = photo
        self._button_labels[key].configure(image=photo)

    def _build_layout(self) -> None:
        main_frame = tk.Frame(self._root, bg="#1c2028", padx=10, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left column: interactive chessboard + 3 boxes canvas
        self._board_canvas = tk.Canvas(
            main_frame,
            width=520,
            height=620,
            bg="#1c2028",
            highlightthickness=1,
            highlightbackground="#384050",
        )
        self._board_canvas.grid(row=0, column=0, padx=(0, 12), sticky="n")
        self._board_canvas.bind("<Button-1>", self._on_board_click)
        self._board_canvas.bind("<Double-Button-1>", self._on_board_double_click)

        # Right column: live wrist camera preview + controls + command entry + status banner
        right = tk.Frame(main_frame, bg="#1c2028", width=440)
        right.grid(row=0, column=1, sticky="n")

        cam_hdr_img = _render_button_image(
            "腕部相机实时视觉识别画面", 440, 28, bg_rgb=(36, 42, 52), font_size=13, bold=True
        )
        self._photos["cam_hdr"] = ImageTk.PhotoImage(cam_hdr_img)
        tk.Label(right, image=self._photos["cam_hdr"], bg="#1c2028", bd=0).pack(pady=(0, 4))

        self._cam_label = tk.Label(right, bg="#12151a", bd=1, relief=tk.SOLID, width=440, height=330)
        self._cam_label.pack(pady=(0, 8))

        # Color selector row
        color_row = tk.Frame(right, bg="#1c2028")
        color_row.pack(fill=tk.X, pady=(0, 6))
        for idx, (color, text) in enumerate(
            (("red", "红色 Red"), ("yellow", "黄色 Yellow"), ("blue", "蓝色 Blue"))
        ):
            fg = (24, 24, 28) if color == "yellow" else (255, 255, 255)
            btn = self._make_img_button(
                color_row,
                f"color_{color}",
                lambda c=color: self._select_color(c),
                width=142,
                height=36,
                text=text,
                bg_rgb=_COLOR_RGB[color],
                fg_rgb=fg,
                border_rgb=(255, 240, 120) if color == self._selected_color else _COLOR_DARK_RGB[color],
            )
            btn.pack(side=tk.LEFT, padx=(0 if idx == 0 else 7, 0))

        # ASCII command entry row
        cmd_hdr_img = _render_button_image(
            "命令输入 (例: red:H8 | blue:D4,red:H8 | yellow:BOX)",
            440,
            24,
            bg_rgb=(28, 32, 40),
            fg_rgb=(176, 188, 206),
            font_size=12,
            bold=False,
        )
        self._photos["cmd_hdr"] = ImageTk.PhotoImage(cmd_hdr_img)
        tk.Label(right, image=self._photos["cmd_hdr"], bg="#1c2028", bd=0).pack(pady=(2, 2))

        cmd_row = tk.Frame(right, bg="#1c2028")
        cmd_row.pack(fill=tk.X, pady=(0, 6))
        self._entry = tk.Entry(
            cmd_row,
            textvariable=self._command_var,
            font=("Courier", 12),
            bg="#141820",
            fg="#f0f5fc",
            insertbackground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#455064",
            width=26,
        )
        self._entry.pack(side=tk.LEFT, ipady=6, padx=(0, 8), fill=tk.X, expand=True)
        self._entry.bind("<Return>", lambda _e: self._on_run_command())

        run_btn = self._make_img_button(
            cmd_row,
            "run",
            self._on_run_command,
            width=142,
            height=36,
            text="执行指令 (Run)",
            bg_rgb=(36, 134, 82),
            border_rgb=(80, 198, 132),
        )
        run_btn.pack(side=tk.LEFT)

        # Action button rows
        act_row1 = tk.Frame(right, bg="#1c2028")
        act_row1.pack(fill=tk.X, pady=(0, 6))
        self._make_img_button(
            act_row1,
            "to_box",
            self._on_selected_to_box,
            width=216,
            height=34,
            text="选中色抓回盒 (To Box)",
            bg_rgb=(54, 72, 102),
            border_rgb=(84, 108, 148),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._make_img_button(
            act_row1,
            "all_to_box",
            self._on_all_to_box,
            width=216,
            height=34,
            text="全部抓回盒 (All to Box)",
            bg_rgb=(54, 72, 102),
            border_rgb=(84, 108, 148),
        ).pack(side=tk.LEFT)

        act_row2 = tk.Frame(right, bg="#1c2028")
        act_row2.pack(fill=tk.X, pady=(0, 6))
        self._make_img_button(
            act_row2,
            "scan",
            self._on_rescan,
            width=216,
            height=34,
            text="重新视觉扫描 (Scan)",
            bg_rgb=(64, 70, 82),
            border_rgb=(98, 106, 122),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._make_img_button(
            act_row2,
            "reset",
            self._on_reset_boxes,
            width=216,
            height=34,
            text="随机重置三盒 (Reset)",
            bg_rgb=(112, 74, 48),
            border_rgb=(156, 104, 68),
        ).pack(side=tk.LEFT)

        toggle_row = tk.Frame(right, bg="#1c2028")
        toggle_row.pack(fill=tk.X, pady=(0, 8))
        self._make_img_button(
            toggle_row,
            "instant_toggle",
            self._on_toggle_instant_click,
            width=440,
            height=30,
            text="单击棋盘即执行: 关（双击立即执行）",
            bg_rgb=(44, 50, 62),
            border_rgb=(76, 86, 104),
        ).pack(side=tk.LEFT)

        # Pillow-rendered CJK status banner
        self._status_label = tk.Label(right, bg="#1c2028", bd=0)
        self._status_label.pack(fill=tk.X)

        self._refresh_color_buttons()
        self.refresh_views(self._status_message)

    def _refresh_color_buttons(self) -> None:
        for color, text in (
            ("red", "红色 Red"),
            ("yellow", "黄色 Yellow"),
            ("blue", "蓝色 Blue"),
        ):
            fg = (24, 24, 28) if color == "yellow" else (255, 255, 255)
            is_active = color == self._selected_color
            self._update_button_visual(
                f"color_{color}",
                text=f"● {text}" if is_active else text,
                width=142,
                height=36,
                bg_rgb=_COLOR_RGB[color],
                fg_rgb=fg,
                border_rgb=(255, 242, 120) if is_active else _COLOR_DARK_RGB[color],
            )

    def _on_session_status(self, message: str, scan: WorkspaceDetectionResult | None) -> None:
        self._status_message = message
        if not self._closed:
            self.refresh_views(message, scan=scan)

    def _render_status_banner(self, message: str, scan: WorkspaceDetectionResult | None) -> Image.Image:
        width, height = 440, 86
        img = Image.new("RGB", (width, height), (22, 26, 34))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            (1, 1, width - 2, height - 2), radius=6, fill=(22, 26, 34), outline=(58, 66, 82), width=1
        )
        font_main = load_cjk_font(13, bold=True)
        font_sub = load_cjk_font(11, bold=False)

        prefix = "[执行中] " if self._busy else "[就绪] "
        state_col = (255, 210, 90) if self._busy else (120, 224, 156)
        wrapped = _wrap_text(draw, prefix + message, font_main, width - 20)[:2]
        for idx, line in enumerate(wrapped):
            draw.text((10, 8 + idx * 19), line, font=font_main, fill=state_col if idx == 0 else (230, 236, 245))

        coords_parts: list[str] = []
        if scan is not None and scan.ok:
            for c in CYLINDER_COLORS:
                d = scan.detections.get(c)
                if d is None:
                    continue
                if d.zone == "box":
                    loc = f"B{d.box_index}"
                else:
                    loc = world_xy_to_nearest_chessboard_coord(d.xy_world) or "棋盘"
                coords_parts.append(f"{_COLOR_CN[c]}:{loc}({d.xy_world[0]:.3f},{d.xy_world[1]:.3f})")
        coord_line = "视觉坐标: " + ("  ".join(coords_parts) if coords_parts else "等待扫描")
        draw.text((10, height - 26), coord_line, font=font_sub, fill=(168, 182, 204))
        return img

    def refresh_views(
        self,
        message: str | None = None,
        scan: WorkspaceDetectionResult | None = None,
    ) -> None:
        if self._closed:
            return
        if message is not None:
            self._status_message = message
        cur_scan = (
            scan
            if scan is not None
            else (self.session.last_scan if hasattr(self, "session") else None)
        )

        # 1. Board map
        board_img = self._board_renderer.render(
            cur_scan,
            selected_color=self._selected_color,
            selected_target=self._selected_target,
        )
        board_photo = ImageTk.PhotoImage(board_img)
        self._photos["board"] = board_photo
        self._board_canvas.delete("all")
        self._board_canvas.create_image(0, 0, anchor=tk.NW, image=board_photo)

        # 2. Wrist camera preview
        if cur_scan is not None and cur_scan.annotated_bgr is not None:
            rgb = cv2.cvtColor(cur_scan.annotated_bgr, cv2.COLOR_BGR2RGB)
            cam_img = Image.fromarray(rgb).resize((440, 330), Image.Resampling.BILINEAR)
        else:
            cam_img = Image.new("RGB", (440, 330), (18, 22, 28))
            d = ImageDraw.Draw(cam_img)
            d.text((150, 152), "等待首次腕部相机扫描...", font=load_cjk_font(14), fill=(150, 160, 176))
        cam_photo = ImageTk.PhotoImage(cam_img)
        self._photos["cam"] = cam_photo
        self._cam_label.configure(image=cam_photo)

        # 3. Status banner
        status_img = self._render_status_banner(self._status_message, cur_scan)
        status_photo = ImageTk.PhotoImage(status_img)
        self._photos["status"] = status_photo
        self._status_label.configure(image=status_photo)

    def pump_ui(self) -> None:
        """Called inside MuJoCo stepping loop on the main thread to keep Tkinter responsive."""
        if self._closed:
            return
        self._pump_counter += 1
        if self._pump_counter % 16 != 0:
            return
        try:
            self._root.update_idletasks()
            self._root.update()
        except tk.TclError:
            self._closed = True

    def _run_guarded(self, fn: Callable[[], None]) -> None:
        if self._busy or self._closed:
            return
        self._busy = True
        try:
            fn()
        except Exception as exc:
            self._status_message = f"执行异常: {exc}"
        finally:
            self._busy = False
            if not self._closed:
                self.refresh_views(self._status_message)

    def _select_color(self, color: str) -> None:
        if self._busy or self._closed:
            return
        self._selected_color = color
        self._refresh_color_buttons()
        tgt = self._selected_target or "H8"
        self._command_var.set(f"{color}:{tgt}")
        self.refresh_views(f"已选中 {_COLOR_CN[color]}色 ({color})")

    def _on_board_click(self, event: tk.Event) -> None:
        if self._busy or self._closed:
            return
        hit = self._board_renderer.hit_test(int(event.x), int(event.y))
        if hit is None:
            return
        kind, val = hit
        if kind == "cylinder":
            self._select_color(val)
            return
        if kind == "unreachable":
            self.refresh_views(f"格点 {val} 超出垂直抓取臂展，请选择高亮可达格点")
            return
        self._selected_target = val
        spec = f"{self._selected_color}:{val}"
        self._command_var.set(spec)
        if self._instant_click_mode:
            self._run_guarded(lambda: self.session.execute_spec(spec))
        else:
            self.refresh_views(f"已选目标 {spec}（双击或点击执行指令）")

    def _on_board_double_click(self, event: tk.Event) -> None:
        if self._busy or self._closed:
            return
        hit = self._board_renderer.hit_test(int(event.x), int(event.y))
        if hit is None:
            return
        kind, val = hit
        if kind == "cylinder":
            self._select_color(val)
            return
        if kind == "unreachable":
            self.refresh_views(f"格点 {val} 超出垂直抓取臂展，请选择高亮可达格点")
            return
        self._selected_target = val
        spec = f"{self._selected_color}:{val}"
        self._command_var.set(spec)
        self._run_guarded(lambda: self.session.execute_spec(spec))

    def _on_run_command(self) -> None:
        spec = self._command_var.get().strip()
        self._run_guarded(lambda: self.session.execute_spec(spec))

    def _on_selected_to_box(self) -> None:
        spec = f"{self._selected_color}:BOX"
        self._command_var.set(spec)
        self._run_guarded(lambda: self.session.execute_spec(spec))

    def _on_all_to_box(self) -> None:
        self._run_guarded(lambda: self.session.return_all_to_boxes())

    def _on_rescan(self) -> None:
        self._run_guarded(lambda: self.session.scan_workspace())

    def _on_reset_boxes(self) -> None:
        self._run_guarded(lambda: self.session.reset_random_boxes())

    def _on_toggle_instant_click(self) -> None:
        if self._busy or self._closed:
            return
        self._instant_click_mode = not self._instant_click_mode
        label = (
            "单击棋盘即执行: 开（单击立即抓取）"
            if self._instant_click_mode
            else "单击棋盘即执行: 关（双击立即执行）"
        )
        bg = (36, 114, 92) if self._instant_click_mode else (44, 50, 62)
        bd = (72, 184, 148) if self._instant_click_mode else (76, 86, 104)
        self._update_button_visual("instant_toggle", label, 440, 30, bg_rgb=bg, border_rgb=bd)
        self.refresh_views(label)

    def _on_close_request(self) -> None:
        self._closed = True

    def run_forever(self) -> None:
        self._run_guarded(lambda: self.session.reset_random_boxes())
        try:
            while not self._closed:
                if self._backend._viewer is not None and not self._backend._viewer.is_running():
                    self._closed = True
                    break
                if self._backend._viewer is not None:
                    self._backend._viewer.sync()
                try:
                    self._root.update_idletasks()
                    self._root.update()
                except tk.TclError:
                    self._closed = True
                    break
                time.sleep(0.02)
        finally:
            self.close()

    def close(self) -> None:
        self._closed = True
        try:
            self._backend.close()
        except Exception:
            pass
        try:
            self._root.destroy()
        except Exception:
            pass
