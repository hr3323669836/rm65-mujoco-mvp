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
    GOMOKU_SCENE_XML,
    SORTING_WORKMAT_CENTER_XY,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_OUTER_SIZE,
    WORK_MODES,
)
from rm65_mvp.gomoku_pipeline import (
    InteractiveGomokuSession,
    list_reachable_gomoku_coords,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import GomokuWorkspaceDetectionResult, WorkspaceDetectionResult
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
        # Fixed top single-stone dispenser above Col A / Row 8,
        # Row 1..15 (+X) left-to-right, Col A..O (-Y) top-to-bottom, B0|B1|B2 flush below Col O
        self._board_size = 368.0
        self._board_x0 = 84.0
        self._board_y0 = 90.0
        self._board_x1 = self._board_x0 + self._board_size
        self._board_y1 = self._board_y0 + self._board_size
        self._step = self._board_size / 14.0

        # Supply box strip aligned with 300 mm board span (X in [0.140, 0.440] m)
        self._box_side = self._board_size / 3.0
        self._box_y0 = self._board_y1 + 14.0
        self._box_y1 = self._box_y0 + self._box_side * 0.68

        self._font_title = load_cjk_font(15, bold=True)
        self._font_label = load_cjk_font(12, bold=True)
        self._font_small = load_cjk_font(11, bold=False)

        self._last_token_centers: dict[str, tuple[float, float]] = {}

    def _dispenser_rect(self) -> tuple[float, float, float, float]:
        cx = 0.5 * (self._board_x0 + self._board_x1)
        return (cx - 46.0, 34.0, cx + 46.0, 62.0)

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
        scan: WorkspaceDetectionResult | GomokuWorkspaceDetectionResult | None,
        selected_color: str = "red",
        selected_target: str | None = None,
        work_mode: str = "sorting",
    ) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (28, 32, 40))
        draw = ImageDraw.Draw(img)

        is_gomoku = work_mode == "gomoku" or isinstance(scan, GomokuWorkspaceDetectionResult)

        # Header
        title_text = (
            "五子棋模式（电磁铁）— 15×15 棋盘与顶部单颗取子器"
            if is_gomoku
            else "积木分拣模式（平行夹爪）— 15×15 棋盘与三联放置盒"
        )
        draw.text(
            (20, 8),
            title_text,
            font=self._font_title,
            fill=(140, 224, 245) if is_gomoku else (235, 240, 248),
        )

        # Fixed top single-stone dispenser slot flush above chessboard center
        dx0, dy0, dx1, dy1 = self._dispenser_rect()
        disp_outline = (110, 220, 245) if is_gomoku else (120, 132, 148)
        draw.rounded_rectangle(
            (dx0, dy0, dx1, dy1),
            radius=4,
            fill=(86, 112, 132),
            outline=disp_outline,
            width=2,
        )
        draw.text((dx0 + 6, dy0 + 6), "取子器", font=self._font_small, fill=(230, 240, 248))
        if is_gomoku and isinstance(scan, GomokuWorkspaceDetectionResult) and scan.dispenser_stone is not None:
            sc_x = dx1 - 20.0
            sc_y = 0.5 * (dy0 + dy1)
            fill_col = (22, 24, 30) if scan.dispenser_stone.color == "black" else (246, 248, 252)
            out_col = (190, 210, 230) if scan.dispenser_stone.color == "black" else (70, 80, 95)
            draw.ellipse((sc_x - 10, sc_y - 10, sc_x + 10, sc_y + 10), fill=fill_col, outline=out_col, width=2)

        # Wood workmat border around chessboard
        pad = 12.0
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
                (gx - (rb[2] - rb[0]) * 0.5, self._board_y0 - 25),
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
                (self._board_x0 - 26 - (cb[2] - cb[0]) * 0.5, gy - (cb[3] - cb[1]) * 0.5 - 2),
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
            is_sel_box = (not is_gomoku) and (selected_target == f"B{b_idx}")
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
                (x0 + 8, y1 - 20),
                f"B{b_idx} (100×100)",
                font=self._font_small,
                fill=(216, 222, 232),
            )

        # Target crosshair highlight on selected chessboard intersection
        if selected_target and selected_target not in ("BOX", "B0", "B1", "B2", "DISPENSER"):
            tok = selected_target.strip().upper()
            if len(tok) >= 2 and tok[0] in _VALID_COLS and tok[1:].isdigit():
                row_n = int(tok[1:])
                if 1 <= row_n <= 15:
                    tx, ty = self._coord_to_px(_VALID_COLS.index(tok[0]), row_n - 1)
                    rr = 12
                    draw.ellipse((tx - rr, ty - rr, tx + rr, ty + rr), outline=(255, 235, 90), width=3)
                    draw.line((tx - 16, ty, tx + 16, ty), fill=(255, 235, 90), width=2)
                    draw.line((tx, ty - 16, tx, ty + 16), fill=(255, 235, 90), width=2)

        # Live detected objects
        self._last_token_centers.clear()
        if is_gomoku:
            if isinstance(scan, GomokuWorkspaceDetectionResult) and scan.ok:
                for st in scan.board_stones:
                    px, py = self._world_to_px(st.xy_world, "board")
                    r_st = 11.0
                    fill_col = (22, 24, 30) if st.color == "black" else (246, 248, 252)
                    out_col = (180, 196, 214) if st.color == "black" else (65, 72, 85)
                    draw.ellipse(
                        (px - r_st, py - r_st, px + r_st, py + r_st),
                        fill=fill_col,
                        outline=out_col,
                        width=2,
                    )
        elif scan is not None and scan.ok and isinstance(scan, WorkspaceDetectionResult):
            for color in CYLINDER_COLORS:
                det = scan.detections.get(color)
                if det is None:
                    continue
                px, py = self._world_to_px(det.xy_world, det.zone)
                self._last_token_centers[color] = (px, py)
                r_tok = 13.0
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
        legend = (
            "五子棋模式: 单击格点填指令 | 双击格点立即吸子落盘 | 顶部取子器自动补子 | 灰×=死区"
            if is_gomoku
            else "单击圆柱选颜色 | 单击格点/盒填指令 | 双击格点/盒立即抓取 | 灰×=臂展死区"
        )
        draw.text(
            (20, self.height - 28),
            legend,
            font=self._font_small,
            fill=(172, 182, 198),
        )
        return img

    def hit_test(self, px: int, py: int) -> tuple[str, str] | None:
        """Map canvas click (px, py) to ('cylinder', color) | ('dispenser', 'DISPENSER') | ('board', coord) | ('unreachable', coord) | ('box', 'B0..B2')."""
        # 1. Check detected cylinder tokens first for easy color selection
        best_tok: tuple[float, str] | None = None
        for color, (tx, ty) in self._last_token_centers.items():
            d = float(np.hypot(px - tx, py - ty))
            if d <= 18.0 and (best_tok is None or d < best_tok[0]):
                best_tok = (d, color)
        if best_tok is not None:
            return ("cylinder", best_tok[1])

        # 2. Check fixed top single-stone dispenser
        dx0, dy0, dx1, dy1 = self._dispenser_rect()
        if dx0 <= px <= dx1 and dy0 <= py <= dy1:
            return ("dispenser", "DISPENSER")

        # 3. Check supply boxes B0..B2
        for b_idx in range(3):
            x0, y0, x1, y1 = self._box_rect(b_idx)
            if x0 <= px <= x1 and y0 <= py <= y1:
                return ("box", f"B{b_idx}")

        # 4. Check 15x15 chessboard intersections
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
    """Single-thread main-loop Tkinter + MuJoCo 3D viewer dual-tool interactive console."""

    def __init__(
        self,
        seed: int = 42,
        enable_3d_viewer: bool = True,
        realtime_viewer: bool = True,
        initial_mode: str = "sorting",
    ) -> None:
        norm_mode = initial_mode.strip().lower()
        if norm_mode not in WORK_MODES:
            raise ValueError(f"Unsupported initial_mode {initial_mode!r}; expected one of {WORK_MODES}")

        if not GOMOKU_SCENE_XML.exists():
            build_all_assets()

        self._work_mode: str = norm_mode
        self._kin_gripper = ArmKinematics(tool_mode="gripper")
        self._kin_magnet = ArmKinematics(tool_mode="electromagnet")
        self._reachable_sorting = list_reachable_chessboard_coords(self._kin_gripper)
        self._reachable_gomoku = list_reachable_gomoku_coords(self._kin_magnet)
        self._selected_color: str = "red"
        self._selected_stone_color: str = "black"
        self._selected_target: str | None = "H8"
        self._instant_click_mode: bool = False
        self._busy: bool = False
        self._closed: bool = False
        self._pump_counter: int = 0
        self._status_message: str = "正在初始化三维场景与视觉扫描..."

        # Build Tk root on the SAME main thread that owns OpenGL/MuJoCo contexts
        self._root = tk.Tk()
        self._root.title("RM65-6fb Dual-Mode Console (Sorting & Gomoku)")
        self._root.configure(bg="#1c2028")
        self._root.resizable(False, False)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close_request)

        init_reach = (
            self._reachable_sorting if self._work_mode == "sorting" else self._reachable_gomoku
        )
        self._board_renderer = BoardMapRenderer(
            width=520,
            height=620,
            reachable_coords=init_reach,
        )
        self._command_var = tk.StringVar(
            value="red:H8" if self._work_mode == "sorting" else "H8"
        )
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        self._button_labels: dict[str, tk.Label] = {}

        self._build_layout()

        init_tool = "gripper" if self._work_mode == "sorting" else "electromagnet"
        self._backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=enable_3d_viewer,
            realtime_viewer=realtime_viewer,
            step_callback=self.pump_ui,
            initial_tool_mode=init_tool,
            dispenser_color=self._selected_stone_color,
        )
        self.sorting_session = InteractiveSortingSession(
            self._backend,
            kinematics=self._kin_gripper,
            seed=seed,
            on_status=self._on_session_status,
        )
        self.session = self.sorting_session  # backward-compatible alias
        self.gomoku_session = InteractiveGomokuSession(
            self._backend,
            kinematics=self._kin_magnet,
            on_status=self._on_gomoku_status,
        )
        self._apply_mode_ui()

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

        # Right column: manual tool swap bar + live wrist camera + mode-specific controls + status banner
        right = tk.Frame(main_frame, bg="#1c2028", width=440)
        right.grid(row=0, column=1, sticky="n")

        self._make_img_button(
            right,
            "tool_swap",
            self._on_switch_tool_clicked,
            width=440,
            height=34,
            text="手动更换末端: 平行夹爪(分拣) ⇄ 电磁铁(五子棋)",
            bg_rgb=(56, 76, 112),
            border_rgb=(110, 178, 232),
        ).pack(pady=(0, 6))

        cam_hdr_img = _render_button_image(
            "腕部相机实时视觉识别画面", 440, 26, bg_rgb=(36, 42, 52), font_size=13, bold=True
        )
        self._photos["cam_hdr"] = ImageTk.PhotoImage(cam_hdr_img)
        tk.Label(right, image=self._photos["cam_hdr"], bg="#1c2028", bd=0).pack(pady=(0, 4))

        self._cam_label = tk.Label(right, bg="#12151a", bd=1, relief=tk.SOLID, width=440, height=300)
        self._cam_label.pack(pady=(0, 6))

        # Dynamic mode-specific control container (packed exclusively per active mode)
        self._mode_controls_holder = tk.Frame(right, bg="#1c2028")
        self._mode_controls_holder.pack(fill=tk.X)

        # --- Sorting mode controls ---
        self._sorting_controls_frame = tk.Frame(self._mode_controls_holder, bg="#1c2028")
        color_row = tk.Frame(self._sorting_controls_frame, bg="#1c2028")
        color_row.pack(fill=tk.X, pady=(0, 5))
        for idx, (color, text) in enumerate(
            (("red", "红色 Red"), ("yellow", "黄色 Yellow"), ("blue", "蓝色 Blue"))
        ):
            fg = (24, 24, 28) if color == "yellow" else (255, 255, 255)
            btn = self._make_img_button(
                color_row,
                f"color_{color}",
                lambda c=color: self._select_color(c),
                width=142,
                height=34,
                text=text,
                bg_rgb=_COLOR_RGB[color],
                fg_rgb=fg,
                border_rgb=(255, 240, 120) if color == self._selected_color else _COLOR_DARK_RGB[color],
            )
            btn.pack(side=tk.LEFT, padx=(0 if idx == 0 else 7, 0))

        act_row1 = tk.Frame(self._sorting_controls_frame, bg="#1c2028")
        act_row1.pack(fill=tk.X, pady=(0, 5))
        self._make_img_button(
            act_row1,
            "to_box",
            self._on_selected_to_box,
            width=216,
            height=32,
            text="选中色抓回盒 (To Box)",
            bg_rgb=(54, 72, 102),
            border_rgb=(84, 108, 148),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._make_img_button(
            act_row1,
            "all_to_box",
            self._on_all_to_box,
            width=216,
            height=32,
            text="全部抓回盒 (All to Box)",
            bg_rgb=(54, 72, 102),
            border_rgb=(84, 108, 148),
        ).pack(side=tk.LEFT)

        # --- Gomoku mode controls ---
        self._gomoku_controls_frame = tk.Frame(self._mode_controls_holder, bg="#1c2028")
        stone_row = tk.Frame(self._gomoku_controls_frame, bg="#1c2028")
        stone_row.pack(fill=tk.X, pady=(0, 5))
        self._make_img_button(
            stone_row,
            "stone_black",
            lambda: self._on_set_dispenser_color("black"),
            width=216,
            height=34,
            text="● 供给黑子 (Black)",
            bg_rgb=(36, 40, 48),
            fg_rgb=(245, 248, 252),
            border_rgb=(255, 240, 120),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._make_img_button(
            stone_row,
            "stone_white",
            lambda: self._on_set_dispenser_color("white"),
            width=216,
            height=34,
            text="供给白子 (White)",
            bg_rgb=(218, 224, 232),
            fg_rgb=(28, 32, 38),
            border_rgb=(140, 150, 165),
        ).pack(side=tk.LEFT)

        g_info_img = _render_button_image(
            "电磁铁模式：点击棋盘或输入坐标如 H8,I9,G7（取子器自动补子）",
            440,
            28,
            bg_rgb=(34, 52, 66),
            fg_rgb=(176, 228, 244),
            font_size=12,
            bold=False,
        )
        self._photos["g_info"] = ImageTk.PhotoImage(g_info_img)
        tk.Label(self._gomoku_controls_frame, image=self._photos["g_info"], bg="#1c2028", bd=0).pack(pady=(0, 5))

        # Shared command entry row
        cmd_hdr_img = _render_button_image(
            "命令输入 (分拣: red:H8,blue:BOX | 五子棋: H8,H9,I8)",
            440,
            22,
            bg_rgb=(28, 32, 40),
            fg_rgb=(176, 188, 206),
            font_size=12,
            bold=False,
        )
        self._photos["cmd_hdr"] = ImageTk.PhotoImage(cmd_hdr_img)
        tk.Label(right, image=self._photos["cmd_hdr"], bg="#1c2028", bd=0).pack(pady=(2, 2))

        cmd_row = tk.Frame(right, bg="#1c2028")
        cmd_row.pack(fill=tk.X, pady=(0, 5))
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
            height=34,
            text="执行指令 (Run)",
            bg_rgb=(36, 134, 82),
            border_rgb=(80, 198, 132),
        )
        run_btn.pack(side=tk.LEFT)

        act_row2 = tk.Frame(right, bg="#1c2028")
        act_row2.pack(fill=tk.X, pady=(0, 5))
        self._make_img_button(
            act_row2,
            "scan",
            self._on_rescan,
            width=216,
            height=32,
            text="重新视觉扫描 (Scan)",
            bg_rgb=(64, 70, 82),
            border_rgb=(98, 106, 122),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._make_img_button(
            act_row2,
            "reset",
            self._on_reset_workspace,
            width=216,
            height=32,
            text="随机重置三盒 (Reset)",
            bg_rgb=(112, 74, 48),
            border_rgb=(156, 104, 68),
        ).pack(side=tk.LEFT)

        toggle_row = tk.Frame(right, bg="#1c2028")
        toggle_row.pack(fill=tk.X, pady=(0, 6))
        self._make_img_button(
            toggle_row,
            "instant_toggle",
            self._on_toggle_instant_click,
            width=440,
            height=28,
            text="单击棋盘即执行: 关（双击立即执行）",
            bg_rgb=(44, 50, 62),
            border_rgb=(76, 86, 104),
        ).pack(side=tk.LEFT)

        # Pillow-rendered CJK status banner
        self._status_label = tk.Label(right, bg="#1c2028", bd=0)
        self._status_label.pack(fill=tk.X)

        self._refresh_color_buttons()
        self._apply_mode_ui()
        self.refresh_views(self._status_message)

    def _apply_mode_ui(self) -> None:
        is_gomoku = self._work_mode == "gomoku"
        self._sorting_controls_frame.pack_forget()
        self._gomoku_controls_frame.pack_forget()
        if is_gomoku:
            self._gomoku_controls_frame.pack(fill=tk.X)
            self._board_renderer.reachable_coords = set(self._reachable_gomoku)
            self._update_button_visual(
                "tool_swap",
                "当前: 电磁铁(五子棋) | 点击手动换装为平行夹爪",
                440,
                34,
                bg_rgb=(32, 104, 128),
                border_rgb=(90, 214, 240),
            )
            self._update_button_visual(
                "reset",
                "清空棋盘重置 (Reset)",
                216,
                32,
                bg_rgb=(112, 74, 48),
                border_rgb=(156, 104, 68),
            )
        else:
            self._sorting_controls_frame.pack(fill=tk.X)
            self._board_renderer.reachable_coords = set(self._reachable_sorting)
            self._update_button_visual(
                "tool_swap",
                "当前: 平行夹爪(分拣) | 点击手动换装为电磁铁",
                440,
                34,
                bg_rgb=(56, 76, 112),
                border_rgb=(110, 178, 232),
            )
            self._update_button_visual(
                "reset",
                "随机重置三盒 (Reset)",
                216,
                32,
                bg_rgb=(112, 74, 48),
                border_rgb=(156, 104, 68),
            )
        self._refresh_stone_buttons()

    def _refresh_stone_buttons(self) -> None:
        b_active = self._selected_stone_color == "black"
        self._update_button_visual(
            "stone_black",
            "● 供给黑子 (Black)" if b_active else "供给黑子 (Black)",
            216,
            34,
            bg_rgb=(36, 40, 48),
            fg_rgb=(245, 248, 252),
            border_rgb=(255, 240, 120) if b_active else (90, 98, 112),
        )
        w_active = self._selected_stone_color == "white"
        self._update_button_visual(
            "stone_white",
            "● 供给白子 (White)" if w_active else "供给白子 (White)",
            216,
            34,
            bg_rgb=(218, 224, 232),
            fg_rgb=(28, 32, 38),
            border_rgb=(255, 240, 120) if w_active else (140, 150, 165),
        )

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
                height=34,
                bg_rgb=_COLOR_RGB[color],
                fg_rgb=fg,
                border_rgb=(255, 242, 120) if is_active else _COLOR_DARK_RGB[color],
            )

    def _on_session_status(self, message: str, scan: WorkspaceDetectionResult | None) -> None:
        self._status_message = message
        if not self._closed:
            self.refresh_views(message, scan=scan)

    def _on_gomoku_status(self, message: str, scan: GomokuWorkspaceDetectionResult | None) -> None:
        self._status_message = message
        if not self._closed:
            self.refresh_views(message, scan=scan)

    def _render_status_banner(
        self,
        message: str,
        scan: WorkspaceDetectionResult | GomokuWorkspaceDetectionResult | None,
    ) -> Image.Image:
        width, height = 440, 82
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
            draw.text((10, 8 + idx * 18), line, font=font_main, fill=state_col if idx == 0 else (230, 236, 245))

        if self._work_mode == "gomoku" and isinstance(scan, GomokuWorkspaceDetectionResult) and scan.ok:
            disp_txt = (
                f"{'黑' if scan.dispenser_stone.color == 'black' else '白'}子"
                if scan.dispenser_stone is not None
                else "空"
            )
            coords_line = f"五子棋视觉: 取子器={disp_txt} | 盘面已落子={len(scan.board_stones)} 颗"
        else:
            coords_parts: list[str] = []
            if isinstance(scan, WorkspaceDetectionResult) and scan.ok:
                for c in CYLINDER_COLORS:
                    d = scan.detections.get(c)
                    if d is None:
                        continue
                    if d.zone == "box":
                        loc = f"B{d.box_index}"
                    else:
                        loc = world_xy_to_nearest_chessboard_coord(d.xy_world) or "棋盘"
                    coords_parts.append(f"{_COLOR_CN[c]}:{loc}({d.xy_world[0]:.3f},{d.xy_world[1]:.3f})")
            coords_line = "视觉坐标: " + ("  ".join(coords_parts) if coords_parts else "等待扫描")
        draw.text((10, height - 24), coords_line, font=font_sub, fill=(168, 182, 204))
        return img

    def refresh_views(
        self,
        message: str | None = None,
        scan: WorkspaceDetectionResult | GomokuWorkspaceDetectionResult | None = None,
    ) -> None:
        if self._closed:
            return
        if message is not None:
            self._status_message = message
        if scan is not None:
            cur_scan = scan
        elif self._work_mode == "gomoku" and hasattr(self, "gomoku_session"):
            cur_scan = self.gomoku_session.last_scan
        elif hasattr(self, "sorting_session"):
            cur_scan = self.sorting_session.last_scan
        else:
            cur_scan = None

        # 1. Board map
        board_img = self._board_renderer.render(
            cur_scan,
            selected_color=self._selected_color,
            selected_target=self._selected_target,
            work_mode=self._work_mode,
        )
        board_photo = ImageTk.PhotoImage(board_img)
        self._photos["board"] = board_photo
        self._board_canvas.delete("all")
        self._board_canvas.create_image(0, 0, anchor=tk.NW, image=board_photo)

        # 2. Wrist camera preview
        if cur_scan is not None and cur_scan.annotated_bgr is not None:
            rgb = cv2.cvtColor(cur_scan.annotated_bgr, cv2.COLOR_BGR2RGB)
            cam_img = Image.fromarray(rgb).resize((440, 300), Image.Resampling.BILINEAR)
        else:
            cam_img = Image.new("RGB", (440, 300), (18, 22, 28))
            d = ImageDraw.Draw(cam_img)
            d.text((140, 140), "等待首次腕部相机扫描...", font=load_cjk_font(14), fill=(150, 160, 176))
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

    def switch_mode(self, target_mode: str | None = None) -> None:
        new_mode = (
            ("gomoku" if self._work_mode == "sorting" else "sorting")
            if target_mode is None
            else target_mode.strip().lower()
        )
        if new_mode not in WORK_MODES:
            raise ValueError(f"Unsupported mode {new_mode!r}")
        if new_mode == self._work_mode:
            return
        new_tool = "gripper" if new_mode == "sorting" else "electromagnet"
        self._status_message = f"正在退回安全换刀位并手动换装为{'平行夹爪' if new_tool == 'gripper' else '电磁铁'}..."
        self.refresh_views(self._status_message)
        self._backend.switch_tool(new_tool, park_first=True)
        self._work_mode = new_mode
        if new_mode == "gomoku":
            self._command_var.set("H8")
            self._backend.set_dispenser_color(self._selected_stone_color, refresh_now=True)
            self._apply_mode_ui()
            self.gomoku_session.scan_workspace()
        else:
            self._command_var.set(f"{self._selected_color}:{self._selected_target or 'H8'}")
            self._apply_mode_ui()
            self.sorting_session.scan_workspace()

    def _on_switch_tool_clicked(self) -> None:
        self._run_guarded(lambda: self.switch_mode())

    def _on_set_dispenser_color(self, color: str) -> None:
        if self._busy or self._closed or self._work_mode != "gomoku":
            return
        self._selected_stone_color = color
        self._refresh_stone_buttons()
        self._run_guarded(lambda: self.gomoku_session.set_dispenser_color(color))

    def _select_color(self, color: str) -> None:
        if self._busy or self._closed or self._work_mode != "sorting":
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
        if kind == "dispenser":
            if self._work_mode == "gomoku":
                nxt = "white" if self._selected_stone_color == "black" else "black"
                self._on_set_dispenser_color(nxt)
            return
        if kind == "cylinder":
            self._select_color(val)
            return
        if kind == "unreachable":
            self.refresh_views(f"格点 {val} 超出垂直抓取臂展，请选择高亮可达格点")
            return
        if self._work_mode == "gomoku":
            if kind != "board":
                return
            self._selected_target = val
            self._command_var.set(val)
            if self._instant_click_mode:
                self._run_guarded(lambda: self.gomoku_session.execute_moves(val))
            else:
                self.refresh_views(f"已选落子格点 {val}（双击或点击执行指令）")
        else:
            self._selected_target = val
            spec = f"{self._selected_color}:{val}"
            self._command_var.set(spec)
            if self._instant_click_mode:
                self._run_guarded(lambda: self.sorting_session.execute_spec(spec))
            else:
                self.refresh_views(f"已选目标 {spec}（双击或点击执行指令）")

    def _on_board_double_click(self, event: tk.Event) -> None:
        if self._busy or self._closed:
            return
        hit = self._board_renderer.hit_test(int(event.x), int(event.y))
        if hit is None:
            return
        kind, val = hit
        if kind == "dispenser":
            return
        if kind == "cylinder":
            self._select_color(val)
            return
        if kind == "unreachable":
            self.refresh_views(f"格点 {val} 超出垂直抓取臂展，请选择高亮可达格点")
            return
        if self._work_mode == "gomoku":
            if kind != "board":
                return
            self._selected_target = val
            self._command_var.set(val)
            self._run_guarded(lambda: self.gomoku_session.execute_moves(val))
        else:
            self._selected_target = val
            spec = f"{self._selected_color}:{val}"
            self._command_var.set(spec)
            self._run_guarded(lambda: self.sorting_session.execute_spec(spec))

    def _on_run_command(self) -> None:
        spec = self._command_var.get().strip()
        if self._work_mode == "gomoku":
            self._run_guarded(lambda: self.gomoku_session.execute_moves(spec))
        else:
            self._run_guarded(lambda: self.sorting_session.execute_spec(spec))

    def _on_selected_to_box(self) -> None:
        if self._work_mode != "sorting":
            return
        spec = f"{self._selected_color}:BOX"
        self._command_var.set(spec)
        self._run_guarded(lambda: self.sorting_session.execute_spec(spec))

    def _on_all_to_box(self) -> None:
        if self._work_mode != "sorting":
            return
        self._run_guarded(lambda: self.sorting_session.return_all_to_boxes())

    def _on_rescan(self) -> None:
        if self._work_mode == "gomoku":
            self._run_guarded(lambda: self.gomoku_session.scan_workspace())
        else:
            self._run_guarded(lambda: self.sorting_session.scan_workspace())

    def _on_reset_workspace(self) -> None:
        if self._work_mode == "gomoku":
            self._run_guarded(
                lambda: self.gomoku_session.reset_board(dispenser_color=self._selected_stone_color)
            )
        else:
            self._run_guarded(lambda: self.sorting_session.reset_random_boxes())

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
        self._update_button_visual("instant_toggle", label, 440, 28, bg_rgb=bg, border_rgb=bd)
        self.refresh_views(label)

    def _on_close_request(self) -> None:
        self._closed = True

    def run_forever(self) -> None:
        if self._work_mode == "gomoku":
            self._run_guarded(
                lambda: self.gomoku_session.reset_board(dispenser_color=self._selected_stone_color)
            )
        else:
            self._run_guarded(lambda: self.sorting_session.reset_random_boxes())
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
