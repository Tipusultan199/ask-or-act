"""Write episode videos (MP4) with a caption bar: instruction, robot action, questions and answers."""

from __future__ import annotations

import textwrap

import numpy as np

WHITE, GREY, BAR = (238, 238, 238), (150, 156, 166), (20, 22, 28)


class VideoRecorder:
    """Frames go in with ``add``; ``set_caption`` sets the text under the following frames.

    A caption line is a string, or a (string, (r, g, b)) pair for a coloured line. Lines that start
    with "Why:" are drawn in grey.
    """

    def __init__(self, path: str, fps: int = 20, font_size: int | None = None, max_lines: int = 8):
        self.path = path
        self.fps = fps
        self.font_size = font_size
        self.max_lines = max_lines
        self.cut_frames = 0  # frames whose caption did not fit in max_lines lines
        self.caption: list[tuple[str, tuple[int, int, int]]] = []
        self._writer = None
        self._font = None
        self._line_h = 16
        self._size: tuple[int, int] | None = None

    def set_caption(self, *lines) -> None:
        out = []
        for ln in lines:
            if not ln:
                continue
            text, color = ln if isinstance(ln, tuple) else (ln, GREY if ln.startswith("Why:") else WHITE)
            out.append((text, color))
        self.caption = out

    def _get_font(self, width: int):
        if self._font is None:
            from PIL import ImageFont

            size = self.font_size or max(12, width // 36)
            try:
                self._font = ImageFont.load_default(size=size)  # scalable font, Pillow >= 10.1
            except TypeError:
                self._font = ImageFont.load_default()
            self._line_h = size + 5
            sample = "the robot puts the cube on the tray ABC"
            try:
                self._char_w = self._font.getlength(sample) / len(sample)
            except AttributeError:  # very old Pillow
                self._char_w = 0.55 * size
        return self._font

    def _compose(self, frame: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        h, w = frame.shape[:2]
        font = self._get_font(w)
        bar_h = self.max_lines * self._line_h + 14
        canvas = Image.new("RGB", (w, h + bar_h), BAR)
        canvas.paste(Image.fromarray(frame.astype(np.uint8)), (0, 0))
        d = ImageDraw.Draw(canvas)
        chars = max(20, int((w - 20) / self._char_w))
        y, n = h + 8, 0
        for text, color in self.caption:
            for part in textwrap.wrap(text, chars) or [""]:
                if n >= self.max_lines:
                    self.cut_frames += 1
                    return np.asarray(canvas)
                d.text((10, y), part, fill=color, font=font)
                y += self._line_h
                n += 1
        return np.asarray(canvas)

    def add(self, frame: np.ndarray, repeat: int = 1) -> None:
        img = self._compose(frame)
        img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]  # H.264 needs even sizes
        if self._writer is None:
            import imageio_ffmpeg

            self._size = (img.shape[1], img.shape[0])
            self._writer = imageio_ffmpeg.write_frames(
                self.path, self._size, fps=self.fps, codec="libx264", pix_fmt_out="yuv420p", quality=7,
                macro_block_size=2,
            )
            self._writer.send(None)
        for _ in range(repeat):
            self._writer.send(np.ascontiguousarray(img))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
