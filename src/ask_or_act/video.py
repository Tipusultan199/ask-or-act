"""Write episode videos (MP4) with a caption bar: instruction, robot action, questions and answers."""

from __future__ import annotations

import textwrap

import numpy as np


class VideoRecorder:
    def __init__(self, path: str, fps: int = 20, caption_height: int = 96):
        self.path = path
        self.fps = fps
        self.caption_height = caption_height
        self.caption: list[str] = []
        self._writer = None
        self._size: tuple[int, int] | None = None

    def set_caption(self, *lines: str) -> None:
        self.caption = [ln for ln in lines if ln]

    def _compose(self, frame: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        h, w = frame.shape[:2]
        canvas = Image.new("RGB", (w, h + self.caption_height), (20, 22, 28))
        canvas.paste(Image.fromarray(frame.astype(np.uint8)), (0, 0))
        d = ImageDraw.Draw(canvas)
        y = h + 6
        width_chars = max(20, w // 7)
        for line in self.caption:
            for part in textwrap.wrap(line, width_chars)[:2]:
                d.text((8, y), part, fill=(235, 235, 235))
                y += 14
                if y > h + self.caption_height - 14:
                    return np.asarray(canvas)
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
