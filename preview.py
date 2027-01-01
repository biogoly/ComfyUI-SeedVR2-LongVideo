"""Sampled face-focus diagnostics. Only detached thumbnails receive overlays."""

from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


# Draw in RGB until the final OpenCV encode. Letter tags also distinguish the
# decisions without relying on colour, while leaving small faces unobscured.
_KEY = {
    "full": ("Full", (67, 227, 174)),
    "partial": ("Partial", (255, 199, 74)),
    "skip": ("Skipped", (255, 112, 133)),
    "limit": ("Not selected", (159, 180, 224)),
}
_INK = (14, 23, 35)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_KEEP = 8


def _overlay(original, decisions, frame_number, restored):
    image = original if restored is None else restored
    h, w = image.shape[:2]
    scale = min(1280 / w, 960 / h, max(1, 640 / max(h, w)))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    thumb = cv2.resize(image, (width, height), interpolation=interp)
    pixels = np.rint(thumb * 255).clip(0, 255).astype(np.uint8)
    sx, sy = width / original.shape[1], height / original.shape[0]
    counts = dict.fromkeys(_KEY, 0)
    for (cx, cy, bw, bh), label in decisions:
        x0, y0 = max(0, round((cx - bw / 2) * sx)), max(0, round((cy - bh / 2) * sy))
        x1 = min(width - 1, round((cx + bw / 2) * sx))
        y1 = min(height - 1, round((cy + bh / 2) * sy))
        if x1 <= x0 or y1 <= y0:
            continue
        counts[label] += 1
        name, colour = _KEY[label]
        cv2.rectangle(pixels, (x0, y0), (x1, y1), _INK, 4)
        cv2.rectangle(pixels, (x0, y0), (x1, y1), colour, 2)
        tx = min(x0, width - 19)
        ty = y0 - 19 if y0 >= 19 else y1 + 1
        if tx >= 0 and ty + 18 <= height:
            cv2.rectangle(pixels, (tx, ty), (tx + 18, ty + 17), colour, -1)
            cv2.putText(pixels, name[0], (tx + 4, ty + 14), _FONT, .49, _INK, 1, cv2.LINE_AA)

    # Scale the legend with the preview so it stays readable at node width.
    panel_width = max(640, width)
    ratio = panel_width / 640

    def point(x, y):
        return round(x * ratio), round(y * ratio)

    top = round(84 * ratio)
    panel = np.full((height + top, panel_width, 3), _INK, np.uint8)
    left = (panel_width - width) // 2
    panel[top:, left:left + width] = pixels
    cv2.putText(panel, "FACE FOCUS", point(18, 30), _FONT, .68 * ratio,
                (237, 244, 255), round(2 * ratio), cv2.LINE_AA)
    kind = "Source" if restored is None else "Restored"
    caption = f"{kind} frame {frame_number}"
    right = panel_width - round(18 * ratio) - cv2.getTextSize(caption, _FONT, .58 * ratio, round(ratio))[0][0]
    cv2.putText(panel, caption, (right, round(29 * ratio)), _FONT, .58 * ratio,
                (196, 211, 232), round(ratio), cv2.LINE_AA)
    for x, (label, (name, colour)) in zip((18, 146, 293, 447), _KEY.items()):
        cv2.rectangle(panel, point(x, 51), point(x + 13, 64), colour, -1)
        cv2.putText(panel, f"{name} {counts[label]}", point(x + 22, 64), _FONT, .54 * ratio,
                    (237, 244, 255), round(ratio), cv2.LINE_AA)
    return panel


class FocusPreview:
    """One current thumbnail and a short history of ComfyUI temporary images."""

    def __init__(self):
        self.frame_number = 0
        self._sample = None
        self._variety = -1
        self._recent = deque()

    def capture(self, original, decisions, restored=None):
        self.frame_number += 1
        # Prefer a frame showing more decision types. At most five thumbnail
        # copies per batch, even if the first frames have no face detections.
        variety = len({label for _, label in decisions})
        if variety > self._variety:
            self._sample = _overlay(original, decisions, self.frame_number, restored)
            self._variety = variety

    def flush(self):
        """Return ComfyUI UI image entries, never a frame for the video stream."""
        if self._sample is None:
            return []
        import folder_paths

        sample, self._sample = self._sample, None
        self._variety = -1
        try:
            # Only retire files this instance created. Never reuse URLs because
            # browsers can cache a thumbnail from a previous requeue.
            if len(self._recent) == _KEEP:
                self._recent[0].unlink(missing_ok=True)
                self._recent.popleft()
            directory = Path(folder_paths.get_temp_directory())
            directory.mkdir(exist_ok=True, parents=True)
            ok, png = cv2.imencode(".png", cv2.cvtColor(sample, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError("Could not encode preview PNG")
            # Python file I/O supports Unicode Windows paths and exclusive creation.
            with NamedTemporaryFile(dir=directory, prefix="SeedVR2_focus_", suffix=".png",
                                    delete=False) as f:
                path = Path(f.name)
                self._recent.append(path)
                f.write(png)
            return [{"filename": path.name, "subfolder": "", "type": "temp"}]
        except (OSError, cv2.error) as exc:
            print(f"[SeedVR2 Long Video] Focus preview unavailable: {exc}")
            return []
