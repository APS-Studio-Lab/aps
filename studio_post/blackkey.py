"""Cut a person out of a pure-black background (the presenter's Gemini clothing edits come back on black).

Only black that is connected to the frame edge is background, so dark glasses, a black T-shirt under a jacket
or a shadow inside the figure stay. The edge gets a soft matte from brightness in a thin band, so fine edges
(ears, fingers, fabric) keep their real anti-aliasing instead of a hard cut.
"""
from __future__ import annotations

import cv2
import numpy as np


def cutout(img: np.ndarray, hard: int = 7, band: int = 6) -> np.ndarray:
    """BGR on black -> BGRA."""
    mx = img.max(axis=2)
    cand = (mx < hard).astype(np.uint8)
    n, lab = cv2.connectedComponents(cand, connectivity=8)
    # seeds from the top and sides only: the figure runs off the bottom, and its own shadows touch that edge
    edge = np.unique(np.concatenate([lab[0], lab[:, 0], lab[:, -1]]))
    bg = np.isin(lab, edge[edge > 0])
    # small specks of black inside the background (noise) and holes in the figure
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    fg = (~bg).astype(np.uint8)
    # soft edge: inside a thin band around the boundary, alpha follows brightness
    near = cv2.dilate(bg.astype(np.uint8), np.ones((band * 2 + 1,) * 2, np.uint8)).astype(bool) & ~bg
    a = fg.astype(np.float32)
    ramp = np.clip((mx.astype(np.float32) - 4) / 40, 0, 1)
    a[near] = np.maximum(ramp[near], 0)
    a = cv2.erode(a, np.ones((3, 3), np.uint8), iterations=2)   # drop the dark 1-2 px rim left by the black
    a = cv2.GaussianBlur(a, (3, 3), 0)
    a[bg] = 0
    # un-premultiply the dark fringe so the edge does not carry a black halo onto a bright scene
    rgb = img.astype(np.float32)
    k = (a > 0.02) & (a < 0.98)
    rgb[k] = np.clip(rgb[k] / np.maximum(a[k][:, None], 0.35), 0, 255)
    out = np.dstack([rgb.astype(np.uint8), (a * 255).astype(np.uint8)])
    return out
