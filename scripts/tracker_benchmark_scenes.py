"""Deterministic stress scenes with known target geometry, not real-flight data.

Boxes cover the target's full rectangle during partial occlusion, clipped at the
image boundary; None denotes full occlusion or a fully out-of-frame target.
The initial boxes are supplied ground truth, never outputs from Gemma.
"""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 448, 252


@dataclass
class Sequence:
    name: str
    frames: list
    boxes: list
    metadata: dict


def _paste(canvas, patch, x, y):
    x, y = int(round(x)), int(round(y))
    ph, pw = patch.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(WIDTH, x+pw), min(HEIGHT, y+ph)
    if left < right and top < bottom:
        canvas[top:bottom, left:right] = patch[top-y:bottom-y, left-x:right-x]
    return _box(x, y, pw, ph)


def _box(x, y, width, height):
    left, top = max(0, x), max(0, y)
    right, bottom = min(WIDTH, x+width), min(HEIGHT, y+height)
    if left >= right or top >= bottom:
        return None
    return left/WIDTH, top/HEIGHT, right/WIDTH, bottom/HEIGHT


def make_sequences(seed=42, frame_count=60):
    if frame_count < 12:
        raise ValueError("Use at least 12 frames per controlled sequence")
    rng = np.random.default_rng(seed)
    backdrop = rng.integers(12, 30, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    patch = rng.integers(30, 235, (80, 96, 3), dtype=np.uint8)
    facade = np.full((200, 280, 3), (55, 90, 150), dtype=np.uint8)
    tree = rng.integers(25, 180, (130, 160, 3), dtype=np.uint8)
    tree[:, :, 1] = rng.integers(80, 230, (130, 160), dtype=np.uint8)
    common = dict(synthetic=True, seed=seed, image_size_px=[WIDTH, HEIGHT],
                  initialization="ground_truth_box", semantics_evaluated=False,
                  box_convention="full_target_rectangle_during_partial_occlusion_clipped_at_image_edges")
    sequences = []

    def add(name, render, description):
        frames, boxes = [], []
        for i in range(frame_count):
            image, target = render(i/(frame_count-1))
            frames.append(Image.fromarray(image))
            boxes.append(target)
        sequences.append(Sequence(name, frames, boxes, dict(common, description=description)))

    def translation(t):
        canvas = backdrop.copy()
        return canvas, _paste(canvas, patch, 70+180*t, 80+6*math.sin(2*math.pi*t))

    def camera_pan(t):
        dx = round(100*t)
        canvas = np.roll(backdrop, -dx, axis=1).copy()
        return canvas, _paste(canvas, patch, 250-dx, 80)

    def scale(t):
        width, height = round(96*(1+0.5*t)), round(80*(1+0.5*t))
        sized = np.asarray(Image.fromarray(patch).resize((width, height), Image.Resampling.BILINEAR))
        canvas = backdrop.copy()
        return canvas, _paste(canvas, sized, 224-width/2, 126-height/2)

    def partial(t):
        canvas = backdrop.copy()
        box = _paste(canvas, patch, 100+100*t, 80)
        if 0.3 <= t <= 0.65:
            x = round(100+100*t)
            canvas[75:165, x+30:x+68] = (90, 95, 100)
        return canvas, box

    def full(t):
        canvas = backdrop.copy()
        box = _paste(canvas, patch, 100+100*t, 80)
        if 0.3 <= t <= 0.5:
            x = round(100+100*t)
            canvas[65:175, x-12:x+108] = (90, 95, 100)
            box = None
        return canvas, box

    def edge(t):
        x = round(35-150*math.sin(math.pi*t))
        canvas = backdrop.copy()
        return canvas, _paste(canvas, patch, x, 80)

    def foreground(t):
        canvas = backdrop.copy()
        box = _paste(canvas, facade, 80, 30)
        _paste(canvas, tree, 110+48*t, 60)
        return canvas, box

    def distractor(t):
        canvas = backdrop.copy()
        other = patch[:, :, ::-1].copy()
        _paste(canvas, other, 310-90*t, 80)
        box = _paste(canvas, patch, 70+110*t, 80)
        return canvas, box

    def lighting(t):
        canvas = backdrop.copy()
        box = _paste(canvas, patch, 100+100*t, 80)
        return np.clip(canvas.astype(np.float32)*(1+0.3*math.sin(2*math.pi*t)), 0, 255).astype(np.uint8), box

    add("translation", translation, "Textured target translates across a stationary textured background.")
    add("camera_pan", camera_pan, "Whole scene pans horizontally, including the target.")
    add("scale_change", scale, "Target grows gradually by 50 percent around its fixed center.")
    add("partial_occlusion", partial, "A stripe temporarily occludes part of the moving target; full target extent is scored.")
    add("full_occlusion_reappear", full, "Moving target is fully hidden for part of the sequence, then reappears.")
    add("edge_exit_reenter", edge, "Target partly exits the image, disappears, then returns; boxes are clipped.")
    add("foreground_texture_drift", foreground, "Stationary broad low-texture destination with independently moving textured foreground inside its box.")
    add("lookalike_distractor", distractor, "Moving target shares a pattern with a differently colored nearby distractor.")
    add("lighting_change", lighting, "Moving textured target under smoothly varying illumination.")
    return sequences


def make_photo_sequences(frame_count=60):
    """Known affine motion of repository photos; these are not real videos.

    Initial regions are manually chosen. Their subsequent geometry follows the
    known image transform, not an object detector or a VLA prediction.
    """
    if frame_count < 12:
        raise ValueError("Use at least 12 frames per controlled sequence")
    root = Path(__file__).resolve().parents[1]
    cases = [
        ("photo_car_pan", "test_image_1.jpeg", (150/674, 155/383, 266/674, 208/383), -60, 6, 1.0),
        ("photo_facade_zoom", "test_image_2.png", (0.62, 0.10, 0.88, 0.50), -15, 8, 1.2),
    ]
    sequences = []
    for name, filename, initial, dx, dy, final_scale in cases:
        with Image.open(root/filename) as source:
            base = source.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        frames, boxes = [], []
        for i in range(frame_count):
            t = i/(frame_count-1)
            scale = 1+(final_scale-1)*t
            xshift, yshift = dx*t, dy*t
            cx, cy = WIDTH/2, HEIGHT/2
            inverse = (1/scale, 0, cx-(cx+xshift)/scale,
                       0, 1/scale, cy-(cy+yshift)/scale)
            frames.append(base.transform((WIDTH, HEIGHT), Image.Transform.AFFINE, inverse,
                                         Image.Resampling.BILINEAR, fillcolor=(20, 20, 20)))
            left = scale*(initial[0]*WIDTH-cx)+cx+xshift
            top = scale*(initial[1]*HEIGHT-cy)+cy+yshift
            boxes.append(_box(left, top, (initial[2]-initial[0])*WIDTH*scale,
                              (initial[3]-initial[1])*HEIGHT*scale))
        sequences.append(Sequence(name, frames, boxes,
                                  dict(synthetic=True, kind="photo_affine_control", image=filename,
                                       initialization="manually_chosen_box", semantics_evaluated=False,
                                       image_size_px=[WIDTH, HEIGHT],
                                       box_convention="affine_transform_of_initial_region_clipped_at_image_edges",
                                       description="Controlled affine motion of a real still image; no real camera/video dynamics.")))
    return sequences
