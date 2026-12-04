"""Placement and rendering for the versioned FB2048 repair pilot."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import compose

fb = compose.fb
# Keep the longer cutting tools legible after an oblique projection.
FLAT_HEIGHT = {4: .86, 5: .85, 8: .70, 9: .90}
MIN_SHORT = {4: 12, 5: 12, 8: 16, 9: 12}


@lru_cache(maxsize=32)
def repaired_cutout(path, class_id, mode):
    if mode != 'flat' or class_id not in FLAT_HEIGHT:
        return compose.cutout(path, class_id, mode)
    rgba = compose.read_image(path, 'RGBA')
    rgba = rgba.crop(rgba.getchannel('A').getbbox())
    ys, xs = np.where(np.asarray(rgba.getchannel('A')) > 32)
    stride = max(1, len(xs) // 2048)
    points = np.stack([xs[::stride], ys[::stride]])
    if points.shape[1] > 2:
        _, axes = np.linalg.eigh(np.cov(points))
        dx, dy = axes[:, -1]
        angle = np.degrees(np.arctan2(dy, dx))
        rgba = rgba.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        rgba = rgba.crop(rgba.getchannel('A').getbbox())
    return fb.project_cutout_to_tabletop(rgba, FLAT_HEIGHT[class_id])


@lru_cache(maxsize=512)
def image_size(path):
    with Image.open(fb.repo_path(path)) as image:
        return image.size


def safe_surface(bg, config):
    width, height = image_size(bg['image_path'])
    if width != height:
        raise ValueError('Placement requires a square background')
    x1, y1, x2, y2 = (value * width for value in bg['support_xyxy'])
    span_x, span_y = x2 - x1, y2 - y1
    side = min(width, max(config['composition']['minimum_crop_side'],
                          round(max(span_x / .35, span_y / .12))))
    left = max(0, min(width - side, round((x1 + x2 - side) / 2)))
    top = max(0, min(height - side, round((y1 + y2) / 2 - side * .60)))
    ratio = 1024 / side
    support = [round(value * ratio) for value in (x1 - left, y1 - top, x2 - left, y2 - top)]
    x1, y1, x2, y2 = support
    if not (0 <= x1 < x2 <= 1024 and 0 <= y1 < y2 <= 1024):
        raise ValueError('Support cannot fit crop')
    inset_x = max(3, round((x2 - x1) * .10))
    inset_y = max(3, round((y2 - y1) * .13))
    safe = [x1 + inset_x, y1 + inset_y, x2 - inset_x, y2 - inset_y]
    return [left, top, left + side, top + side], support, safe


def geometry(bg, fg, config):
    class_id = fg['class_id']
    kind = bg['support_type']
    mode = 'seated' if class_id == 15 else 'upright' if class_id in compose.UPRIGHT else 'flat'
    if kind == 'bed_top' and class_id in {11, 12, 13, 15}:
        raise ValueError('This object requires a hard support')
    if kind == 'bed_top':
        mode = 'flat'
    crop, support, safe = safe_surface(bg, config)
    sx1, sy1, sx2, sy2 = safe
    width, depth = sx2 - sx1, sy2 - sy1
    if width < 18 or depth < 8:
        raise ValueError('Usable surface is too narrow after accounting for edges')

    cutout = repaired_cutout(fg['rgba_path'], class_id, mode)
    ppm = (support[2] - support[0]) / bg['support_width_m']
    target = compose.LENGTH_M[class_id] * ppm
    if mode == 'flat':
        scale = min(target / max(cutout.size), width / cutout.width, depth / cutout.height)
    else:
        footprint_depth = .22 if mode == 'seated' else .13
        reference_size = cutout.width if mode == 'seated' else cutout.height
        scale = min(target / reference_size, width / cutout.width,
                    depth / (footprint_depth * cutout.width), 245 / cutout.height)
    tw, th = round(cutout.width * scale), round(cutout.height * scale)
    min_long = max(config['composition']['minimum_long_side_px'], compose.MIN_LONG.get(class_id, 24))
    min_short = max(config['composition']['minimum_thin_side_px'], MIN_SHORT.get(class_id, 10))
    if max(tw, th) < min_long or min(tw, th) < min_short:
        raise ValueError('Cutout below the pilot readability floor')
    alpha = cutout.resize((tw, th), Image.Resampling.LANCZOS).getchannel('A')
    ink = alpha.point(lambda value: 255 if value >= 64 else 0)
    ink_box = ink.getbbox()
    if not ink_box:
        raise ValueError('Cutout has no readable alpha')
    ax1, ay1, ax2, ay2 = ink_box
    if max(ax2 - ax1, ay2 - ay1) < min_long or min(ax2 - ax1, ay2 - ay1) < min_short:
        raise ValueError('Visible mask below the pilot readability floor')

    x = (sx1 + sx2 - tw) // 2
    contact = None
    if mode == 'flat':
        y = (sy1 + sy2 - th) // 2
        if not (sx1 <= x and x + tw <= sx2 and sy1 <= y and y + th <= sy2):
            raise ValueError('Flat object leaves inset support')
    else:
        foot_depth = max(2, round(th * (.18 if mode == 'seated' else .08)))
        foot = ink.crop((0, max(0, ay2 - foot_depth), tw, ay2)).getbbox()
        footprint_left, footprint_right = foot[0], foot[2]
        contact_y = (sy1 + sy2) // 2
        y = contact_y - (ay2 - 1)
        radius_y = max(2, min(depth // 3, round(tw * .08)))
        contact = [x + footprint_left, contact_y - radius_y,
                   x + footprint_right, contact_y + radius_y]
        if not (sx1 <= contact[0] < contact[2] <= sx2 and sy1 <= contact[1] < contact[3] <= sy2):
            raise ValueError('Visible contact footprint leaves inset support')
    if not (0 <= x and x + tw <= 1024 and 0 <= y and y + th <= 1024):
        raise ValueError('Cutout would clip the image')
    return dict(crop=crop, support=support, safe_support=safe, mode=mode, x=x, y=y,
                width=tw, height=th, contact=contact)


def prepared_layers(bg, fg, config, placement):
    background = compose.read_image(bg['image_path'], 'RGB').crop(placement['crop'])
    background = background.resize((1024, 1024), Image.Resampling.LANCZOS)
    cutout = repaired_cutout(fg['rgba_path'], fg['class_id'], placement['mode'])
    cutout = cutout.resize((placement['width'], placement['height']), Image.Resampling.LANCZOS)
    # A weaker color match keeps pale or metallic tools distinct on light surfaces.
    strength = min(config['composition']['color_match_strength'], .09)
    cutout = fb.color_match_foreground(cutout, background, placement['x'], placement['y'], strength)
    return background, cutout


def local_contrast(background, cutout, placement):
    x, y = placement['x'], placement['y']
    area = background.crop((x, y, x + cutout.width, y + cutout.height))
    opacity = np.asarray(cutout.getchannel('A')) >= 128
    object_pixels = np.asarray(cutout.convert('RGB'), dtype=np.float32)[opacity]
    background_pixels = np.asarray(area, dtype=np.float32)[opacity]
    if not len(object_pixels):
        return 0.0
    return float(np.median(np.mean(np.abs(object_pixels - background_pixels), axis=1)))


def render(bg, fg, config, placement):
    background, cutout = prepared_layers(bg, fg, config, placement)
    x, y = placement['x'], placement['y']
    alpha = cutout.getchannel('A')
    shadow = Image.new('L', background.size, 0)
    if placement['contact'] is None:
        shadow.paste(alpha, (x, y + 2))
    else:
        ImageDraw.Draw(shadow).ellipse(placement['contact'], fill=255)
    shadow = shadow.filter(ImageFilter.GaussianBlur(2.2))
    support = placement['safe_support']
    opacity = config['composition']['shadow_opacity']
    surface_shadow = Image.new('L', background.size, 0)
    surface_shadow.paste(shadow.crop(support).point(lambda value: round(value * opacity)), support[:2])
    overlay = Image.new('RGBA', background.size)
    overlay.putalpha(surface_shadow)
    canvas = Image.alpha_composite(background.convert('RGBA'), overlay)
    canvas.alpha_composite(cutout, (x, y))
    mask = Image.new('L', background.size)
    mask.paste(alpha, (x, y))
    x1, y1, x2, y2 = mask.getbbox()
    label = f"{fg['class_id']} {(x1+x2)/2048:.8f} {(y1+y2)/2048:.8f} {(x2-x1)/1024:.8f} {(y2-y1)/1024:.8f}\n"
    return canvas.convert('RGB'), mask, label, (x1, y1, x2, y2)
