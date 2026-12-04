"""Version 2 placement checks on observed, inset support surfaces."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import compose, repair_compose as pilot

fb = compose.fb


@lru_cache(maxsize=256)
def cutout(path, class_id, mode):
    return pilot.repaired_cutout(path, class_id, mode)


@lru_cache(maxsize=1024)
def projected_alpha(path, class_id, mode, width, height):
    rgba = cutout(path, class_id, mode)
    rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
    return rgba.getchannel('A')


def chassis_footprint(alpha):
    mask = np.asarray(alpha) >= 64
    height = mask.shape[0]
    ys, xs = np.nonzero(mask & (np.arange(height)[:, None] >= .53 * height))
    if not len(xs):
        raise ValueError('Seated cutout has no supported chassis outline')
    bottom = np.full(mask.shape[1], -1, dtype=int)
    np.maximum.at(bottom, xs, ys)
    lower = [(int(x), int(bottom[x])) for x in np.flatnonzero(bottom >= 0)]
    depth = max(3, round(height * .13))
    upper = [(x, y - depth) for x, y in reversed(lower)]
    return lower + upper


def geometry(bg, fg, config):
    cid = fg['class_id']
    kind = bg['support_type']
    if kind == 'bed_top' and cid in {11, 12, 13, 15}:
        raise ValueError('The object requires hard support')
    mode = 'seated' if cid == 15 else 'upright' if cid in compose.UPRIGHT and kind != 'bed_top' else 'flat'
    crop, support, safe = pilot.safe_surface(bg, config)
    sx1, sy1, sx2, sy2 = safe
    width, depth = sx2 - sx1, sy2 - sy1
    if width < 18 or depth < 4:
        raise ValueError('Insufficient inset support')
    fg_image = cutout(fg['rgba_path'], cid, mode)
    ppm = (support[2] - support[0]) / bg['support_width_m']
    target = compose.LENGTH_M[cid] * ppm
    if mode == 'flat':
        scale = min(target / max(fg_image.size), width / fg_image.width, depth / fg_image.height)
    else:
        reference = fg_image.width if mode == 'seated' else fg_image.height
        plane = .48 if mode == 'seated' else .13
        scale = min(target / reference, width / fg_image.width, depth / (plane * fg_image.width),
                    245 / fg_image.height)
    tw, th = round(fg_image.width * scale), round(fg_image.height * scale)
    min_long = max(config['composition']['minimum_long_side_px'], compose.MIN_LONG.get(cid, 24))
    min_short = max(config['composition']['minimum_thin_side_px'], pilot.MIN_SHORT.get(cid, 10))
    if max(tw, th) < min_long or min(tw, th) < min_short:
        raise ValueError('Projected dimensions are below class readability limits')
    alpha = projected_alpha(fg['rgba_path'], cid, mode, tw, th)
    opaque = alpha.point(lambda value: 255 if value >= 64 else 0)
    box = opaque.getbbox()
    if not box:
        raise ValueError('Transformed cutout lacks visible pixels')
    l, t, r, b = box
    arms = (r - l, b - t)
    if max(arms) < min_long or min(arms) < min_short:
        raise ValueError('Visible mask falls below class readability limits')

    x = (sx1 + sx2 - tw) // 2
    footprint = None
    if mode == 'seated':
        outline = chassis_footprint(alpha)
        low, high = min(y for _, y in outline), max(y for _, y in outline)
        if high - low > depth - 2:
            raise ValueError('Chassis outline cannot fit the inset support')
        y = (sy1 + sy2 - low - high) // 2
        footprint = [[x + px, y + py] for px, py in outline]
    elif mode == 'upright':
        last_rows = opaque.crop((0, max(0, b - max(2, round(th * .08))), tw, b))
        first_x, _, last_x, _ = last_rows.getbbox()
        contact_y = (sy1 + sy2) // 2
        y = contact_y - (b - 1)
        radius = max(1, min((depth - 1) // 3, round(tw * .08)))
        footprint = [[x + first_x, contact_y - radius], [x + last_x, contact_y + radius]]
    else:
        y = (sy1 + sy2 - th) // 2
    if not (0 <= x and x + tw <= 1024 and 0 <= y and y + th <= 1024):
        raise ValueError('Cutout leaves the cropped image')
    points = footprint or [[x, y], [x + tw, y + th]]
    if any(not (sx1 <= px <= sx2 and sy1 <= py <= sy2) for px, py in points):
        raise ValueError('Cutout support or contact footprint leaves the inset surface')
    return dict(crop=crop, support=support, safe_support=safe, mode=mode, x=x, y=y,
                width=tw, height=th, footprint=footprint)


@lru_cache(maxsize=32)
def background_image(path):
    return compose.read_image(path, 'RGB')


def estimate_contrast(bg, fg, g):
    original = background_image(bg['image_path'])
    l, t, r, b = g['crop']
    sx, sy = (r - l) / 1024, (b - t) / 1024
    x, y, w, h = (g[key] for key in ('x', 'y', 'width', 'height'))
    region = (l + x * sx, t + y * sy, l + (x + w) * sx, t + (y + h) * sy)
    patch = original.transform((w, h), Image.Transform.EXTENT, region, Image.Resampling.BILINEAR)
    subject = cutout(fg['rgba_path'], fg['class_id'], g['mode']).resize((w, h), Image.Resampling.LANCZOS)
    return pilot.local_contrast(patch, subject, {'x': 0, 'y': 0})


def render(bg, fg, config, g):
    w, h = g['width'], g['height']
    x, y = g['x'], g['y']
    background = background_image(bg['image_path']).crop(g['crop']).resize((1024, 1024), Image.Resampling.LANCZOS)
    fg_image = cutout(fg['rgba_path'], fg['class_id'], g['mode']).resize((w, h), Image.Resampling.LANCZOS)
    fg_image = fb.color_match_foreground(fg_image, background, x, y,
                                        min(.09, config['composition']['color_match_strength']))
    alpha = fg_image.getchannel('A')
    shadow = Image.new('L', background.size)
    draw = ImageDraw.Draw(shadow)
    if g['mode'] == 'flat':
        shadow.paste(alpha, (x, y + 2))
    elif g['mode'] == 'seated':
        draw.polygon([tuple(point) for point in g['footprint']], fill=255)
    else:
        draw.ellipse([tuple(point) for point in g['footprint']], fill=255)
    shadow = shadow.filter(ImageFilter.GaussianBlur(2.4))
    clip = g['safe_support']
    in_surface = Image.new('L', background.size)
    opacity = max(.22, config['composition']['shadow_opacity']) if g['mode'] == 'seated' else config['composition']['shadow_opacity']
    in_surface.paste(shadow.crop(clip).point(lambda value: round(value * opacity)), clip[:2])
    overlay = Image.new('RGBA', background.size)
    overlay.putalpha(in_surface)
    canvas = Image.alpha_composite(background.convert('RGBA'), overlay)
    canvas.alpha_composite(fg_image, (x, y))
    mask = Image.new('L', background.size)
    mask.paste(alpha, (x, y))
    x1, y1, x2, y2 = mask.getbbox()
    label = f"{fg['class_id']} {(x1+x2)/2048:.8f} {(y1+y2)/2048:.8f} {(x2-x1)/1024:.8f} {(y2-y1)/1024:.8f}\n"
    return canvas.convert('RGB'), mask, label, [x1, y1, x2, y2]
