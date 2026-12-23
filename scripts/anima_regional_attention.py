"""Anima Regional Attention v0.6.

One canvas, one forward pass. Inside every Anima DiT cross-attention, the
positive (COND) rows attend to a different text context per image position:

    out = g * Attn(q, global_ctx) + sum_i r_i * Attn(q, region_ctx_i)

where r_i comes from the region rectangle (feathered), its strength, and the
base ratio; g = 1 - sum_i r_i. Negative/uncond rows are untouched.

v0.2 adds regional LoRA: a <lora:name:weight> tag written inside a region
block is NOT loaded globally. Its low-rank deltas are added only to the image
tokens inside that region (self-attn, cross-attn q/out, MLP), and its
cross-attn k/v deltas only to that region's own text context. AdaLN
modulation weights are per-timestep, not per-position, and are skipped.

Syntax (in the positive prompt):

    <rgn RW=0@0.5 RH=0@1 S=1 Z=0> <lora:name:0.8> region prompt </rgn>

RW/RH are horizontal/vertical ranges in 0..1 (default 0@1), S is strength
(default 1), Z is the layer order (default 0; where regions overlap, a higher
Z takes its share first and lower Z regions get only what is left), M is a
mask colour painted on the UI canvas (A=red, B=blue, C=green, D=yellow, E=cyan, F=magenta, or
1..6); the region then follows that painted shape (multiplied with RW/RH
when they are also given). The blocks are removed from the global prompt. Because the tag
has no ':' right after the name, Forge's extra-network parser ignores it.
"""

import glob
import os
import re
import threading

import torch

try:
    import gradio as gr
    from modules import scripts
except Exception:  # pragma: no cover - allows offline unit tests
    gr = None
    scripts = None

PREFIX = '[Regional Attn]'
# Mask colours: M=A / M=1 is red, B blue, C green, D yellow, E cyan, F magenta
# (matched by nearest hue, so a roughly similar picker colour also works).
MASK_COLORS = [('A', '#FF3030', 0.0), ('B', '#3060FF', 228.0), ('C', '#30D040', 120.0), ('D', '#FFD020', 50.0),
               ('E', '#20D8E8', 185.0), ('F', '#D040FF', 290.0)]
MASK_SLOTS = len(MASK_COLORS)
MASK_NAMES_KO = {'A': '빨강', 'B': '파랑', 'C': '초록', 'D': '노랑', 'E': '하늘', 'F': '보라'}
VERSION = '0.6'

_BLOCK_RE = re.compile(r'<rgn(\s[^<>]*)?>(.*?)</rgn\s*>', re.IGNORECASE | re.DOTALL)
_STRAY_TAG_RE = re.compile(r'</?rgn\b[^<>]*>', re.IGNORECASE)
_RANGE_RE = re.compile(r'^\s*(-?[\d.]+)\s*@\s*(-?[\d.]+)\s*$')
_EXTRA_NET_RE = re.compile(r'<(\w+):([^>]+)>')
_LORA_TAG_RE = re.compile(r'<(?:lora|lyco):([^>]+)>', re.IGNORECASE)

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_range(value, default=(0.0, 1.0)):
    m = _RANGE_RE.match(str(value or ''))
    if not m:
        return default
    a, b = float(m.group(1)), float(m.group(2))
    a, b = max(0.0, min(1.0, a)), max(0.0, min(1.0, b))
    if b < a:
        a, b = b, a
    return (a, b)


def _parse_lora_args(args):
    """'name:0.8' / 'name:0.8:0.5' / 'name' -> (name, unet_weight)."""
    parts = [x.strip() for x in str(args).split(':')]
    name = parts[0]
    weight = 1.0
    for part in parts[1:]:
        try:
            weight = float(part)
            break
        except ValueError:
            continue
    return name, weight


def extract_block_loras(prompt):
    """Remove <lora:...> tags that sit inside <rgn> blocks.

    Returns (rewritten prompt, [[(name, weight), ...] per block in order]).
    Tags outside blocks are left for Forge to load globally as usual.
    """
    per_block = []

    def _take(match):
        found = []

        def _lora(m):
            found.append(_parse_lora_args(m.group(1)))
            return ' '

        inner = _LORA_TAG_RE.sub(_lora, match.group(2) or '')
        per_block.append(found)
        return f'<rgn{match.group(1) or ""}>{inner}</rgn>'

    return _BLOCK_RE.sub(_take, str(prompt or '')), per_block


def _parse_mask_slot(value):
    """'A'..'D' or '1'..'4' -> 1..4; anything else -> 0 (no mask)."""
    v = str(value or '').strip().upper()
    for i, (letter, _, _) in enumerate(MASK_COLORS):
        if v == letter:
            return i + 1
    try:
        n = int(float(v))
    except ValueError:
        return 0
    return n if 1 <= n <= MASK_SLOTS else 0


def parse_regions(prompt):
    """Return (prompt_without_blocks, [region dict, ...])."""
    regions = []

    def _take(match):
        args = (match.group(1) or '').strip()
        text = (match.group(2) or '').strip()
        text = re.sub(r'^[\s,]+|[\s,]+$', '', re.sub(r'\s*,\s*(,\s*)+', ', ', text))
        opts = {}
        for part in args.replace(':', ' ').split():
            if '=' in part:
                k, v = part.split('=', 1)
                opts[k.strip().upper()] = v.strip()
        try:
            strength = float(opts.get('S', 1.0))
        except ValueError:
            strength = 1.0
        try:
            z = float(opts.get('Z', 0.0))
        except ValueError:
            z = 0.0
        mask_slot = _parse_mask_slot(opts.get('M'))
        regions.append({
            'x': _parse_range(opts.get('RW')),
            'y': _parse_range(opts.get('RH')),
            'strength': strength,
            'z': z,
            'm': mask_slot,
            'mask': None,
            'text': text,
            'loras': [],
        })
        return ' '

    stripped = _BLOCK_RE.sub(_take, str(prompt or ''))
    stripped = _STRAY_TAG_RE.sub(' ', stripped)
    # Tidy separators left behind by removed blocks.
    stripped = re.sub(r'\s*,\s*(,\s*)+', ', ', stripped)
    stripped = re.sub(r'[ \t]+', ' ', stripped).strip().strip(',').strip()
    return stripped, regions


def _valid_region(r):
    return (r['text'] or r['loras']) and r['x'][1] > r['x'][0] and r['y'][1] > r['y'][0]


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------


def _axis_profile(n, lo, hi, feather, device):
    c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    if feather <= 0:
        return ((c >= lo) & (c < hi)).float() if hi < 1.0 else (c >= lo).float()
    left = torch.ones_like(c) if lo <= 0.0 else ((c - lo) / feather + 0.5).clamp(0, 1)
    right = torch.ones_like(c) if hi >= 1.0 else ((hi - c) / feather + 0.5).clamp(0, 1)
    return left * right


def masks_from_canvas(background, foreground, min_saturation=0.25, max_hue_gap=45.0):
    """Canvas (numpy) -> {slot: float mask [h, w]} split by brush colour.

    Brush strokes (foreground) are used when present; the background image
    is only a guide. Without strokes, an uploaded colour mask image is read
    the same way (grey/white/black pixels belong to no region).
    """
    import numpy as np
    fg = foreground if isinstance(foreground, np.ndarray) else None
    if fg is not None and fg.ndim == 3 and fg.shape[2] == 4 and fg[..., 3].max() > 0:
        rgb = fg[..., :3].astype(np.float32) / 255.0
        weight = fg[..., 3].astype(np.float32) / 255.0
    else:
        bg = background if isinstance(background, np.ndarray) else None
        if bg is None or bg.ndim != 3 or bg.size == 0:
            return {}
        rgb = bg[..., :3].astype(np.float32) / 255.0
        weight = bg[..., 3].astype(np.float32) / 255.0 if bg.shape[2] == 4 else np.ones(rgb.shape[:2], np.float32)
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b)) % 360.0
    valid = (sat >= min_saturation) & (weight > 0)
    gaps = []
    for _, _, h in MASK_COLORS:
        d = np.abs(hue - h)
        gaps.append(np.minimum(d, 360.0 - d))
    gaps = np.stack(gaps)
    nearest = gaps.argmin(0)
    valid &= gaps.min(0) <= max_hue_gap
    out = {}
    for i in range(MASK_SLOTS):
        m = np.where(valid & (nearest == i), weight, 0.0).astype(np.float32)
        if m.max() > 0:
            out[i + 1] = torch.from_numpy(m)
    return out


def encode_mask_info(masks, long_side=128):
    """{slot: mask [h, w]} -> compact infotext string 'WxH|wxh|base64(zlib(labels))'."""
    import base64
    import zlib
    if not masks:
        return None
    h, w = next(iter(masks.values())).shape
    scale = long_side / float(max(h, w))
    h2, w2 = max(1, round(h * scale)), max(1, round(w * scale))
    stack = torch.zeros(MASK_SLOTS + 1, h2, w2)
    stack[0] = 0.5  # "no region" wins unless a colour covers at least half a cell
    for slot, m in masks.items():
        stack[slot] = torch.nn.functional.interpolate(m.float()[None, None], size=(h2, w2), mode='area')[0, 0]
    labels = stack.argmax(0).to(torch.uint8).numpy().tobytes()
    data = base64.b64encode(zlib.compress(labels, 9)).decode('ascii')
    return f'{w}x{h}|{w2}x{h2}|{data}'


def decode_mask_info(text):
    """Infotext string -> (canvas RGB background, RGBA foreground strokes) as numpy, or None."""
    import base64
    import zlib
    import numpy as np
    try:
        size, small, data = str(text).strip().strip('"').split('|')
        w, h = (int(v) for v in size.split('x'))
        w2, h2 = (int(v) for v in small.split('x'))
        labels = np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype=np.uint8).reshape(h2, w2)
    except Exception:
        return None
    ys = (np.arange(h) * h2 // h).clip(0, h2 - 1)
    xs = (np.arange(w) * w2 // w).clip(0, w2 - 1)
    full = labels[ys][:, xs]
    fg = np.zeros((h, w, 4), np.uint8)
    for i, (_, color, _) in enumerate(MASK_COLORS):
        sel = full == i + 1
        fg[sel, :3] = [int(color[k:k + 2], 16) for k in (1, 3, 5)]
        fg[sel, 3] = 255
    bg = np.full((h, w, 3), 255, np.uint8)
    return bg, fg


# ---------------------------------------------------------------------------
# Auto mask (face detection + person segmentation, ADetailer's YOLO models)
# ---------------------------------------------------------------------------

# Models are tried in order. An entry is (file name, HF repo, file in that repo).
# The file is looked for in this extension's models/ folder (the anime models
# ship there, see models/LICENSES.md), then models/adetailer, then the local
# HF cache; nothing is ever downloaded.
# Anime head detection also finds people seen from behind or with hidden faces;
# ADetailer's face models are the fallback.
AUTO_FACE_MODELS = (
    ('anime_head_detect_v2.0_s_yv11.pt', 'deepghs/anime_head_detection', 'head_detect_v2.0_s_yv11/model.pt'),
    ('anime_head_detect_v2.0_n_yv11.pt', 'deepghs/anime_head_detection', 'head_detect_v2.0_n_yv11/model.pt'),
) + tuple((n, 'Bingsu/adetailer', n) for n in ('face_yolov8s.pt', 'face_yolov8n.pt', 'face_yolov8m.pt', 'face_yolov9c.pt'))
# The anime character model cuts overlapping characters apart far better than
# ADetailer's COCO person models, which are the fallback.
AUTO_PERSON_MODELS = (
    ('anime_yolov8m_seg_akitop_v3.pt', 'AkitoP/Anime-yolov8-seg', 'ver3 - 简单+增强+coco2017.pt'),
) + tuple((n, 'Bingsu/adetailer', n) for n in ('person_yolov8s-seg.pt', 'person_yolov8m-seg.pt', 'person_yolov8n-seg.pt'))
# Whole-body boxes per person; they show which way someone lying down points.
AUTO_BODY_MODELS = (
    ('anime_person_detect_v1.1_s.pt', 'deepghs/anime_person_detection', 'person_detect_v1.1_s/model.pt'),
)
AUTO_BODY_FILL = 0.45  # body box less covered than this by the cutout gets an ellipse
AUTO_BOX_ROOM = 0.12  # paint may reach this share of a body box past its edges
# Promptable segmenter: cuts each person out of a tangled group. Optional.
AUTO_SAM_MODELS = (
    ('sam2.1_t.pt', None, None),
)
AUTO_SPINE = 1.5  # face sizes from a face toward its body
AUTO_GROW = 0.07  # room around people, share of the long side
AUTO_SMOOTH = 0.1  # blur size that rounds regions into blobs, share of the long side
AUTO_MIN_FACE = 0.4  # faces smaller than this share of the biggest are background people
AUTO_BACK_CONF = 0.5  # faceless person cutout this sure counts as someone seen from behind
AUTO_OWN_CONF = 0.6  # person cutout this sure, holding one face, is that person's body
_yolo_cache = {}


# Models fetched on the first auto mask, into this extension's models/ folder:
# file name -> (url pinned to a revision, sha256). Sources and licenses are in
# models/LICENSES.md.
AUTO_DOWNLOADS = {
    'anime_head_detect_v2.0_s_yv11.pt': (
        'https://huggingface.co/deepghs/anime_head_detection/resolve/06604feee81983792a57c21081e539c0ae229833/'
        'head_detect_v2.0_s_yv11/model.pt',
        '36696b547e37aac796f6cd3e473daefe5a314089d34f57dbd62b0629611bdab2'),
    'anime_yolov8m_seg_akitop_v3.pt': (
        'https://huggingface.co/AkitoP/Anime-yolov8-seg/resolve/6d60a6527c45570956e4219ae4b6f1419bce7cd5/'
        'ver3%20-%20%E7%AE%80%E5%8D%95%2B%E5%A2%9E%E5%BC%BA%2Bcoco2017.pt',
        '6d5b8d1bf8224dacbf13a75407afa1ed17a65f9c0d9baeefa4d00e733c4ec13c'),
    'anime_person_detect_v1.1_s.pt': (
        'https://huggingface.co/deepghs/anime_person_detection/resolve/e39c744c22432ad01f91dd254fe2b02c8d878b8c/'
        'person_detect_v1.1_s/model.pt',
        '6f0608454774dd1c6e245f1045007884da69731395013f73bdaa610dedd3477d'),
    'sam2.1_t.pt': (
        'https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt',
        '3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3'),
}


def _models_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')


def missing_auto_models():
    """Names in AUTO_DOWNLOADS not found anywhere find_yolo_model looks."""
    groups = (AUTO_FACE_MODELS, AUTO_PERSON_MODELS, AUTO_BODY_MODELS, AUTO_SAM_MODELS)
    return [g[0][0] for g in groups if g[0][0] in AUTO_DOWNLOADS and find_yolo_model(g[:1]) is None]


def download_auto_models(names):
    """Fetch `names` into models/, checking each file's sha256. Returns failed names."""
    import hashlib
    import urllib.request
    os.makedirs(_models_dir(), exist_ok=True)
    failed = []
    for name in names:
        url, digest = AUTO_DOWNLOADS[name]
        path = os.path.join(_models_dir(), name)
        part = path + '.part'
        try:
            sha = hashlib.sha256()
            req = urllib.request.Request(url, headers={'User-Agent': 'anima-regional-attention'})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    sha.update(chunk)
                    out.write(chunk)
            if sha.hexdigest() != digest:
                raise ValueError('sha256 mismatch')
            os.replace(part, path)
            print(f'{PREFIX} downloaded {name}')
        except Exception as e:
            print(f'{PREFIX} could not download {name}: {type(e).__name__}: {e}')
            failed.append(name)
            try:
                os.remove(part)
            except OSError:
                pass
    return failed


def _adetailer_dirs():
    # This extension's own models come first, then ADetailer's folder.
    dirs = [_models_dir()]
    try:
        from modules import paths
        dirs.append(os.path.join(paths.models_path, 'adetailer'))
    except Exception:
        pass
    dirs.append(os.path.join('models', 'adetailer'))
    return dirs


def find_yolo_model(models):
    """First model of `models` found in models/ folders or the local HF cache (never downloads)."""
    for name, repo, repo_file in models:
        for d in _adetailer_dirs():
            path = os.path.join(d, name)
            if os.path.isfile(path):
                return path
        if repo is None:
            continue
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo, repo_file, local_files_only=True)
        except Exception:
            continue
    return None


def _sam(path):
    model = _yolo_cache.get(path)
    if model is None:
        _yolo_offline()
        from ultralytics import SAM
        model = _yolo_cache[path] = SAM(path)
    return model


def _yolo_offline():
    # Never let ultralytics pip-install packages from inside the WebUI.
    os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
    import ultralytics.utils
    import ultralytics.utils.checks
    ultralytics.utils.AUTOINSTALL = False
    ultralytics.utils.checks.AUTOINSTALL = False


def sam_bodies(rgb, faces, bodies):
    """Face index -> bool [H, W] body mask cut by SAM, for the plausible ones.

    Each person is prompted with their head (positive), the other heads
    (negative) and their body box, or a box hanging down from the head.
    SAM separates tangled people far better than distance from heads, but
    on anime art it also bleeds into the background or swallows a
    neighbour, so a mask is kept only when it looks like one body.
    """
    import cv2
    import numpy as np
    path = find_yolo_model(AUTO_SAM_MODELS)
    if path is None or not faces:
        return {}
    H, W = rgb.shape[:2]
    centers = [[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in faces]
    prompts, points, labels = [], [], []
    for i, b in enumerate(faces):
        s = max(b[2] - b[0], b[3] - b[1])
        box = bodies.get(i) or [b[0] - 1.2 * s, b[1] - 0.3 * s, b[2] + 1.2 * s, b[3] + 3.5 * s]
        box = [max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])]
        prompts.append(box)
        points.append([centers[i]] + [c for k, c in enumerate(centers) if k != i])
        labels.append([1] + [0] * (len(faces) - 1))
    # One person per call: prompting everyone at once returns mostly hair.
    model, bgr = _sam(path), np.ascontiguousarray(rgb[..., ::-1])
    masks = []
    for box, pts, lab in zip(prompts, points, labels):
        res = model(bgr, bboxes=[box], points=[pts], labels=[lab], verbose=False)[0]
        masks.append(res.masks.data.cpu().numpy().any(0) if res.masks is not None else np.zeros((H, W), bool))
    out = {}
    k = max(3, int(max(H, W) * 0.006)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for i, b in enumerate(faces):
        m = cv2.resize(masks[i].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)  # drop speckles
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        x1, y1, x2, y2 = (int(v) for v in b)
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        # Keep only the pieces that touch this head.
        n, comp = cv2.connectedComponents(m)
        ids = set(np.unique(comp[y1:y2, x1:x2]).tolist()) - {0}
        if not ids:
            continue
        m = np.isin(comp, list(ids))
        head_area = max((x2 - x1) * (y2 - y1), 1)
        area = int(m.sum())
        bx = prompts[i]
        inside = m[int(bx[1]):int(bx[3]) + 1, int(bx[0]):int(bx[2]) + 1].sum()
        if m[y1:y2, x1:x2].mean() < 0.3:  # not really this head
            continue
        if area < 1.5 * head_area or area > 0.5 * H * W:  # just hair, or the whole picture
            continue
        if inside < 0.85 * area:  # bled out of its body
            continue
        others = [g for k2, g in enumerate(faces) if k2 != i]
        if any(m[max(int(g[1]), 0):int(g[3]), max(int(g[0]), 0):int(g[2])].mean() > 0.25 for g in others):
            continue  # swallowed a neighbour's head
        out[i] = m
    # Two masks claiming the same body: trust neither.
    for i in list(out):
        for j in list(out):
            if i < j and i in out and j in out:
                inter = (out[i] & out[j]).sum()
                if inter > 0.2 * min(out[i].sum(), out[j].sum()):
                    del out[i], out[j]
    return out


def _yolo(path):
    model = _yolo_cache.get(path)
    if model is None:
        _yolo_offline()
        from ultralytics import YOLO
        model = _yolo_cache[path] = YOLO(path)
    return model


def split_by_faces(faces, H, W, person=None, size_power=0.5, reach=3.5, owned=None, spine=AUTO_SPINE, bodies=None):
    """Label map [H, W] uint8: 0 = no region, i + 1 = nearest face i.

    `faces` are (x1, y1, x2, y2) boxes. Distance to a face is divided by
    face_size ** size_power, so a bigger (nearer) face claims a bigger body.
    `person` (bool [H, W]) limits labels to people; without it, pixels farther
    than `reach` face sizes from every face stay empty.
    `owned` maps face index -> (core, zone) bool [H, W] masks for a body that
    is surely that person's: the core all goes to that face, and that face
    claims nothing outside the zone (the core plus some room).
    `bodies` maps face index -> (x1, y1, x2, y2) box of that person's whole
    body: the spine then runs from the face across that box (a person lying
    down points sideways), and the face reaches less far outside it.
    """
    import numpy as np
    labels = np.zeros((H, W), np.uint8)
    if not faces:
        return labels
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    best = np.full((H, W), np.inf, np.float32)
    near = np.zeros((H, W), bool)
    # Bodies hang off faces the same way for everyone in a group shot (down
    # when standing, down and back in a side-view row), so measure distance to
    # a short "spine" from each face along the group's face -> body direction.
    centers = [((x1 + x2) / 2.0, (y1 + y2) / 2.0) for x1, y1, x2, y2 in faces]
    ux, uy = 0.0, 1.0
    if person is not None and person.any():
        py, px = np.nonzero(person)
        vx = float(px.mean()) - sum(c[0] for c in centers) / len(centers)
        vy = float(py.mean()) - sum(c[1] for c in centers) / len(centers)
        norm = (vx * vx + vy * vy) ** 0.5
        if norm > 1e-3:
            ux, uy = vx / norm, vy / norm
    for i, (x1, y1, x2, y2) in enumerate(faces):
        cx, cy = centers[i]
        size = max(float(x2 - x1), float(y2 - y1), 1.0)
        length = spine * size
        fx, fy = ux, uy
        box = (bodies or {}).get(i)
        if box is not None:
            bx, by = (box[0] + box[2]) / 2.0 - cx, (box[1] + box[3]) / 2.0 - cy
            norm = (bx * bx + by * by) ** 0.5
            if norm > 0.25 * size:
                fx, fy = bx / norm, by / norm
            # Run the spine most of the way to the far end of the body box.
            far = max((px_ - cx) * fx + (py_ - cy) * fy for px_ in (box[0], box[2]) for py_ in (box[1], box[3]))
            length = max(length, 0.8 * far)
        elif person is not None and uy > 0.8:
            # Standing people: the body runs all the way down, so follow the
            # spine to where the person region ends (a tall woman beside a
            # child keeps her whole skirt). Blend in as the shot gets upright.
            steps = np.arange(0.0, float(H + W), max(size / 4.0, 1.0))
            px = (cx + steps * ux).astype(int)
            py = (cy + steps * uy).astype(int)
            ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            on = np.zeros_like(ok)
            on[ok] = person[py[ok], px[ok]]
            if on.any():
                reach_len = float(steps[np.nonzero(on)[0][-1]])
                w = min(1.0, (uy - 0.8) / 0.15)
                length = max(length, length + (reach_len - length) * w)
        t = np.clip((xs - cx) * fx + (ys - cy) * fy, 0.0, length)
        raw = np.sqrt((xs - cx - t * fx) ** 2 + (ys - cy - t * fy) ** 2)
        d = raw / size ** size_power
        if box is not None:
            # Outside its own body box a person reaches less far.
            mx, my = 0.1 * (box[2] - box[0]), 0.1 * (box[3] - box[1])
            outside = (xs < box[0] - mx) | (xs > box[2] + mx) | (ys < box[1] - my) | (ys > box[3] + my)
            d = np.where(outside, d * 1.6, d)
        if owned and i in owned:
            d[~owned[i][1]] = np.inf  # this face's body is known: stay near it
        closer = d < best
        best[closer] = d[closer]
        labels[closer] = i + 1
        near |= raw <= reach * size
    # Bigger bodies first, so a smaller (usually nearer) one wins where they overlap.
    for i, (core, _) in sorted((owned or {}).items(), key=lambda kv: -int(kv[1][0].sum())):
        labels[core] = i + 1
    # A head always keeps its own colour: in a side-view row the spine of the
    # person in front runs straight through the next face otherwise. Smaller
    # heads first, so a bigger (nearer) head wins where two overlap.
    for i in sorted(range(len(faces)), key=lambda k: max(faces[k][2] - faces[k][0], faces[k][3] - faces[k][1])):
        x1, y1, x2, y2 = faces[i]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = max((x2 - x1) * 0.45, 1.0), max((y2 - y1) * 0.45, 1.0)
        labels[((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0] = i + 1
    labels[~(person if person is not None else near)] = 0
    return labels


def _match_bodies(faces, boxes):
    """Map face index -> body box, for boxes that hold exactly one head.

    A box holding a neighbour's head too is left out: whoever took it would
    run their body across the neighbour. Most confident box first.
    """
    bodies = {}
    for box, _ in sorted(boxes, key=lambda bc: -bc[1]):
        heads = [k for k, g in enumerate(faces) if _overlap_head(g, box) >= 0.6]
        if len(heads) == 1 and heads[0] not in bodies:
            bodies[heads[0]] = box
    return bodies


def _overlap_head(head, box):
    """Share of `head`'s area inside `box`."""
    w = min(head[2], box[2]) - max(head[0], box[0])
    h = min(head[3], box[3]) - max(head[1], box[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max((head[2] - head[0]) * (head[3] - head[1]), 1e-6)


def _overlap(a, b):
    """Intersection over the smaller box's area."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(small, 1e-6)


def auto_mask_canvas(image, max_regions=MASK_SLOTS):
    """PIL image -> (background RGB, foreground RGBA strokes, message).

    Faces are found with ADetailer's face model and ordered left to right
    (A, B, C, ...). People are cut out with the person-seg model and each
    pixel goes to its nearest face. Overlaps are only roughly split; the user
    fixes details with the brush.
    """
    import cv2
    import numpy as np
    rgb = np.array(image.convert('RGB'))
    H, W = rgb.shape[:2]
    bgr = np.ascontiguousarray(rgb[..., ::-1])  # ultralytics reads numpy arrays as BGR
    face_path = find_yolo_model(AUTO_FACE_MODELS)
    if face_path is None:
        return rgb, None, '얼굴/머리 모델(face_yolov8n.pt 등)을 models/adetailer에서 찾지 못했어요. ADetailer를 설치하거나 모델 파일을 넣어 주세요.'
    res = _yolo(face_path)(bgr, conf=0.3, verbose=False)[0]
    found = []
    # Most confident first; drop a box that mostly overlaps one already kept
    # (the head model sometimes boxes a head twice, once with its horns or hat).
    for b, _ in sorted(zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()),
                       key=lambda bc: -bc[1]):
        if all(_overlap(b, k) < 0.6 for k in found):
            found.append(b)

    def center(b):
        return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0

    def size(b):
        return max(b[2] - b[0], b[3] - b[1])

    def holds(m, b):
        cx, cy = center(b)
        return bool(m[min(int(cy), H - 1), min(int(cx), W - 1)])

    # Background extras (other customers, passers-by) have much smaller faces.
    big = max((size(b) for b in found), default=0)
    faces = [b for b in found if size(b) >= AUTO_MIN_FACE * big]

    insts = []
    person_path = find_yolo_model(AUTO_PERSON_MODELS)
    if person_path is not None:
        pres = _yolo(person_path)(bgr, conf=0.25, retina_masks=True, verbose=False)[0]
        if pres.masks is not None:
            for m, conf in zip(pres.masks.data.cpu().numpy(), pres.boxes.conf.cpu().numpy().tolist()):
                if m.shape != (H, W):
                    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
                m = m > 0.5
                if any(holds(m, b) for b in found) and not any(holds(m, b) for b in faces):
                    continue  # a background extra's body
                insts.append((m, conf))

    # People seen from behind show no face: a confident cutout with no face
    # in it that is not part of someone else gets a stand-in "face" at its middle.
    standins = []
    with_face = np.zeros((H, W), bool)
    for m, _ in insts:
        if any(holds(m, b) for b in found):
            with_face |= m
    for m, conf in insts:
        area = int(m.sum())
        if conf < AUTO_BACK_CONF or any(holds(m, b) for b in found) or area < max(big, 1) ** 2 \
                or (m & with_face).sum() > 0.3 * area:
            continue
        ys, xs = np.nonzero(m)
        cx, cy, half = float(xs.mean()), float(ys.mean()), area ** 0.5 / 6.0
        standins.append(((cx - half, cy - half, cx + half, cy + half), m))
    faces += [b for b, _ in standins]
    if not faces:
        return rgb, None, '얼굴을 찾지 못했어요. 직접 칠해 주세요.'
    faces = sorted(faces, key=size, reverse=True)[:max_regions]
    faces.sort(key=lambda b: center(b)[0])  # A, B, C ... from the left

    # Body boxes tell which way each person lies (anime person detector).
    bodies = {}
    boxes = []
    body_path = find_yolo_model(AUTO_BODY_MODELS)
    if body_path is not None:
        bres = _yolo(body_path)(bgr, conf=0.3, verbose=False)[0]
        boxes = list(zip(bres.boxes.xyxy.cpu().numpy().tolist(), bres.boxes.conf.cpu().numpy().tolist()))
        bodies = _match_bodies(faces, boxes)

    person = None
    owned = {}
    if insts:
        k = max(3, int(max(H, W) * 0.012)) | 1  # grow a little so hair tips and fingers fit
        kernel = np.ones((k, k), np.uint8)
        person = np.zeros((H, W), bool)
        for m, conf in insts:
            person |= m
            # A confident cutout holding exactly one face is that person's
            # whole body (e.g. the nearest girl in a side-view row).
            hits = [i for i, b in enumerate(faces) if holds(m, b)]
            if conf >= AUTO_OWN_CONF and len(hits) == 1 and hits[0] not in owned:
                owned[hits[0]] = cv2.dilate(m.astype(np.uint8), kernel) > 0
        for b, m in standins:
            if b in faces:
                owned[faces.index(b)] = cv2.dilate(m.astype(np.uint8), kernel) > 0
        person = cv2.dilate(person.astype(np.uint8), kernel) > 0
        # Drop blobs with no face in them (shelves, lamps taken for people).
        _, blobs = cv2.connectedComponents(person.astype(np.uint8))
        keep = set()
        for x1, y1, x2, y2 in faces:
            keep.update(np.unique(blobs[int(y1):int(y2) + 1, int(x1):int(x2) + 1]).tolist())
        person = np.isin(blobs, list(keep - {0}))
        # SAM cutouts that look like one body are surely that person's, but
        # may be only part of them (hair and an arm): they don't fence the
        # person in the way a whole-body cutout does.
        sam_only = set()
        for i, m in sam_bodies(rgb, faces, bodies).items():
            person |= m
            if i not in owned:
                owned[i] = cv2.dilate(m.astype(np.uint8), kernel) > 0
                sam_only.add(i)
        # A face the person model missed (small, sketchy, cut off) still gets
        # a blob around it instead of a sliver of a neighbour's region.
        for b in faces:
            x1, y1, x2, y2 = (int(v) for v in b)
            if not person[max(y1, 0):y2 + 1, max(x1, 0):x2 + 1].any():
                cx, cy = center(b)
                cv2.circle(person.view(np.uint8), (int(cx), int(cy + 0.5 * size(b))), int(1.3 * size(b)), 1, -1)
        # A body the cutout model mostly missed (a sketch, someone half
        # hidden behind a friend) still gets a rough blob from its body box.
        for i, box in bodies.items():
            x1, y1, x2, y2 = (int(v) for v in box)
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if x2 <= x1 or y2 <= y1 or person[y1:y2, x1:x2].mean() >= AUTO_BODY_FILL:
                continue
            cv2.ellipse(person.view(np.uint8), ((x1 + x2) // 2, (y1 + y2) // 2),
                        (int((x2 - x1) * 0.42), int((y2 - y1) * 0.45)), 0, 0, 360, 1, -1)
        # Leave generous room around people: generation never lands exactly
        # on the old outline, and a loose region is easier to trim than to grow.
        g = max(3, int(max(H, W) * AUTO_GROW)) | 1
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))
        person = cv2.dilate(person.astype(np.uint8), grow) > 0
        owned = {i: (m, np.ones((H, W), bool) if i in sam_only else cv2.dilate(m.astype(np.uint8), grow) > 0)
                 for i, m in owned.items()}
        if boxes:
            # The cutout model sometimes takes flat background (a mirror, a
            # tree, big colour panels) for people, and the room above spreads
            # it further: keep paint near some body box, or near a head no
            # box holds.
            near = np.zeros((H, W), np.uint8)
            for box, _ in boxes:
                mx, my = AUTO_BOX_ROOM * (box[2] - box[0]), AUTO_BOX_ROOM * (box[3] - box[1])
                cv2.rectangle(near, (int(box[0] - mx), int(box[1] - my)), (int(box[2] + mx), int(box[3] + my)), 1, -1)
            for b in faces:
                if not any(_overlap_head(b, box) >= 0.6 for box, _ in boxes):
                    cx, cy = center(b)
                    cv2.circle(near, (int(cx), int(cy + size(b))), int(3 * size(b)), 1, -1)
            person &= near > 0

    labels = split_by_faces(faces, H, W, person, owned=owned, bodies=bodies)
    if AUTO_SMOOTH > 0:
        # Round everything into soft blobs, like a quick hand-painted mask:
        # each pixel takes whichever label (or empty) dominates around it.
        ks = max(3, int(max(H, W) * AUTO_SMOOTH)) | 1
        votes = [cv2.GaussianBlur((labels == i).astype(np.float32), (ks, ks), 0) for i in range(len(faces) + 1)]
        labels = np.argmax(np.stack(votes), 0).astype(np.uint8)
    fg = np.zeros((H, W, 4), np.uint8)
    for i, (_, color, _) in enumerate(MASK_COLORS[:len(faces)]):
        sel = labels == i + 1
        fg[sel, :3] = [int(color[k:k + 2], 16) for k in (1, 3, 5)]
        fg[sel, 3] = 255
    letters = ', '.join(MASK_COLORS[i][0] for i in range(len(faces)))
    msg = f'{len(faces)}명 인식 (왼쪽부터 {letters}).'
    if person is None:
        msg += ' 인물 모델(person_yolov8s-seg.pt)이 없어 얼굴 주변만 칠했어요.'
    return rgb, fg, msg + ' 겹친 곳은 대충 나뉘니 붓으로 고쳐 주세요.'


_INFO_RE = re.compile(r'(base|feather|prepend|ramp|ramp_lora)=([^,\s%]+)')


def info_settings(params):
    """Parse the 'Regional Attn' infotext value back into UI values (or None)."""
    text = params.get('Regional Attn') if isinstance(params, dict) else None
    if not text:
        return None
    found = dict(_INFO_RE.findall(str(text)))
    out = {'enabled': True, 'ramp': 0.0, 'ramp_lora': True}
    for k in ('base', 'feather', 'ramp'):
        if k in found:
            try:
                out[k] = float(found[k])
            except ValueError:
                pass
    for k in ('prepend', 'ramp_lora'):
        if k in found:
            out[k] = found[k] == 'True'
    return out


def _resize_mask(mask, H, W, feather, device):
    m = mask.to(device=device, dtype=torch.float32)[None, None]
    m = torch.nn.functional.interpolate(m, size=(H, W), mode='area')
    k = int(round(feather * max(H, W)))
    if k >= 1:
        k = 2 * k + 1
        m = torch.nn.functional.pad(m, (k // 2,) * 4, mode='replicate')
        m = torch.nn.functional.avg_pool2d(m, k, stride=1)
    return m[0, 0].clamp(0, 1)


def _region_rect(r, H, W, feather, device):
    rect = _axis_profile(H, r['y'][0], r['y'][1], feather, device)[:, None] * \
        _axis_profile(W, r['x'][0], r['x'][1], feather, device)[None, :]
    mask = r.get('mask')
    if mask is not None:
        rect = rect * _resize_mask(mask, H, W, feather, device)
    return rect


def _to_seq(hw, T, fill):
    full = torch.full((T,) + tuple(hw.shape), fill, device=hw.device, dtype=torch.float32)
    full[0] = hw
    return full.reshape(-1)


def layered_shares(shares, zs):
    """Allocate overlapping shares front-to-back by Z.

    Regions with the same Z split their overlap as before (normalized so the
    sum never exceeds the capacity left). A higher Z is served first; lower Z
    regions only get the capacity it leaves. With all Z equal this is exactly
    shares / max(1, sum(shares)).
    """
    out = [None] * len(shares)
    remaining = torch.ones_like(shares[0])
    for z in sorted(set(zs), reverse=True):
        idx = [i for i, zi in enumerate(zs) if zi == z]
        group = torch.stack([shares[i] for i in idx]).sum(0)
        scale = torch.where(group > remaining, remaining / group.clamp_min(1e-6), torch.ones_like(group))
        taken = torch.zeros_like(remaining)
        for i in idx:
            out[i] = shares[i] * scale
            taken = taken + out[i]
        remaining = (remaining - taken).clamp_min(0.0)
    return out


def region_weights(regions, T, H, W, base, feather, device):
    """Return (global_weight [N], [region_weight [N], ...]) with N = T*H*W.

    Only temporal frame 0 is the image; extra frames (Anima reference
    latents) stay fully global.
    """
    shares = [_region_rect(r, H, W, feather, device) * float(r['strength']) for r in regions]
    keep = 1.0 - float(base)
    region_hw = [s * keep for s in layered_shares(shares, [float(r.get('z', 0.0)) for r in regions])]
    global_hw = 1.0 - torch.stack(region_hw).sum(0)
    return _to_seq(global_hw, T, 1.0), [_to_seq(hw, T, 0.0) for hw in region_hw]


def lora_masks(regions, T, H, W, feather, device):
    """Spatial LoRA masks [N] per region, layered by Z so the sum is <= 1."""
    rects = [_region_rect(r, H, W, feather, device) for r in regions]
    masks = layered_shares(rects, [float(r.get('z', 0.0)) for r in regions])
    return [_to_seq(m, T, 0.0) for m in masks]


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

_state = {
    'active': False,
    'samples': [],      # per batch sample: list of (region dict, context tensor)
    'base': 0.2,
    'feather': 0.03,
    'lora_regions': [],  # regions (sample 0) that carry LoRAs, in order
    'ramp': 0.0,         # first-pass ramp-in length, fraction of steps (0 = off)
    'ramp_lora': True,   # ramp regional LoRA together with regional prompts
    'hires': False,      # True while the Hires.fix pass samples
    'factor': 1.0,       # current regional strength multiplier (0..1)
}


def ramp_factor(step, total, ramp, hires=False):
    """Regional strength for 0-based `step` of `total`: 0 -> 1 over the first `ramp` fraction."""
    if hires or ramp <= 0.0 or total <= 0:
        return 1.0
    return max(0.0, min(1.0, (float(step) / float(total)) / float(ramp)))


def _on_cfg_denoiser(params):
    if not _state['active']:
        return
    try:
        _state['factor'] = ramp_factor(int(params.sampling_step), int(params.total_sampling_steps),
                                       _state['ramp'], _state['hires'])
    except Exception:
        _state['factor'] = 1.0


try:
    from modules import script_callbacks as _script_callbacks
    _script_callbacks.on_cfg_denoiser(_on_cfg_denoiser, name='anima_regional_attention_ramp')
except Exception:  # pragma: no cover - offline tests
    pass
_tls = threading.local()
_last_result = {}  # tab -> last generated PIL image (guide for the mask canvas)
_mask_cache = {}
_hooks_installed = False


def _current_thw():
    return getattr(_tls, 'thw', None)


# ---------------------------------------------------------------------------
# Regional LoRA
# ---------------------------------------------------------------------------

_lora_file_cache = {}   # filename -> {module_name: (down, up, scale)}; small LRU in RAM
LORA_CACHE_FILES = 4
_lora_handles = []      # active forward-hook handles
_lora_targets = {}      # module_name -> 'image' | 'context'


def _module_kind(name):
    if 'adaln_modulation' in name:
        return None
    if name.endswith('cross_attn.k_proj') or name.endswith('cross_attn.v_proj'):
        return 'context'
    if any(name.endswith(s) for s in (
            'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.output_proj',
            'cross_attn.q_proj', 'cross_attn.output_proj', 'mlp.layer1', 'mlp.layer2')):
        return 'image'
    return None


def _resolve_lora_file(name):
    try:
        import networks
        if not networks.available_networks:
            networks.list_available_networks()
        net = networks.available_networks.get(name) or networks.available_network_aliases.get(name)
        if net is not None:
            return net.filename
    except Exception:
        pass
    try:
        from modules import shared
        roots = [getattr(shared.cmd_opts, 'lora_dir', None) or os.path.join('models', 'Lora')]
    except Exception:
        roots = [os.path.join('models', 'Lora')]
    for root in roots:
        for ext in ('.safetensors', '.pt', '.ckpt'):
            hits = glob.glob(os.path.join(glob.escape(root), '**', glob.escape(name) + ext), recursive=True)
            if hits:
                return hits[0]
    return None


def _remap_blocks(sd, n_blocks):
    try:
        import networks
        fn = getattr(networks, 'process_anima', None)
        if callable(fn):
            return bool(fn(sd, n_blocks))
    except Exception:
        pass
    return True


def load_lora_factors(filename, module_names, n_blocks):
    """Return {module_name: (down [r,in], up [out,r], scale)} for supported modules."""
    if filename in _lora_file_cache:
        factors = _lora_file_cache.pop(filename)
        _lora_file_cache[filename] = factors  # mark as most recently used
        return factors
    try:
        from backend.utils import load_torch_file
        sd = load_torch_file(filename)
    except Exception:
        from safetensors.torch import load_file
        sd = load_file(filename)
    sd = dict(sd)
    _remap_blocks(sd, n_blocks)
    factors = {}
    for name in module_names:
        flat = 'lora_unet_' + name.replace('.', '_')
        candidates = (
            (flat + '.lora_down.weight', flat + '.lora_up.weight', flat + '.alpha'),
            ('diffusion_model.' + name + '.lora_A.weight', 'diffusion_model.' + name + '.lora_B.weight', 'diffusion_model.' + name + '.alpha'),
            ('diffusion_model.' + name + '.lora_down.weight', 'diffusion_model.' + name + '.lora_up.weight', 'diffusion_model.' + name + '.alpha'),
        )
        for dk, uk, ak in candidates:
            if dk in sd and uk in sd:
                down, up = sd[dk], sd[uk]
                if down.ndim != 2 or up.ndim != 2:
                    break
                rank = down.shape[0]
                alpha = float(sd[ak].item()) if ak in sd else float(rank)
                # Keep 16-bit in RAM (half of fp32); the hook casts to the model dtype anyway.
                half = lambda t: t if t.dtype in (torch.float16, torch.bfloat16) else t.to(torch.float16)
                factors[name] = (half(down).contiguous(), half(up).contiguous(), alpha / rank)
                break
    _lora_file_cache[filename] = factors
    while len(_lora_file_cache) > LORA_CACHE_FILES:
        old = _lora_file_cache.pop(next(iter(_lora_file_cache)))
        _drop_device_copies(old)
    return factors


def _drop_device_copies(factors=None):
    """Free the GPU copies of LoRA factors made by the hooks."""
    groups = [factors] if factors is not None else list(_lora_file_cache.values())
    for group in groups:
        for down, _, _ in group.values():
            if hasattr(down, '_rgn_dev'):
                del down._rgn_dev


def _token_view(x):
    """Return x as [B, N, C] (Anima MLP gets [B, T, H, W, C])."""
    if x.ndim == 3:
        return x
    if x.ndim > 3:
        return x.reshape(x.shape[0], -1, x.shape[-1])
    return None


def _nonzero_cached(key, weights, keep=None, eps=1e-4):
    """Indices and values of weights > eps, cached (nonzero() syncs the GPU)."""
    hit = _mask_cache.get(key)
    if hit is None:
        idx = (weights > eps).nonzero().squeeze(1)
        hit = (idx, weights.index_select(0, idx), keep) if idx.numel() else (None, None, keep)
        _mask_cache[key] = hit
    return hit[0], hit[1]


def _make_hook(module_name, kind):
    def hook(module, inputs, output):
        if not _state['active'] or not inputs:
            return output
        lora_factor = _state['factor'] if _state['ramp_lora'] else 1.0
        if lora_factor <= 0.0:
            return output
        x = inputs[0]
        if not torch.is_tensor(x):
            return output
        entries = []
        if kind == 'context':
            region = getattr(_tls, 'region', None)
            if region is None:
                return output
            for lora in region.get('_lora_factors', ()):
                f = lora['factors'].get(module_name)
                if f is not None:
                    entries.append((f, lora['weight'], None, None))
        else:
            thw = _current_thw()
            if thw is None:
                return output
            xt = _token_view(x)
            T, H, W = thw
            sub = getattr(_tls, 'sub', None)  # token subset during a region cross-attn call
            n_expected = T * H * W if sub is None else int(sub.numel())
            if xt is None or xt.shape[1] != n_expected:
                return output
            key = ('lora', T, H, W, str(x.device))
            masks = _mask_cache.get(key)
            if masks is None:
                masks = lora_masks(_state['lora_regions'], T, H, W, _state['feather'], x.device)
                _mask_cache[key] = masks
            for r_i, (region, mask) in enumerate(zip(_state['lora_regions'], masks)):
                idx, vals = _nonzero_cached(('lnz', r_i, T, H, W, str(x.device), id(sub) if sub is not None else None),
                                            mask if sub is None else mask.index_select(0, sub), keep=sub)
                if idx is None:
                    continue
                for lora in region.get('_lora_factors', ()):
                    f = lora['factors'].get(module_name)
                    if f is not None:
                        entries.append((f, lora['weight'], idx, vals))
        if not entries:
            return output
        xt = _token_view(x) if x.ndim != 2 else x.unsqueeze(0)
        out_t = output.reshape(xt.shape[0], xt.shape[1], -1)  # fresh Linear output; safe to add in place
        for (down, up, scale), weight, idx, vals in entries:
            dev_key = (x.device, x.dtype)
            cached = getattr(down, '_rgn_dev', None)
            if cached is None or cached[0] != dev_key:
                d = down.to(device=x.device, dtype=x.dtype)
                u = up.to(device=x.device, dtype=x.dtype)
                down._rgn_dev = (dev_key, d, u)
            _, d, u = down._rgn_dev
            s_ = scale * weight * lora_factor
            if idx is None:
                out_t = out_t + (torch.nn.functional.linear(torch.nn.functional.linear(xt, d), u) * s_).to(out_t.dtype)
            else:
                xs = xt.index_select(1, idx)
                delta = torch.nn.functional.linear(torch.nn.functional.linear(xs, d), u)
                delta = delta * (vals.to(delta.dtype) * s_)[None, :, None]
                out_t.index_add_(1, idx, delta.to(out_t.dtype))
        return out_t.reshape(output.shape)
    return hook


def install_lora_hooks(diffusion_model, lora_regions):
    remove_lora_hooks()
    used = set()
    for region in lora_regions:
        for lora in region['_lora_factors']:
            used.update(lora['factors'].keys())
    count = 0
    for name, module in diffusion_model.named_modules():
        if name in used:
            kind = _module_kind(name)
            if kind is None:
                continue
            _lora_handles.append(module.register_forward_hook(_make_hook(name, kind)))
            count += 1
    return count


def remove_lora_hooks():
    while _lora_handles:
        try:
            _lora_handles.pop().remove()
        except Exception:
            pass


def prepare_regional_loras(p, regions):
    """Load LoRA factors for regions; returns the regions that carry LoRAs."""
    try:
        diffusion_model = p.sd_model.forge_objects.unet.model.diffusion_model
    except Exception as exc:
        print(f'{PREFIX} cannot reach Anima model for regional LoRA: {exc}')
        return [], None
    module_names = [n for n, _ in diffusion_model.named_modules() if n.startswith('blocks.') and _module_kind(n)]
    n_blocks = len(getattr(diffusion_model, 'blocks', []))
    with_loras = []
    for idx, region in enumerate(regions):
        region['_lora_factors'] = []
        for name, weight in region['loras']:
            filename = _resolve_lora_file(name)
            if filename is None:
                print(f'{PREFIX} region {idx + 1}: LoRA not found: {name}')
                continue
            factors = load_lora_factors(filename, module_names, n_blocks)
            if not factors:
                print(f'{PREFIX} region {idx + 1}: no usable Anima LoRA weights in {os.path.basename(filename)}')
                continue
            region['_lora_factors'].append({'name': name, 'weight': float(weight), 'factors': factors})
            print(f'{PREFIX} region {idx + 1}: LoRA {name} x{weight:g} on {len(factors)} layers (AdaLN skipped)')
        if region['_lora_factors']:
            with_loras.append(region)
    return with_loras, diffusion_model


# ---------------------------------------------------------------------------
# Cross-attention blending
# ---------------------------------------------------------------------------


def _blend_cross_attention(module, original_forward, x, context, rope_emb, transformer_options):
    out = original_forward(module, x, context, rope_emb=rope_emb, transformer_options=transformer_options)
    thw = _current_thw()
    if thw is None or not isinstance(transformer_options, dict):
        return out
    cond_indices = transformer_options.get('cond_indices')
    sigmas = transformer_options.get('sigmas')
    if not cond_indices or sigmas is None:
        return out
    T, H, W = thw
    if x.shape[1] != T * H * W or _state['factor'] <= 0.0:
        return out
    per_chunk = int(sigmas.shape[0]) if hasattr(sigmas, 'shape') and sigmas.ndim > 0 else 1
    samples = _state['samples']
    out = out.clone()
    for s_idx, region_ctx in enumerate(samples):
        if not region_ctx:
            continue
        # Rows are laid out chunk by chunk, each chunk holding the batch samples
        # in order, so a COND row belongs to sample (row % per_chunk).
        if s_idx >= per_chunk:
            continue
        rows = [i for i in cond_indices if i % per_chunk == s_idx and i < x.shape[0]]
        if not rows:
            continue
        key = (id(samples), s_idx, T, H, W, str(x.device))
        weights = _mask_cache.get(key)
        if weights is None:
            weights = region_weights([r for r, _ in region_ctx], T, H, W,
                                     _state['base'], _state['feather'], x.device)
            _mask_cache[key] = weights
        g_w, r_ws = weights
        factor = _state['factor']
        if factor < 1.0:
            # Ramp-in: shrink every region share; the global prompt takes the rest.
            r_ws = [r_w * factor for r_w in r_ws]
            g_w = 1.0 - (1.0 - g_w) * factor
        idx = torch.tensor(rows, device=x.device, dtype=torch.long)
        x_rows = x.index_select(0, idx)
        blended = out.index_select(0, idx) * g_w.to(out.dtype)[None, :, None]
        for j, ((region, ctx), r_w) in enumerate(zip(region_ctx, r_ws)):
            # Cross-attention queries are independent per token (no rope), so a
            # region only needs to attend for the tokens inside its own mask.
            tok, _ = _nonzero_cached(('xnz',) + key + (j,), weights[1][j])
            if tok is None:
                continue
            c = ctx.to(device=context.device, dtype=context.dtype)
            while c.ndim < context.ndim:
                c = c.unsqueeze(1)
            c = c.expand(len(rows), *c.shape[1:])
            prev, prev_sub = getattr(_tls, 'region', None), getattr(_tls, 'sub', None)
            _tls.region, _tls.sub = region, tok
            try:
                r_out = original_forward(module, x_rows.index_select(1, tok), c, rope_emb=rope_emb,
                                         transformer_options=transformer_options)
            finally:
                _tls.region, _tls.sub = prev, prev_sub
            blended.index_add_(1, tok, (r_out * r_w.index_select(0, tok).to(r_out.dtype)[None, :, None]).to(blended.dtype))
        out.index_copy_(0, idx, blended.to(out.dtype))
    return out


def install_hooks():
    global _hooks_installed
    if _hooks_installed:
        return True
    try:
        from backend.nn import anima as anima_nn
    except Exception as exc:
        print(f'{PREFIX} Anima backend not found, extension inactive: {exc}')
        return False

    attn_cls = anima_nn.SelfCrossAttention
    block_cls = anima_nn.Block
    if getattr(attn_cls, '_rgn_installed', False):
        _hooks_installed = True
        return True

    orig_attn_forward = attn_cls.forward
    orig_block_forward = block_cls.forward

    def attn_forward(self, x, context=None, rope_emb=None, transformer_options={}):
        if not _state['active'] or self.is_SelfAttn or context is None:
            return orig_attn_forward(self, x, context, rope_emb=rope_emb, transformer_options=transformer_options)
        try:
            return _blend_cross_attention(self, orig_attn_forward, x, context, rope_emb, transformer_options)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if not getattr(_tls, 'warned', False):
                _tls.warned = True
                print(f'{PREFIX} region blend failed, falling back to global: {type(exc).__name__}: {exc}')
            return orig_attn_forward(self, x, context, rope_emb=rope_emb, transformer_options=transformer_options)

    def block_forward(self, x_B_T_H_W_D, *args, **kwargs):
        if not _state['active']:
            return orig_block_forward(self, x_B_T_H_W_D, *args, **kwargs)
        prev = getattr(_tls, 'thw', None)
        _tls.thw = tuple(int(v) for v in x_B_T_H_W_D.shape[1:4])
        try:
            return orig_block_forward(self, x_B_T_H_W_D, *args, **kwargs)
        finally:
            _tls.thw = prev

    attn_cls.forward = attn_forward
    block_cls.forward = block_forward
    attn_cls._rgn_installed = True
    _hooks_installed = True
    print(f'{PREFIX} v{VERSION} hooks installed on Anima cross-attention')
    return True


def _reset_state():
    _state['active'] = False
    _state['samples'] = []
    _state['lora_regions'] = []
    _state['factor'] = 1.0
    _state['hires'] = False
    _mask_cache.clear()
    remove_lora_hooks()
    _tls.warned = False
    _tls.region = None
    _tls.sub = None


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------


def _to_context(result):
    """Normalize get_learned_conditioning output to a [1, L, D] tensor."""
    value = result
    if isinstance(value, dict):
        value = value.get('crossattn', next(iter(value.values())))
    if isinstance(value, (list, tuple)):
        value = value[0]
    if not torch.is_tensor(value):
        raise TypeError(f'unexpected conditioning type {type(value).__name__}')
    while value.ndim > 3:
        value = value[0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    return value[:1].detach().clone()


def _encode(p, text):
    from modules.prompt_parser import SdConditioning
    # is_negative_prompt=True avoids Anima's positive-only reference-latent side effects.
    cond = SdConditioning([text], is_negative_prompt=True, width=p.width, height=p.height)
    with torch.inference_mode():
        return _to_context(p.sd_model.get_learned_conditioning(cond))


def _is_anima(p):
    model = getattr(p, 'sd_model', None)
    return type(model).__name__ == 'Anima' or 'anima' in type(model).__module__.lower()


def _mask_args(args):
    """(background, foreground) of the mask canvas, after the 6 regular args."""
    extra = list(args[6:8]) + [None, None]
    return extra[0], extra[1]


def _script_args(args):
    """(enabled, base, feather, prepend, ramp_fraction, ramp_lora); ramp given in % in the UI."""
    defaults = [True, 0.2, 0.03, True, 0, True]
    values = list(args[:6]) + defaults[len(args[:6]):]
    enabled, base, feather, prepend, ramp, ramp_lora = values
    return bool(enabled), float(base), float(feather), bool(prepend), max(0.0, min(1.0, float(ramp) / 100.0)), bool(ramp_lora)


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

if scripts is not None:

    class Script(scripts.Script):
        _size = {}

        def after_component(self, component, **kwargs):
            elem_id = kwargs.get('elem_id') or getattr(component, 'elem_id', None)
            if elem_id in ('txt2img_width', 'txt2img_height', 'img2img_width', 'img2img_height'):
                Script._size[elem_id] = component

        def title(self):
            return f'Anima Regional Attention v{VERSION}'

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            tab = 'img2img' if is_img2img else 'txt2img'
            with gr.Accordion('Anima Regional Attention', open=False, elem_id=f'rgn_panel_{tab}', elem_classes=['rgn-panel']):
                with gr.Row(equal_height=True):
                    enabled = gr.Checkbox(label='사용', value=True, scale=0, min_width=90)
                    gr.HTML('<div class="rgn-syntax"><code>&lt;rgn RW=0@0.5 RH=0@1 S=1 Z=0 M=A&gt;</code> 캐릭터 프롬프트 '
                            '<code>&lt;lora:이름:1&gt;</code> <code>&lt;/rgn&gt;</code>'
                            f'<span class="rgn-version">v{VERSION}</span></div>')
                with gr.Row():
                    base = gr.Slider(label='공통 비율', minimum=0.0, maximum=1.0, step=0.05, value=0.2,
                                     info='낮을수록 캐릭터 구분이 뚜렷해요')
                    feather = gr.Slider(label='경계 부드럽게', minimum=0.0, maximum=0.15, step=0.01, value=0.03,
                                        info='클수록 자연스럽지만 더 섞여요')
                with gr.Row():
                    ramp = gr.Slider(label='자세 먼저 잡기 (%)', minimum=0, maximum=60, step=5, value=0,
                                     info='초반에 영역 효과를 서서히 켜요 (0 = 끔)')
                    with gr.Column():
                        prepend = gr.Checkbox(label='공통 프롬프트를 각 영역 앞에 붙이기', value=True)
                        ramp_lora = gr.Checkbox(label='영역 로라도 서서히 켜기 (켜면 자세, 끄면 캐릭터 특징 우선)', value=True)
                canvas_args = []
                with gr.Accordion('영역 마스크', open=False, elem_classes=['rgn-mask']):
                    try:
                        from modules_forge.forge_canvas.canvas import ForgeCanvas
                        with gr.Row(elem_classes=['rgn-actions']):
                            blank = gr.Button('빈 캔버스', size='sm', variant='secondary')
                            guide = gr.Button('마지막 결과 불러오기', size='sm', variant='secondary')
                            auto = gr.Button('자동 마스크', size='sm', variant='secondary')
                        # Colours and the eraser live in the canvas toolbar (javascript/).
                        canvas = ForgeCanvas(height=420, scribble_color=MASK_COLORS[0][1], scribble_color_fixed=True,
                                             scribble_width=40, scribble_alpha=55, scribble_alpha_fixed=True,
                                             scribble_softness_fixed=True, numpy=True, elem_id=f'rgn_mask_{tab}')
                        canvas_args = [canvas.background, canvas.foreground]
                        legend = ''.join(f'<span class="rgn-chip" style="--rgn-color:{color}">{letter}</span>'
                                         for letter, color, _ in MASK_COLORS)
                        gr.HTML(f'<div class="rgn-help">{legend}<span>캔버스에 마우스를 올리면 위쪽 도구모음에서 색과 지우개를 '
                                '고를 수 있어요 (Shift = 지우개). <b>자동 마스크</b>는 캔버스의 그림, 없으면 마지막 결과에서 '
                                '인물을 찾아 왼쪽부터 A, B, C… 로 칠해요. 프롬프트에는 <code>&lt;rgn M=A&gt;</code> … '
                                '<code>&lt;/rgn&gt;</code> 처럼 연결하고, 얼굴·몸통은 넉넉히, 맞닿는 곳과 배경은 비워 두세요.'
                                '</span></div>')
                        hidden_w = gr.Number(value=1216, visible=False)
                        hidden_h = gr.Number(value=832, visible=False)
                        # Read the live Width/Height from the page so the canvas always matches them.
                        read_size = ("(w, h) => { const q = (id) => { const e = document.querySelector('#' + id + ' input[type=number]');"
                                     " return e ? parseInt(e.value) : null; };"
                                     " return [q('%s_width') || w, q('%s_height') || h]; }" % (tab, tab))

                        def _blank(w, h):
                            import numpy as np
                            w, h = int(w or 1216), int(h or 832)
                            return np.full((max(64, h), max(64, w), 3), 255, dtype=np.uint8), None

                        def _guide(w, h):
                            import numpy as np
                            img = _last_result.get(tab)
                            if img is None:
                                print(f'{PREFIX} no generated image yet; creating a blank canvas instead')
                                return _blank(w, h)
                            return np.array(img.convert('RGB')), None

                        def _auto(current):
                            import numpy as np
                            from PIL import Image
                            img = None
                            # A picture already on the canvas (dropped/uploaded or a guide) wins;
                            # a blank white canvas does not count.
                            if isinstance(current, np.ndarray) and current.ndim == 3 and current.size \
                                    and current[..., :3].min() < 250:
                                img = Image.fromarray(np.ascontiguousarray(current[..., :3]).astype(np.uint8))
                            if img is None:
                                img = _last_result.get(tab)
                            if img is None:
                                msg = '캔버스에 그림을 넣거나 먼저 한 장 생성해 주세요.'
                                print(f'{PREFIX} auto mask: {msg}')
                                gr.Warning(msg)
                                return gr.update(), gr.update()
                            missing = missing_auto_models()
                            if missing:
                                # First use: fetch the models (about 175 MB) once.
                                print(f'{PREFIX} auto mask: downloading {", ".join(missing)}')
                                gr.Info('자동 마스크 모델을 처음 한 번 받는 중이에요 (약 175MB). 잠시만 기다려 주세요.')
                                failed = download_auto_models(missing)
                                if failed:
                                    gr.Warning('모델 일부를 받지 못했어요. 있는 모델로 진행해요. 자세한 내용은 콘솔을 확인해 주세요.')
                            try:
                                bg, fg, msg = auto_mask_canvas(img)
                            except Exception as e:
                                msg = f'자동 마스크 실패: {type(e).__name__}: {e}'
                                print(f'{PREFIX} {msg}')
                                gr.Warning(msg)
                                return np.array(img.convert('RGB')), None
                            print(f'{PREFIX} auto mask: {msg}')
                            if fg is None:
                                gr.Warning(msg)
                            return bg, fg

                        blank.click(fn=_blank, inputs=[hidden_w, hidden_h], outputs=[canvas.background, canvas.foreground], js=read_size)
                        auto.click(fn=_auto, inputs=[canvas.background], outputs=[canvas.background, canvas.foreground])
                        guide.click(fn=_guide, inputs=[hidden_w, hidden_h], outputs=[canvas.background, canvas.foreground], js=read_size)
                    except Exception as e:
                        print(f'{PREFIX} mask canvas unavailable: {e}')
            def _setting(name):
                def get(params):
                    info = info_settings(params)
                    if info is None or name not in info:
                        return None
                    return gr.update(value=info[name])
                return get

            def _mask_part(index):
                def get(params):
                    decoded = decode_mask_info(params.get('Regional Attn mask')) if isinstance(params, dict) else None
                    return None if decoded is None else gr.update(value=decoded[index])
                return get

            self.infotext_fields = [(enabled, _setting('enabled')), (base, _setting('base')), (feather, _setting('feather')),
                                    (prepend, _setting('prepend')), (ramp, _setting('ramp')), (ramp_lora, _setting('ramp_lora'))]
            if canvas_args:
                self.infotext_fields += [(canvas_args[0], _mask_part(0)), (canvas_args[1], _mask_part(1))]
            return [enabled, base, feather, prepend, ramp, ramp_lora] + canvas_args

        def process(self, p, *args):
            _reset_state()
            p._rgn_hr_restore = {}

        def before_process_batch(self, p, *args, **kwargs):
            # Runs before Forge parses <lora:...> tags. Pull LoRA tags out of
            # region blocks so they are not loaded for the whole image.
            p._rgn_block_loras = None
            enabled = _script_args(args)[0]
            prompts = getattr(p, 'prompts', None)
            if not enabled or not prompts or not _is_anima(p):
                return
            if not any('<rgn' in str(x).lower() for x in prompts):
                return
            block_loras = []
            for i, prompt in enumerate(prompts):
                rewritten, found = extract_block_loras(prompt)
                prompts[i] = rewritten
                block_loras.append(found)
            p._rgn_block_loras = block_loras
            if getattr(p, 'enable_hr', False) and getattr(p, 'all_hr_prompts', None):
                start = int(getattr(p, 'iteration', 0)) * int(p.batch_size)
                restore = getattr(p, '_rgn_hr_restore', None)
                if restore is None:
                    restore = p._rgn_hr_restore = {}
                for j in range(start, min(start + int(p.batch_size), len(p.all_hr_prompts))):
                    restore.setdefault(j, p.all_hr_prompts[j])
                    p.all_hr_prompts[j] = extract_block_loras(p.all_hr_prompts[j])[0]

        def process_batch(self, p, *args, **kwargs):
            _reset_state()
            enabled, base, feather, prepend, ramp, ramp_lora = _script_args(args)
            prompts = list(getattr(p, 'prompts', None) or [])
            if not prompts or not any('<rgn' in str(x).lower() for x in prompts):
                return
            parsed = [parse_regions(x) for x in prompts]
            # Always strip the blocks so the global prompt never sees them.
            p.prompts = [g for g, _ in parsed]
            if getattr(p, 'enable_hr', False) and getattr(p, 'hr_prompts', None):
                p.hr_prompts = [parse_regions(x)[0] for x in p.hr_prompts]
            if not enabled:
                print(f'{PREFIX} disabled; region blocks removed from prompt')
                return
            if not _is_anima(p):
                print(f'{PREFIX} current model is not Anima; region blocks removed and ignored')
                return
            if not install_hooks():
                return

            block_loras = getattr(p, '_rgn_block_loras', None) or []
            for s_idx, (_, regions) in enumerate(parsed):
                found = block_loras[s_idx] if s_idx < len(block_loras) else []
                for b_idx, region in enumerate(regions):
                    region['loras'] = list(found[b_idx]) if b_idx < len(found) else []
            masks = {}
            if any(r.get('m') for _, regions in parsed for r in regions):
                try:
                    masks = masks_from_canvas(*_mask_args(args))
                except Exception as e:
                    print(f'{PREFIX} mask canvas unreadable: {e}')
            for _, regions in parsed:
                for region in regions:
                    slot = region.get('m', 0)
                    if not slot:
                        continue
                    if slot not in masks:
                        print(f'{PREFIX} M={MASK_COLORS[slot - 1][0]} has nothing painted in its colour; using RW/RH rectangle only')
                        continue
                    region['mask'] = masks[slot]
                    mh, mw = masks[slot].shape
                    if abs(mw / mh - p.width / p.height) > 0.05:
                        print(f'{PREFIX} warning: mask canvas is {mw}x{mh}, image is {p.width}x{p.height}; mask is stretched')
            parsed = [(g, [r for r in regions if _valid_region(r)]) for g, regions in parsed]

            samples = []
            cache = {}
            for common, regions in parsed:
                ctxs = []
                for r in regions:
                    text = _EXTRA_NET_RE.sub('', r['text']).strip().strip(',')
                    if prepend and common:
                        text = f'{common}, {text}' if text else common
                    if not text:
                        continue
                    if text not in cache:
                        cache[text] = _encode(p, text)
                    ctxs.append((r, cache[text]))
                samples.append(ctxs)
            if not any(samples):
                return

            first = [r for r, _ in samples[0]]
            lora_regions = []
            if any(r['loras'] for r in first):
                lora_regions, diffusion_model = prepare_regional_loras(p, first)
                if lora_regions:
                    n = install_lora_hooks(diffusion_model, lora_regions)
                    print(f'{PREFIX} regional LoRA hooks on {n} layers')
                # Share sample 0's LoRA factors with the other samples' regions
                # (same block order) so their k/v use the right region LoRA.
                for ctxs in samples[1:]:
                    for (r, _), r0 in zip(ctxs, first):
                        r['_lora_factors'] = r0.get('_lora_factors', [])

            _state.update(active=True, samples=samples, base=base, feather=feather, lora_regions=lora_regions,
                          ramp=ramp, ramp_lora=ramp_lora, hires=False, factor=ramp_factor(0, 1, ramp))
            desc = '; '.join(
                f"RW={r['x'][0]:g}@{r['x'][1]:g} RH={r['y'][0]:g}@{r['y'][1]:g} S={r['strength']:g}"
                + (f" Z={r['z']:g}" if r.get('z', 0.0) else '')
                + (f" M={MASK_COLORS[r['m'] - 1][0]}" if r.get('mask') is not None else '')
                + (' LoRA=' + ','.join(f'{n}:{w:g}' for n, w in r['loras']) if r['loras'] else '')
                for r in first)
            ramp_desc = f' ramp={ramp * 100:g}%' + ('' if ramp_lora else ' (prompt only)') if ramp > 0 else ''
            print(f'{PREFIX} {len(first)} region(s) active: {desc} | base={base:g} feather={feather:g}{ramp_desc}')
            p.extra_generation_params['Regional Attn'] = (
                f'v{VERSION}, base={base:g}, feather={feather:g}, prepend={prepend}'
                + (f', ramp={ramp * 100:g}%, ramp_lora={ramp_lora}' if ramp > 0 else ''))
            used = {r['m']: r['mask'] for _, regions in parsed for r in regions if r.get('mask') is not None}
            if used:
                try:
                    p.extra_generation_params['Regional Attn mask'] = encode_mask_info(masks)
                except Exception as e:
                    print(f'{PREFIX} could not store mask in infotext: {e}')

        def process_before_every_sampling(self, p, *args, **kwargs):
            # Called before the first pass and again before Hires.fix. The ramp
            # only applies to the first pass; Hires keeps regions at full strength.
            if not _state['active']:
                return
            _state['hires'] = bool(getattr(p, 'is_hr_pass', False))
            _state['factor'] = ramp_factor(0, 1, _state['ramp'], _state['hires'])

        @staticmethod
        def _restore_hr_prompts(p):
            # Forge writes "Hires prompt" into the infotext whenever all_hr_prompts
            # differs from the prompt, so put the originals back before images
            # are saved (postprocess_batch runs before the infotext is built).
            restore = getattr(p, '_rgn_hr_restore', None) or {}
            hr = getattr(p, 'all_hr_prompts', None)
            for j, value in list(restore.items()):
                if hr is not None and j < len(hr):
                    hr[j] = value
            restore.clear()

        def postprocess_batch(self, p, *args, **kwargs):
            self._restore_hr_prompts(p)

        def postprocess(self, p, processed, *args):
            _reset_state()
            _drop_device_copies()
            self._restore_hr_prompts(p)
            try:
                images = list(getattr(processed, 'images', None) or [])
                first = int(getattr(processed, 'index_of_first_image', 0) or 0)
                if images:
                    tab = 'img2img' if getattr(p, 'is_img2img', False) or hasattr(p, 'init_images') else 'txt2img'
                    _last_result[tab] = images[min(first, len(images) - 1)]
            except Exception:
                pass
            restore = getattr(p, '_rgn_hr_restore', None) or {}
            for j, value in restore.items():
                if j < len(p.all_hr_prompts):
                    p.all_hr_prompts[j] = value
