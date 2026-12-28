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
Z takes its share first and lower Z regions get only what is left; boxes made in
the UI are layered by their stacking order unless the prompt sets Z), M is a
position made in the UI (A=red, B=blue, C=green, D=yellow, E=cyan, F=magenta, or
1..6): a box or a painted mask colour, whichever tab is open. The region then
follows that shape (intersected with RW/RH when they are also given). The blocks are removed from the global prompt. Because the tag
has no ':' right after the name, Forge's extra-network parser ignores it.
"""

import glob
import os
import re
import threading
import traceback
import weakref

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
DEFAULT_BASE = 0.15  # share of the common prompt inside regions
DEFAULT_FEATHER = 0.02  # edge blur, share of the long side
# Forge remembers slider values in ui-config.json by label, so changed defaults
# would never reach people who already have the extension. This invisible label
# suffix makes a new key; add one more space whenever the defaults change.
DEFAULTS_KEY = ' '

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
            'z_set': 'Z' in opts,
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


def parse_layout(text):
    """UI position state -> (mode, {slot: ((x0, x1), (y0, y1))}).

    'box A=0@0.5/0@1 B=0.5@1/0@1' or 'mask ...': the open tab, then every box as
    RW/RH ranges, from back to front. The infotext holds the same string without
    the leading mode.
    """
    mode, boxes = 'box', {}
    for part in str(text or '').strip().strip('"').split():
        if part in ('box', 'mask'):
            mode = part
            continue
        name, _, ranges = part.partition('=')
        slot = _parse_mask_slot(name)
        rw, _, rh = ranges.partition('/')
        if not slot or not _RANGE_RE.match(rw) or not _RANGE_RE.match(rh):
            continue
        try:
            x, y = _parse_range(rw), _parse_range(rh)
        except ValueError:
            continue
        if x[1] > x[0] and y[1] > y[0]:
            boxes.pop(slot, None)  # a repeated letter counts where it comes last
            boxes[slot] = (x, y)
    return mode, boxes


def format_boxes(boxes):
    """{slot: ((x0, x1), (y0, y1))} -> 'A=0@0.5/0@1 B=0.5@1/0@1' (no commas, so infotext stays plain)."""
    return ' '.join(f'{MASK_COLORS[slot - 1][0]}={x[0]:g}@{x[1]:g}/{y[0]:g}@{y[1]:g}'
                    for slot, (x, y) in boxes.items())


def _intersect(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, max(lo, hi))


def layout_from_info(params):
    """Infotext -> position state for the UI, or None to leave it alone."""
    if not isinstance(params, dict):
        return None
    if params.get('Regional Attn boxes'):
        boxes = parse_layout(params['Regional Attn boxes'])[1]
        return f'box {format_boxes(boxes)}' if boxes else None
    return 'mask' if params.get('Regional Attn mask') else None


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


def _smooth_upscale_labels(labels, h, w, sigma=1.2):
    """Small label map -> [h, w] label map with round edges instead of blocks.

    Each label is blurred by `sigma` cells and enlarged on its own, then every
    pixel takes the strongest one, so colours never mix into a third.
    """
    import numpy as np
    small = torch.from_numpy(labels.astype(np.int64))
    d = torch.arange(-5, 6, dtype=torch.float32)
    k = torch.exp(-d ** 2 / (2.0 * sigma ** 2))
    k = (k[:, None] * k[None, :] / k.sum() ** 2)[None, None]
    best = full = None
    for i in small.unique().tolist():
        m = (small == i).float()[None, None]
        m = torch.nn.functional.conv2d(torch.nn.functional.pad(m, (5,) * 4, mode='replicate'), k)
        m = torch.nn.functional.interpolate(m, size=(h, w), mode='bilinear', align_corners=False)[0, 0]
        if best is None:
            best, full = m, torch.full((h, w), i, dtype=torch.uint8)
        else:
            win = m > best
            full[win] = i
            best = torch.maximum(best, m)
    return full.numpy()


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
    full = _smooth_upscale_labels(labels, h, w)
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
# A character turns into someone else when their head lands outside their region,
# and a new picture never puts it exactly where the old one did.
# Auto mask: head sizes around each head that go to the nearest head, taken from
# empty background and from other people's bodies (more there would mix clothes).
AUTO_HEAD_ZONE = 1.4
AUTO_HEAD_ZONE_BODY = 0.8
# Auto box: head sizes of room kept above and beside each head.
AUTO_HEAD_ROOM = (0.75, 0.3)
# Auto box: bodies overlapping sideways by at most this share of the narrower one
# stand apart, so their boxes meet between them instead of overlapping.
AUTO_APART = 0.25
# Someone carrying a friend on their back, in head sizes: how much lower their
# head is at least, how far it is from the middle of both bodies at most, and how
# wide a torso is kept for them.
AUTO_CARRY_DROP = 0.25
AUTO_CARRY_OFF = 0.8
AUTO_CARRY_TORSO = 1.2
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


def missing_auto_models(groups=(AUTO_FACE_MODELS, AUTO_PERSON_MODELS, AUTO_BODY_MODELS, AUTO_SAM_MODELS)):
    """Names in AUTO_DOWNLOADS not found anywhere find_yolo_model looks."""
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


_sam_lock = threading.Lock()


def _sam(path):
    model = _yolo_cache.get(path)
    if model is None:
        _yolo_offline()
        from ultralytics import SAM
        model = _yolo_cache[path] = SAM(path)
    return model


def has_ultralytics():
    import importlib.util
    return importlib.util.find_spec('ultralytics') is not None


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
    try:
        # The predictor keeps its prompts between calls: two runs at once would
        # take each other's and segment the whole picture instead.
        with _sam_lock:
            for box, pts, lab in zip(prompts, points, labels):
                predictor = getattr(model, 'predictor', None)
                if predictor is not None:
                    # Left on when a run dies halfway; every later call would fail.
                    predictor.segment_all = False
                    predictor.prompts = {}
                res = model(bgr, bboxes=[box], points=[pts], labels=[lab], verbose=False)[0]
                masks.append(res.masks.data.cpu().numpy().any(0) if res.masks is not None else np.zeros((H, W), bool))
    except Exception:
        # SAM only refines the split: go on without it, with a fresh one next time.
        print(f'{PREFIX} auto mask: SAM failed, going on without it')
        traceback.print_exc()
        _yolo_cache.pop(path, None)
        return {}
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


def _auto_models_for_follow():
    """Whether heads can be looked for while sampling; fetches the head model once."""
    if not has_ultralytics():
        print(f'{PREFIX} follow: ultralytics is not installed; regions stay fixed')
        return False
    missing = missing_auto_models((AUTO_FACE_MODELS,))
    if missing:
        download_auto_models(missing)
    return find_yolo_model(AUTO_FACE_MODELS) is not None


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


def _grow(mask, size):
    """`mask` widened by a disc `size` pixels across; far faster than cv2.dilate for a big disc."""
    import cv2
    import numpy as np
    if not mask.any():
        return mask
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= size / 2.0


def _claim_heads(labels, faces, empty_zone, body_zone):
    """Give the room around each head to the nearest head, in place.

    Reaches `empty_zone` head sizes over background, `body_zone` over bodies.
    """
    import numpy as np
    H, W = labels.shape
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    best = np.where(labels == 0, np.float32(empty_zone), np.float32(body_zone))
    for i, (x1, y1, x2, y2) in enumerate(faces):
        size = max(x2 - x1, y2 - y1, 1.0)
        d = np.sqrt((xs - (x1 + x2) / 2.0) ** 2 + (ys - (y1 + y2) / 2.0) ** 2) / size
        closer = d < best
        best[closer] = d[closer]
        labels[closer] = i + 1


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


def _is_headless_body(cut, heads, boxes):
    """Whether the cutout box `cut` is the body of someone whose head was found.

    The cutout model sometimes leaves a head out (fox ears, the back of a head),
    and the body alone would then count as one more person. The body box that
    fits the cutout best tells: it holds that head.
    """
    def fit(box):
        w = min(cut[2], box[2]) - max(cut[0], box[0])
        h = min(cut[3], box[3]) - max(cut[1], box[1])
        both = max(w, 0) * max(h, 0)
        areas = (cut[2] - cut[0]) * (cut[3] - cut[1]) + (box[2] - box[0]) * (box[3] - box[1])
        return both / max(areas - both, 1e-6)

    best = max((box for box, _ in boxes), key=fit, default=None)
    return best is not None and fit(best) >= 0.5 and any(_overlap_head(g, best) >= 0.6 for g in heads)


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


def _claim_torsos(labels, faces, boxes):
    """Give the torso under two stacked heads to the lower one, in place.

    Someone carrying a friend on their back stands under both heads, where the
    nearest head is often the friend's. Only for pictures of two: in a group,
    people behind a sofa or in a back row look the same but own their bodies.
    `boxes` are the detected body boxes.
    """
    if len(faces) != 2:
        return
    paired = _pair_bodies(faces, boxes)
    front = max((0, 1), key=lambda i: faces[i][1] + faces[i][3])
    h, g, body = faces[front], faces[1 - front], paired.get(front)
    if body is None:
        return
    s = max(h[2] - h[0], h[3] - h[1])
    other = paired.get(1 - front, body)
    cx = (min(body[0], other[0]) + max(body[2], other[2])) / 2.0
    if not AUTO_CARRY_DROP * s < (h[1] + h[3] - g[1] - g[3]) / 2.0 < 1.5 * s \
            or not body[0] < (g[0] + g[2]) / 2.0 < body[2] \
            or abs(cx - (h[0] + h[2]) / 2.0) > AUTO_CARRY_OFF * s:
        return  # side by side, or dancing: the bodies stand apart
    half = AUTO_CARRY_TORSO * s / 2.0
    part = labels[int(h[3]):int(body[3]) + 1, max(int(cx - half), 0):int(cx + half) + 1]
    part[part == 2 - front] = front + 1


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

    # Body boxes tell which way each person lies (anime person detector).
    boxes = []
    body_path = find_yolo_model(AUTO_BODY_MODELS)
    if body_path is not None:
        bres = _yolo(body_path)(bgr, conf=0.3, verbose=False)[0]
        boxes = list(zip(bres.boxes.xyxy.cpu().numpy().tolist(), bres.boxes.conf.cpu().numpy().tolist()))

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
        if _is_headless_body((xs.min(), ys.min(), xs.max(), ys.max()), found, boxes):
            continue
        cx, cy, half = float(xs.mean()), float(ys.mean()), area ** 0.5 / 6.0
        standins.append(((cx - half, cy - half, cx + half, cy + half), m))
    faces += [b for b, _ in standins]
    if not faces:
        return rgb, None, '얼굴을 찾지 못했어요. 직접 지정해 주세요.'
    faces = sorted(faces, key=size, reverse=True)[:max_regions]
    faces.sort(key=lambda b: center(b)[0])  # A, B, C ... from the left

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
        person = _grow(person, g)
        owned = {i: (m, np.ones((H, W), bool) if i in sam_only else _grow(m, g))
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
    _claim_torsos(labels, faces, [box for box, _ in boxes])
    if AUTO_SMOOTH > 0:
        # Round everything into soft blobs, like a quick hand-painted mask:
        # each pixel takes whichever label (or empty) dominates around it.
        ks = max(3, int(max(H, W) * AUTO_SMOOTH)) | 1
        votes = [cv2.GaussianBlur((labels == i).astype(np.float32), (ks, ks), 0) for i in range(len(faces) + 1)]
        labels = np.argmax(np.stack(votes), 0).astype(np.uint8)
    _claim_heads(labels, faces, AUTO_HEAD_ZONE, AUTO_HEAD_ZONE_BODY)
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


def _heads(res, min_size=AUTO_MIN_FACE):
    """Detected heads, most confident first, without doubles and background extras."""
    found = []
    # The head model sometimes boxes a head twice, once with its horns or hat.
    for b, _ in sorted(zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()),
                       key=lambda bc: -bc[1]):
        if all(_overlap(b, k) < 0.6 for k in found):
            found.append(b)
    big = max((max(b[2] - b[0], b[3] - b[1]) for b in found), default=0)
    return [b for b in found if max(b[2] - b[0], b[3] - b[1]) >= min_size * big]


def _pair_bodies(heads, bodies):
    """Map head index -> body box, also when boxes hold several heads.

    Someone hugging a friend from behind has both heads in their box: each
    head goes to the box it sits at the top middle of.
    """
    pairs = []
    for i, h in enumerate(heads):
        for j, b in enumerate(bodies):
            if _overlap_head(h, b) >= 0.6:
                w, t = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
                off = max(h[1] - b[1], 0.0) / t + 0.3 * abs((h[0] + h[2] - b[0] - b[2]) / 2.0) / w
                pairs.append((off, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = bodies[j]
            used.add(j)
    return out


def _clear_head(box, own, other):
    """Shrink the front `box` so it leaves `other`, the head of someone behind, visible.

    Cuts the side that costs the least area while keeping its `own` head; heads
    pressed together are split halfway.
    """
    if _overlap_head(other, box) <= 0.05:
        return box
    x1, y1, x2, y2 = box
    cuts = [(max(x1, other[2]), y1, x2, y2), (x1, y1, min(x2, other[0]), y2), (x1, max(y1, other[3]), x2, y2)]
    cuts = [c for c in cuts if c[2] > c[0] and c[3] > c[1] and _overlap_head(own, c) >= 0.85]
    if cuts:
        return max(cuts, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
    a, b = (own[0] + own[2]) / 2.0, (other[0] + other[2]) / 2.0
    c, d = (own[1] + own[3]) / 2.0, (other[1] + other[3]) / 2.0
    if abs(a - b) >= abs(c - d):
        mid = (a + b) / 2.0
        return (x1, y1, min(x2, mid), y2) if a < b else (max(x1, mid), y1, x2, y2)
    mid = (c + d) / 2.0
    return (x1, max(y1, mid), x2, y2) if c > d else box


def _split_apart(heads, bodies, boxes):
    """End the boxes of people standing side by side between them, in place.

    `bodies` and `boxes` map head index -> (x1, y1, x2, y2) before and after room
    was added. Entangled people, whose bodies overlap more, keep their overlap.
    """
    for i in bodies:
        for j in bodies:
            (a, b), (p, q) = (heads[i], heads[j]), (bodies[i], bodies[j])
            if a[0] + a[2] >= b[0] + b[2] or i == j:
                continue  # i is the one on the left
            if p[2] - q[0] > AUTO_APART * min(p[2] - p[0], q[2] - q[0]) or a[2] > b[0]:
                continue
            u, v = boxes[i], boxes[j]
            if u[2] <= v[0] or min(u[3], v[3]) <= max(u[1], v[1]):
                continue
            cut = min(max((p[2] + q[0]) / 2.0, a[2]), b[0])
            boxes[i] = (u[0], u[1], min(u[2], cut), u[3])
            boxes[j] = (max(v[0], cut), v[1], v[2], v[3])


def auto_boxes(image, max_regions=MASK_SLOTS, room=0.02, edge=0.04):
    """PIL image -> ({slot: ((x0, x1), (y0, y1))} from back to front, message).

    Only the head and body detectors run; nothing is cut out, so this is much
    faster than the auto mask. Boxes may overlap: the last one is in front.
    """
    import numpy as np
    W, H = image.size
    bgr = np.ascontiguousarray(np.array(image.convert('RGB'))[..., ::-1])
    head_path, body_path = find_yolo_model(AUTO_FACE_MODELS), find_yolo_model(AUTO_BODY_MODELS)
    if head_path is None:
        return {}, '얼굴/머리 모델을 찾지 못했어요. 인터넷 연결을 확인하고 다시 눌러 주세요.'
    heads = _heads(_yolo(head_path)(bgr, conf=0.3, verbose=False)[0])
    bodies = []
    if body_path is not None:
        bodies = _yolo(body_path)(bgr, conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist()
    if not heads:
        return {}, '인물을 찾지 못했어요. 직접 지정해 주세요.'
    heads = sorted(heads, key=lambda b: (b[0] - b[2]) * (b[3] - b[1]))[:max_regions]
    heads.sort(key=lambda b: b[0] + b[2])  # A, B, C ... from the left
    paired = _pair_bodies(heads, bodies)
    # With heads close together, the lower one belongs to the person in front.
    order = sorted(range(len(heads)), key=lambda i: heads[i][1] + heads[i][3])
    boxes, placed = {}, {}
    for rank, i in enumerate(order):
        h = heads[i]
        s = max(h[2] - h[0], h[3] - h[1])
        cx = (h[0] + h[2]) / 2.0
        b = paired.get(i) or (cx - s, h[1], cx + s, h[1] + 6.0 * s)
        top, side = (k * s for k in AUTO_HEAD_ROOM)
        b = (min(b[0] - room * W, h[0] - side), min(b[1] - room * H, h[1] - top),
             max(b[2] + room * W, h[2] + side), max(b[3], h[3]) + room * H)
        for k in order[:rank]:
            b = _clear_head(b, h, heads[k])
        placed[i] = b
    _split_apart(heads, paired, placed)
    for i, b in placed.items():
        sides = []
        for lo, hi in ((b[0] / W, b[2] / W), (b[1] / H, b[3] / H)):
            sides.append((0.0 if lo < edge else round(lo, 3), 1.0 if hi > 1.0 - edge else round(hi, 3)))
        boxes[i + 1] = tuple(sides)
    return boxes, f'{len(boxes)}명 인식'


def _image_to_url(image, long_side=1536):
    """PIL image -> JPEG data URL for the backdrop of the box editor."""
    import base64
    from io import BytesIO
    image = image.convert('RGB')
    image.thumbnail((long_side, long_side))
    buf = BytesIO()
    image.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _image_from_url(url):
    import base64
    from io import BytesIO

    from PIL import Image
    head, _, data = str(url or '').partition(',')
    if not head.startswith('data:image/') or not data:
        return None
    return Image.open(BytesIO(base64.b64decode(data))).convert('RGB')


_INFO_RE = re.compile(r'(base|feather|prepend|follow)=([^,\s%]+)')


def info_settings(params):
    """Parse the 'Regional Attn' infotext value back into UI values (or None)."""
    text = params.get('Regional Attn') if isinstance(params, dict) else None
    if not text:
        return None
    found = dict(_INFO_RE.findall(str(text)))
    out = {'enabled': True}
    for k in ('base', 'feather'):
        if k in found:
            try:
                out[k] = float(found[k])
            except ValueError:
                pass
    if 'prepend' in found:
        out['prepend'] = found['prepend'] == 'True'
    out['follow'] = found.get('follow') == 'True'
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
# Following people: regions move to where the picture puts each head
# ---------------------------------------------------------------------------

# Parts of the sampling at which regions are moved. Heads show in the preview
# from about a quarter on, while characters can still change.
FOLLOW_AT = (0.25, 0.36)
FOLLOW_UNTIL = 0.5  # no first move later than this
FOLLOW_CELL = 8  # pixels per cell of the maps used here


def region_labels(regions, H, W):
    """uint8 [H, W]: 0 = common prompt only, i + 1 = region i, the front one on overlaps."""
    import numpy as np
    shares = torch.stack(layered_shares([_region_rect(r, H, W, 0.0, 'cpu') for r in regions],
                                        [float(r.get('z', 0.0)) for r in regions]))
    best, index = shares.max(0)
    return np.where(best.numpy() > 0.25, index.numpy() + 1, 0).astype(np.uint8)


def match_heads(labels, heads, n):
    """Head index for each of `n` regions, with the spot each head was expected at.

    A region expects its head at its top. None when a head is missing or a
    region has no place of its own.
    """
    import itertools
    import numpy as np
    if len(heads) < n:
        return None
    heads = sorted(heads, key=lambda b: (b[0] - b[2]) * (b[3] - b[1]))[:max(n, 7)]
    size = float(np.mean([max(b[2] - b[0], b[3] - b[1]) for b in heads[:n]]))
    spots = []
    for i in range(n):
        ys, xs = np.nonzero(labels == i + 1)
        if not len(ys):
            return None
        top = int(ys.min())
        spots.append((float(xs[ys <= top + size].mean()), top + size / 2.0, top))
    centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in heads]
    cost = [[(x - cx) ** 2 + (y - cy) ** 2 for cx, cy in centers] for x, y, _ in spots]
    order = min(itertools.permutations(range(len(heads)), n), key=lambda o: sum(cost[i][k] for i, k in enumerate(o)))
    return [heads[k] for k in order], spots


def follow_labels(labels, heads, zs):
    """`labels` with every region moved along with its head, or None when unsure.

    `heads` are boxes in cells, in any order; `zs` is each region's layer.
    """
    import numpy as np
    n = len(zs)
    found = match_heads(labels, heads, n)
    if found is None:
        return None
    heads, spots = found
    H, W = labels.shape
    out = labels.copy()
    for i in sorted(range(n), key=lambda k: zs[k]):  # front regions last
        b, (x, y, top) = heads[i], spots[i]
        dx = int(round((b[0] + b[2]) / 2.0 - x))
        # A region from the top edge down says nothing about the head's height.
        dy = 0 if top == 0 else int(round((b[1] + b[3]) / 2.0 - y))
        ys, xs = np.nonzero(labels == i + 1)
        ys, xs = ys + dy, xs + dx
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        out[ys[ok], xs[ok]] = i + 1
    _claim_heads(out, heads, AUTO_HEAD_ZONE, AUTO_HEAD_ZONE_BODY)
    return out


def _find_heads(image, H, W):
    """Head boxes in cells of an [H, W] map, from a small blurry preview."""
    import numpy as np
    path = find_yolo_model(AUTO_FACE_MODELS)
    if path is None:
        return []
    image = image.convert('RGB').resize((W * FOLLOW_CELL, H * FOLLOW_CELL))
    bgr = np.ascontiguousarray(np.array(image)[..., ::-1])
    return [[v / FOLLOW_CELL for v in b] for b in _heads(_yolo(path)(bgr, conf=0.2, verbose=False)[0])]


def _follow_step(params):
    """Sampler callback: move the regions once heads can be seen."""
    follow = _state.get('follow')
    if not _state['active'] or not follow or not follow['at']:
        return
    done = params.sampling_step / max(int(params.total_sampling_steps or 0), 1)
    if done < follow['at'][0]:
        return
    if done > FOLLOW_UNTIL and not follow['moved']:
        print(f'{PREFIX} follow: did not find everyone in time; regions stay where they were')
        follow['at'] = []
        return
    try:
        from modules.sd_samplers_common import approximation_indexes, sample_to_image
        regions = [r for r, _ in _state['samples'][0]]
        H, W = follow['size']
        image = sample_to_image(params.x, 0, approximation_indexes.get('RGB', 2))
        heads = _find_heads(image, H, W)
        labels = follow_labels(follow['labels'], heads, follow['z'])
        if labels is None:
            return  # try again on the next step
        for i, region in enumerate(regions):
            region.update(x=(0.0, 1.0), y=(0.0, 1.0), z=0.0, mask=torch.from_numpy((labels == i + 1).astype('float32')))
        _mask_cache.clear()
        follow['moved'] = True
        while follow['at'] and follow['at'][0] <= done:
            follow['at'].pop(0)
        changed = (labels != follow['labels']).mean() * 100
        print(f'{PREFIX} follow: step {params.sampling_step}, {len(heads)} head(s), {changed:.0f}% of the picture changed region')
    except Exception as e:
        print(f'{PREFIX} follow failed, regions stay as they are: {type(e).__name__}: {e}')
        follow['at'] = []


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

_state = {
    'active': False,
    'samples': [],      # per batch sample: list of (region dict, context tensor)
    'base': DEFAULT_BASE,
    'feather': DEFAULT_FEATHER,
    'lora_regions': [],  # regions (sample 0) that carry LoRAs, in order
    'follow': None,      # see _follow_step
}


_tls = threading.local()
_last_result = {}  # tab -> (images of the last generation as in the gallery, index of the first real one)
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
_reported = set()       # messages of _report_broken already printed
_lora_packs = {}        # LoRA matrices on the GPU, see _packed_loras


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
        _lora_file_cache.pop(next(iter(_lora_file_cache)))
    return factors


def _token_view(x):
    """Return x as [B, N, C] (Anima MLP gets [B, T, H, W, C])."""
    if x.ndim == 3:
        return x
    if x.ndim > 3:
        return x.reshape(x.shape[0], -1, x.shape[-1])
    return None


def _nonzero_cached(key, weights, eps=1e-4):
    """Indices and values of weights > eps, cached (nonzero() syncs the GPU)."""
    hit = _mask_cache.get(key)
    if hit is None:
        idx = (weights > eps).nonzero().squeeze(1)
        hit = (idx, weights.index_select(0, idx)) if idx.numel() else (None, None)
        _mask_cache[key] = hit
    return hit


def _pack_loras(module_name, regions, device, dtype):
    """Every LoRA of `regions` on one module as a single pair of matrices, or None.

    Returns (down [R, in], up [R, out] with scale and weight applied, ranks),
    where `ranks` is ((region index, rank), ...) and R their sum.
    """
    downs, ups, ranks = [], [], []
    for i, region in enumerate(regions):
        for lora in region.get('_lora_factors', ()):
            f = lora['factors'].get(module_name)
            if f is None:
                continue
            down, up, scale = f
            downs.append(down.to(device=device, dtype=dtype))
            ups.append(up.to(device=device, dtype=dtype).t() * (scale * lora['weight']))
            ranks.append((i, down.shape[0]))
    if not downs:
        return None
    return torch.cat(downs), torch.cat(ups).contiguous(), tuple(ranks)


def _packed_loras(key, *args):
    """_pack_loras kept on the GPU until the generation or its regions change."""
    if key not in _lora_packs:
        _lora_packs[key] = _pack_loras(*args)
    return _lora_packs[key]


def _rank_weights(ranks, T, H, W, device, dtype):
    """[1, N, R]: how much each token takes from each rank, i.e. its region's LoRA mask."""
    key = ('lora', T, H, W, str(device), dtype, ranks)
    weights = _mask_cache.get(key)
    if weights is None:
        masks = lora_masks(_state['lora_regions'], T, H, W, _state['feather'], device)
        weights = torch.cat([masks[i][:, None].expand(-1, n) for i, n in ranks], 1).to(dtype)[None]
        _mask_cache[key] = weights
    return weights


def _make_hook(module_name, kind):
    def hook(module, inputs, output):
        if not _state['active'] or not inputs or not torch.is_tensor(inputs[0]):
            return output
        x, device, dtype = inputs[0], output.device, output.dtype
        linear = torch.nn.functional.linear
        if kind == 'context':
            region = getattr(_tls, 'region', None)
            if region is None:
                return output
            pack = _packed_loras((module_name, id(region), device, dtype), module_name, [region], device, dtype)
            if pack is None:
                return output
            down, up, _ = pack
            return output + linear(linear(x.to(dtype), down), up.t())
        thw = _current_thw()
        xt = _token_view(x)
        if thw is None or xt is None or xt.shape[1] != thw[0] * thw[1] * thw[2]:
            return output
        pack = _packed_loras((module_name, None, device, dtype), module_name, _state['lora_regions'], device, dtype)
        if pack is None:
            return output
        down, up, ranks = pack
        # Masking between down and up touches only a few numbers per token;
        # cutting the tokens of each region out and back in copies whole layers.
        mid = linear(xt.to(dtype), down) * _rank_weights(ranks, *thw, device, dtype)
        out = output.reshape(xt.shape[0], xt.shape[1], -1)  # fresh Linear output; safe to add in place
        return out.baddbmm_(mid, up.expand(out.shape[0], -1, -1)).reshape(output.shape)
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
    """Cross-attention where each token mixes the common prompt with its regions' prompts.

    Same as running the layer once per prompt and blending the results, but the
    queries and the output projection do not depend on the prompt (the former)
    or are linear in it (the latter), so both run only once.
    """
    thw = _current_thw()
    options = transformer_options if isinstance(transformer_options, dict) else {}
    cond_indices, sigmas = options.get('cond_indices'), options.get('sigmas')
    if thw is None or not cond_indices or sigmas is None or x.shape[1] != thw[0] * thw[1] * thw[2]:
        return original_forward(module, x, context, rope_emb=rope_emb, transformer_options=transformer_options)
    T, H, W = thw
    per_chunk = int(sigmas.shape[0]) if hasattr(sigmas, 'shape') and sigmas.ndim > 0 else 1
    samples = _state['samples']
    q, k, v = module.compute_qkv(x, context, rope_emb=rope_emb)
    out = module.torch_attention_op(q, k, v, transformer_options=transformer_options)
    for s_idx, region_ctx in enumerate(samples[:per_chunk]):
        # Rows are laid out chunk by chunk, each chunk holding the batch samples
        # in order, so a COND row belongs to sample (row % per_chunk).
        rows = [i for i in cond_indices if i % per_chunk == s_idx and i < x.shape[0]]
        if not region_ctx or not rows:
            continue
        key = (id(samples), s_idx, T, H, W, str(x.device))
        weights = _mask_cache.get(key)
        if weights is None:
            weights = region_weights([r for r, _ in region_ctx], T, H, W,
                                     _state['base'], _state['feather'], x.device)
            _mask_cache[key] = weights
        g_w, r_ws = weights
        idx = torch.tensor(rows, device=x.device, dtype=torch.long)
        q_rows = q.index_select(0, idx)
        blended = out.index_select(0, idx) * g_w.to(out.dtype)[None, :, None]
        for j, ((region, ctx), r_w) in enumerate(zip(region_ctx, r_ws)):
            # Cross-attention queries are independent per token (no rope), so a
            # region only needs to attend for the tokens inside its own mask.
            tok, share = _nonzero_cached(('xnz',) + key + (j,), r_w)
            if tok is None:
                continue
            c_key = ('ctx',) + key + (j, context.dtype)
            c = _mask_cache.get(c_key)
            if c is None:
                c = _mask_cache[c_key] = ctx.to(device=context.device, dtype=context.dtype)
            while c.ndim < context.ndim:
                c = c.unsqueeze(1)
            c = c.expand(len(rows), *c.shape[1:])
            prev = getattr(_tls, 'region', None)
            _tls.region = region
            try:
                # Only k and v are wanted, so one token stands in for the queries.
                _, k, v = module.compute_qkv(x.index_select(0, idx)[:, :1], c, rope_emb=rope_emb)
            finally:
                _tls.region = prev
            r_out = module.torch_attention_op(q_rows.index_select(1, tok), k, v, transformer_options=transformer_options)
            blended.index_add_(1, tok, r_out * share.to(r_out.dtype)[None, :, None])
        out = out.index_copy(0, idx, blended)
    return module.output_dropout(module.output_proj(out))


def _is_broken(x):
    return not bool(torch.isfinite(x.sum(dtype=torch.float32)))


def _repair_block(run, x, anima_nn):
    """Redo a block whose output has NaN/inf, this time with PyTorch's attention.

    SageAttention computes values in fp16, which cannot hold numbers above
    65504; one overflow spreads to every pixel and the picture turns black.
    """
    if _is_broken(x):
        _report_broken('values were already broken before this block')
        return None
    from backend.attention import attention_pytorch
    previous = anima_nn.attention_function
    anima_nn.attention_function = attention_pytorch
    try:
        out = run()
    finally:
        anima_nn.attention_function = previous
    if _is_broken(out):
        _report_broken('still broken with PyTorch attention')
        return None
    _report_broken(f'fixed by redoing it with PyTorch attention instead of {getattr(previous, "__name__", previous)}')
    return out


def _report_broken(what):
    if what not in _reported:  # once per generation; this can happen at every step
        _reported.add(what)
        print(f'{PREFIX} NaN/inf in block {getattr(_tls, "block", "?")}: {what}')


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
        _tls.block = getattr(self, '_rgn_index', '?')
        try:
            out = orig_block_forward(self, x_B_T_H_W_D, *args, **kwargs)
            if _is_broken(out):
                fixed = _repair_block(lambda: orig_block_forward(self, x_B_T_H_W_D, *args, **kwargs), x_B_T_H_W_D, anima_nn)
                out = out if fixed is None else fixed
            return out
        finally:
            _tls.thw = prev

    attn_cls.forward = attn_forward
    block_cls.forward = block_forward
    attn_cls._rgn_installed = True
    _hooks_installed = True
    print(f'{PREFIX} v{VERSION} hooks installed on Anima cross-attention')
    return True


# ---------------------------------------------------------------------------
# Memory guard: black pictures, odd hires pictures
# ---------------------------------------------------------------------------

_vae_copy = {}  # {'model': weakref to the VAE model, 'weights': its good weights in RAM}
_hires = {}  # {'p': weakref to the running job, 'latent': what the VAE decoded last, 'conds': see _renew_hires_conds}


def _vae_weights(model):
    yield from model.named_parameters()
    yield from model.named_buffers()


def _vae_file_weights(shapes):
    """The weights of the selected VAE file, or None when no file has all of `shapes`."""
    try:
        from backend.utils import load_torch_file
        from modules.sd_models import model_data
        for path in model_data.forge_loading_parameters.get('additional_modules') or []:
            if not str(path).endswith('.safetensors') or os.path.getsize(path) > 1e9:
                continue  # a text encoder
            sd = load_torch_file(path)
            if all(name in sd and sd[name].shape == shape for name, shape in shapes.items()):
                return sd
    except Exception as exc:
        print(f'{PREFIX} VAE file not read, using the weights in memory instead: {type(exc).__name__}: {exc}')
    return None


def _knows_vae(model):
    known = _vae_copy.get('model')
    return known is not None and known() is model


def _remember_vae(model, works):
    """Keep good weights (about 240 MB): from the file, else of a VAE that has just worked."""
    if _knows_vae(model):
        return
    now = dict(_vae_weights(model))
    good = _vae_file_weights({name: w.shape for name, w in now.items()})
    if good is None:
        if not works:
            return
        good = now
    _vae_copy.clear()
    weights = {name: good[name].detach().to(device='cpu', dtype=w.dtype, copy=True) for name, w in now.items()}
    _vae_copy.update(model=weakref.ref(model), weights=weights)


def _restore_vae(model):
    """Put back every weight that differs from the good copy; returns what it found."""
    changed = []
    for name, w in _vae_weights(model):
        good = _vae_copy['weights'].get(name)
        if good is None or good.shape != w.shape:
            continue
        # Compared where the weight is, so nothing but the copy has to be moved.
        good = good.to(device=w.device, dtype=w.dtype, copy=True)
        if torch.equal(w, good):
            continue
        wrong = int((w != good).sum())
        changed.append(f'{name} on {w.device}: {wrong}/{w.numel()} values, {int((~torch.isfinite(w)).sum())} NaN/inf')
        # New memory rather than a write in place: the old one may be a read-only
        # file mapping, or still be written to by whatever broke it.
        w.data = good
    return changed


def _is_hires_pass():
    job = _hires.get('p')
    return bool(getattr(job() if job else None, 'is_hr_pass', False))


def _hires_difference(latent):
    """How far the latent for the hires pass is from the first pass, in percent of its contrast."""
    first = _hires.get('latent')
    if first is None or latent.ndim < 4 or first.shape[0] != latent.shape[1]:
        return None
    small = torch.nn.functional.adaptive_avg_pool2d(latent[0].float().cpu().reshape(latent.shape[1], -1, *latent.shape[-2:])[:, 0], (16, 16))
    before = torch.nn.functional.adaptive_avg_pool2d(first, (16, 16))
    return float((small - before).abs().mean() / before.std().clamp_min(1e-6)) * 100


def _guard_vae(original, step):
    def run(self, x, *args, **kwargs):
        out = original(self, x, *args, **kwargs)
        # Anima's VAE only. A broken input cannot be helped here.
        if not getattr(self, 'is_wan', False) or not torch.is_tensor(out):
            return out
        model = self.first_stage_model
        try:
            broken = _is_broken(out)
            if broken and _is_broken(x):
                print(f'{PREFIX} VAE {step}: the values were already NaN/inf before the VAE')
                return out
            _remember_vae(model, not broken)
            if not _knows_vae(model):
                print(f'{PREFIX} VAE {step} gave NaN/inf (black picture): no good copy of the VAE; restart Forge')
                return out
            # Checked after use: the weights may break while they are moved to the GPU for it.
            changed = _restore_vae(model)
            if changed:
                print(f'{PREFIX} VAE {step}: {len(changed)} weights had changed in memory and were restored: ' + '; '.join(changed[:4]))
            elif broken:
                print(f'{PREFIX} VAE {step} gave NaN/inf (black picture), but its weights are intact')
            if changed or broken:
                out = original(self, x, *args, **kwargs)
                print(f'{PREFIX} VAE {step} done again: ' + ('still NaN/inf' if _is_broken(out) else 'fixed'))
            if step == 'decode':
                if x.ndim >= 4:
                    _hires['latent'] = x[-1].detach().float().cpu().reshape(x.shape[1], -1, *x.shape[-2:])[:, 0]
            elif _is_hires_pass():
                _hires['report'] = f'VAE {"restored" if changed else "intact"}'
                difference = _hires_difference(out)
                if difference is not None:
                    _hires['report'] += f', latent {difference:.0f}% off the first pass'
            return out
        except Exception as exc:
            print(f'{PREFIX} VAE check failed: {type(exc).__name__}: {exc}')
            return out
    return run


def _cond_tensors(value):
    """Every tensor in a cached Forge conditioning, in order."""
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    elif hasattr(value, 'batch'):
        value = value.batch
    elif hasattr(value, 'schedules'):
        value = value.schedules
    return [t for v in value for t in _cond_tensors(v)] if isinstance(value, (list, tuple)) else []


_HIRES_CACHES = {'prompt': 'cached_hr_c', 'negative prompt': 'cached_hr_uc'}


def _renew_hires_conds(p):
    """Have Forge encode the hires prompts anew; it would reuse them until a prompt or LoRA changes."""
    _hires['conds'] = {}
    if not getattr(p, 'enable_hr', False):
        return
    for name, attr in _HIRES_CACHES.items():
        cache = getattr(p, attr, None)
        if isinstance(cache, list) and len(cache) >= 2 and cache[0] is not None:
            _hires['conds'][name] = (cache[0], cache[1])
            cache[0] = cache[1] = None


def _compare_hires_conds(p):
    """Says whether the stored encodings of the hires prompts were what they should have been."""
    wrong, same = [], 0
    for name, (key, old) in (_hires.pop('conds', None) or {}).items():
        cache = getattr(p, _HIRES_CACHES[name], None)
        if not cache or cache[0] != key:
            continue  # another prompt, nothing to compare
        old, new = _cond_tensors(old), _cond_tensors(cache[1])
        off = 0.0 if len(old) == len(new) else float('inf')
        for x, y in zip(old, new):
            x, y = x.float().cpu(), y.float().cpu()
            gap = float((x - y).abs().max() / y.abs().max().clamp_min(1e-6)) if x.shape == y.shape else float('inf')
            off = max(off, gap if gap == gap else float('inf'))
        if off > 0.01:
            wrong.append(f'{name} (off by {off * 100:.0f}%)')
        else:
            same += 1
    if wrong:
        return 'stored prompts were wrong and replaced: ' + ', '.join(wrong)
    return 'stored prompts fine' if same else 'prompts new'


def install_vae_guard():
    """Repair a VAE whose weights broke in memory.

    Seen now and then: from one picture to the next the VAE returns only NaN,
    which Forge saves as black, until the models are loaded again. Weights that
    are merely wrong would show in the hires pass, which encodes the picture.
    """
    try:
        from backend.patcher.vae import VAE
    except Exception:
        return
    if not getattr(VAE, '_rgn_guard', False):
        VAE._rgn_guard = True
        VAE.encode = _guard_vae(VAE.encode, 'encode')
        VAE.decode = _guard_vae(VAE.decode, 'decode')


def _reset_state():
    _state['active'] = False
    _state['samples'] = []
    _state['lora_regions'] = []
    _state['follow'] = None
    _mask_cache.clear()
    _lora_packs.clear()
    _reported.clear()
    remove_lora_hooks()
    _tls.warned = False
    _tls.region = None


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


def _layout_arg(args):
    """(mode, boxes) from the position state, after the 4 regular args."""
    return parse_layout(args[4] if len(args) > 4 else '')


def _mask_args(args):
    """(background, foreground) of the mask canvas, after the position state."""
    extra = list(args[5:7]) + [None, None]
    return extra[0], extra[1]


def _follow_arg(args):
    """The last argument, after the canvas ones (which are missing without a canvas)."""
    return len(args) > 5 and args[-1] is True


def _script_args(args):
    """(enabled, base, feather, prepend)."""
    defaults = [True, DEFAULT_BASE, DEFAULT_FEATHER, True]
    enabled, base, feather, prepend = list(args[:4]) + defaults[len(args[:4]):]
    return bool(enabled), float(base), float(feather), bool(prepend)


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

if scripts is not None:
    try:
        from modules import script_callbacks
        script_callbacks.on_cfg_after_cfg(_follow_step)
    except Exception as e:
        print(f'{PREFIX} following people is unavailable: {e}')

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
                    gr.HTML('<div class="rgn-syntax"><code>&lt;rgn M=A&gt;</code> 캐릭터 프롬프트 '
                            '<code>&lt;lora:이름:1&gt;</code> <code>&lt;/rgn&gt;</code>'
                            f'<span class="rgn-version">v{VERSION}</span></div>')
                with gr.Row():
                    base = gr.Slider(label='공통 비율' + DEFAULTS_KEY, minimum=0.0, maximum=1.0, step=0.05, value=DEFAULT_BASE,
                                     info='낮을수록 캐릭터 구분이 뚜렷해요')
                    feather = gr.Slider(label='경계 부드럽게' + DEFAULTS_KEY, minimum=0.0, maximum=0.15, step=0.01, value=DEFAULT_FEATHER,
                                        info='클수록 자연스럽지만 더 섞여요')
                with gr.Row():
                    prepend = gr.Checkbox(label='공통 프롬프트를 각 영역 앞에 붙이기', value=True)
                    follow = gr.Checkbox(label='영역이 사람 따라가기 (실험)', value=False,
                                         info='그리는 중에 얼굴을 찾아 영역을 그 자리로 옮겨요')
                canvas_args = []
                # Which tab is open and where the boxes are; written by javascript/.
                layout = gr.Textbox(value='', visible=False, label='position state', elem_id=f'rgn_layout_{tab}')
                layout.do_not_save_to_config = True
                layout.change(fn=None, js=f"() => {{ window.rgnLayout && window.rgnLayout('{tab}'); }}")
                # The gallery picture the user is looking at; filled in by the page on click.
                gallery_index = gr.Number(value=-1, visible=False)
                index_js = "typeof selected_gallery_index === 'function' ? selected_gallery_index() : -1"

                def _current_image(index):
                    images, first = _last_result.get(tab) or ([], 0)
                    index = int(index if index is not None else -1)
                    return images[index if 0 <= index < len(images) else first] if images else None

                def _auto_ready(*groups):
                    """Whether auto detection can run; fetches missing models on first use."""
                    if not has_ultralytics():
                        # Say so before fetching 175 MB of models that could not run.
                        msg = ('자동 인식에 필요한 ultralytics가 설치되지 않았어요. --skip-install을 빼고 '
                               'Forge를 다시 시작해 주세요. 그래도 안 되면 시작할 때 나온 콘솔 오류를 확인해 주세요.')
                        print(f'{PREFIX} auto mask: {msg}')
                        gr.Warning(msg)
                        return False
                    missing = missing_auto_models(*groups)
                    if missing:
                        # First use: fetch the models (about 175 MB) once.
                        print(f'{PREFIX} auto mask: downloading {", ".join(missing)}')
                        gr.Info('자동 인식 모델을 처음 한 번 받는 중이에요 (최대 약 175MB). 잠시만 기다려 주세요.')
                        failed = download_auto_models(missing)
                        if failed:
                            gr.Warning('모델 일부를 받지 못했어요. 있는 모델로 진행해요. 자세한 내용은 콘솔을 확인해 주세요.')
                    return True

                def _run_auto(img):
                    """PIL image -> (background, strokes or None), or None when it could not run."""
                    if not _auto_ready():
                        return None
                    try:
                        bg, fg, msg = auto_mask_canvas(img)
                    except Exception as e:
                        msg = f'자동 인식 실패: {type(e).__name__}: {e}'
                        print(f'{PREFIX} {msg}')
                        traceback.print_exc()
                        gr.Warning(msg)
                        return None
                    print(f'{PREFIX} auto mask: {msg}')
                    if fg is None:
                        gr.Warning(msg)
                    return bg, fg
                gr.HTML('', elem_id=f'rgn_tabs_{tab}')
                with gr.Column(elem_id=f'rgn_pane_box_{tab}'):
                    with gr.Row(elem_classes=['rgn-actions']):
                        gr.Button('빈 캔버스', size='sm', variant='secondary', elem_id=f'rgn_box_blank_{tab}')  # handled in javascript/
                        box_guide = gr.Button('현재 이미지 불러오기', size='sm', variant='secondary')
                        box_auto = gr.Button('자동 박스', size='sm', variant='secondary')
                    # Picture behind the boxes, as a data URL; only a guide, never saved.
                    backdrop = gr.Textbox(value='', visible=False, label='box backdrop', elem_id=f'rgn_backdrop_{tab}')
                    backdrop.do_not_save_to_config = True
                    backdrop.change(fn=None, js=f"() => {{ window.rgnBackdrop && window.rgnBackdrop('{tab}'); }}")

                    def _box_guide(index):
                        img = _current_image(index)
                        if img is None:
                            gr.Warning('아직 생성한 이미지가 없어요.')
                            return gr.update()
                        return _image_to_url(img)

                    def _box_auto(current, index):
                        img = _image_from_url(current) or _current_image(index)
                        if img is None:
                            gr.Warning('먼저 이미지를 한 장 생성해 주세요.')
                            return gr.update(), gr.update()
                        # The backdrop shows even when nobody is found.
                        shown = gr.update() if current else _image_to_url(img)
                        if not _auto_ready((AUTO_FACE_MODELS, AUTO_BODY_MODELS)):
                            return shown, gr.update()
                        try:
                            boxes, msg = auto_boxes(img)
                        except Exception as e:
                            boxes, msg = {}, f'자동 인식 실패: {type(e).__name__}: {e}'
                            traceback.print_exc()
                        print(f'{PREFIX} auto box: {msg}')
                        if not boxes:
                            gr.Warning(msg)
                            return shown, gr.update()
                        return shown, f'box {format_boxes(boxes)}'

                    box_guide.click(fn=_box_guide, inputs=[gallery_index], outputs=[backdrop], js=f'() => {index_js}')
                    box_auto.click(fn=_box_auto, inputs=[backdrop, gallery_index], outputs=[backdrop, layout],
                                   js=f'(b) => [b, {index_js}]')
                    gr.HTML('', elem_id=f'rgn_boxes_{tab}')
                with gr.Column(elem_id=f'rgn_pane_mask_{tab}', elem_classes=['rgn-off']):
                    try:
                        from modules_forge.forge_canvas.canvas import ForgeCanvas
                        with gr.Row(elem_classes=['rgn-actions']):
                            blank = gr.Button('빈 캔버스', size='sm', variant='secondary')
                            guide = gr.Button('현재 이미지 불러오기', size='sm', variant='secondary', elem_id=f'rgn_mask_guide_{tab}')
                            auto = gr.Button('자동 마스크', size='sm', variant='secondary', elem_id=f'rgn_mask_auto_{tab}')
                        # Colours and the eraser live in the canvas toolbar (javascript/).
                        canvas = ForgeCanvas(height=420, scribble_color=MASK_COLORS[0][1], scribble_color_fixed=True,
                                             scribble_width=40, scribble_alpha=55, scribble_alpha_fixed=True,
                                             scribble_softness_fixed=True, numpy=True, elem_id=f'rgn_mask_{tab}')
                        canvas_args = [canvas.background, canvas.foreground]
                        legend = ''.join(f'<span class="rgn-chip" style="--rgn-color:{color}">{letter}</span>'
                                         for letter, color, _ in MASK_COLORS)
                        gr.HTML(f'<div class="rgn-help">{legend}<span>캔버스에 마우스를 올리면 위쪽 도구모음에서 색과 지우개를 '
                                '고를 수 있어요 (Shift = 지우개). <b>자동 마스크</b>는 캔버스의 그림, 없으면 현재 이미지에서 '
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

                        def _guide(w, h, index):
                            import numpy as np
                            img = _current_image(index)
                            if img is None:
                                print(f'{PREFIX} no generated image yet; creating a blank canvas instead')
                                return _blank(w, h)
                            return np.array(img.convert('RGB')), None

                        def _auto(current, index):
                            import numpy as np
                            from PIL import Image
                            img = None
                            # A picture already on the canvas (dropped/uploaded or a guide) wins;
                            # a blank white canvas does not count.
                            if isinstance(current, np.ndarray) and current.ndim == 3 and current.size \
                                    and current[..., :3].min() < 250:
                                img = Image.fromarray(np.ascontiguousarray(current[..., :3]).astype(np.uint8))
                            if img is None:
                                img = _current_image(index)
                            if img is None:
                                msg = '캔버스에 그림을 넣거나 먼저 한 장 생성해 주세요.'
                                print(f'{PREFIX} auto mask: {msg}')
                                gr.Warning(msg)
                                return gr.update(), gr.update()
                            return _run_auto(img) or (gr.update(), gr.update())

                        blank.click(fn=_blank, inputs=[hidden_w, hidden_h], outputs=[canvas.background, canvas.foreground], js=read_size)
                        auto.click(fn=_auto, inputs=[canvas.background, gallery_index], outputs=[canvas.background, canvas.foreground],
                                   js=f'(b) => [b, {index_js}]')
                        guide.click(fn=_guide, inputs=[hidden_w, hidden_h, gallery_index], outputs=[canvas.background, canvas.foreground],
                                    js=f'(w, h) => [...({read_size})(w, h), {index_js}]')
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
                                    (prepend, _setting('prepend'))]
            self.infotext_fields.append((layout, lambda params: None if (v := layout_from_info(params)) is None else gr.update(value=v)))
            if canvas_args:
                self.infotext_fields += [(canvas_args[0], _mask_part(0)), (canvas_args[1], _mask_part(1))]
            self.infotext_fields.append((follow, _setting('follow')))
            return [enabled, base, feather, prepend, layout] + canvas_args + [follow]

        def process(self, p, *args):
            install_vae_guard()  # also without regions: a broken VAE stays broken
            _reset_state()
            _hires.clear()
            _hires['p'] = weakref.ref(p)
            if _is_anima(p):
                _renew_hires_conds(p)
            p._rgn_hr_restore = {}

        def process_before_every_sampling(self, p, *args, **kwargs):
            if not getattr(p, 'is_hr_pass', False) or not _is_anima(p):
                return
            print(f"{PREFIX} hires check: {_hires.pop('report', 'VAE not used')}; {_compare_hires_conds(p)}")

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
            enabled, base, feather, prepend = _script_args(args)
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
            mode, boxes = _layout_arg(args)
            uses_slot = any(r.get('m') for _, regions in parsed for r in regions)
            if uses_slot and mode == 'box':
                layer = {slot: float(i + 1) for i, slot in enumerate(boxes)}
                for _, regions in parsed:
                    # Overlaps go to the box on top, unless the prompt sets Z itself.
                    stacked = not any(r.get('z_set') for r in regions)
                    for region in regions:
                        slot = region.get('m', 0)
                        if stacked and slot in layer:
                            region['z'] = layer[slot]
                        if not slot:
                            continue
                        if slot not in boxes:
                            print(f'{PREFIX} M={MASK_COLORS[slot - 1][0]} has no box; using RW/RH rectangle only')
                            continue
                        region['x'] = _intersect(region['x'], boxes[slot][0])
                        region['y'] = _intersect(region['y'], boxes[slot][1])
                        if region['x'][1] <= region['x'][0] or region['y'][1] <= region['y'][0]:
                            print(f'{PREFIX} M={MASK_COLORS[slot - 1][0]}: box and RW/RH do not overlap; region ignored')
            elif uses_slot:
                try:
                    masks = masks_from_canvas(*_mask_args(args))
                except Exception as e:
                    print(f'{PREFIX} mask canvas unreadable: {e}')
            for _, regions in parsed:
                for region in regions:
                    slot = region.get('m', 0)
                    if not slot or mode == 'box':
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
                        if _is_broken(cache[text]):
                            print(f'{PREFIX} NaN/inf in the text encoding of a region prompt')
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

            try:
                for i, block in enumerate(p.sd_model.forge_objects.unet.model.diffusion_model.blocks):
                    block._rgn_index = i
            except Exception:
                pass  # only used in messages
            _state.update(active=True, samples=samples, base=base, feather=feather, lora_regions=lora_regions)
            follow = _follow_arg(args)
            if follow:
                # Every picture of a batch has its people elsewhere, but LoRA areas are shared.
                if len(samples) > 1:
                    print(f'{PREFIX} follow: works with batch size 1 only; use batch count instead')
                    follow = False
                elif not _auto_models_for_follow():
                    follow = False
                else:
                    size = max(p.height // FOLLOW_CELL, 1), max(p.width // FOLLOW_CELL, 1)
                    _state['follow'] = {'at': list(FOLLOW_AT), 'moved': False, 'size': size,
                                        'labels': region_labels(first, *size), 'z': [float(r['z']) for r in first]}
            desc = '; '.join(
                f"RW={r['x'][0]:g}@{r['x'][1]:g} RH={r['y'][0]:g}@{r['y'][1]:g} S={r['strength']:g}"
                + (f" Z={r['z']:g}" if r.get('z', 0.0) else '')
                + (f" M={MASK_COLORS[r['m'] - 1][0]}" if r.get('mask') is not None else '')
                + (' LoRA=' + ','.join(f'{n}:{w:g}' for n, w in r['loras']) if r['loras'] else '')
                for r in first)
            print(f'{PREFIX} {len(first)} region(s) active: {desc} | base={base:g} feather={feather:g}')
            p.extra_generation_params['Regional Attn'] = (
                f'v{VERSION}, base={base:g}, feather={feather:g}, prepend={prepend}' + (', follow=True' if follow else ''))
            if uses_slot and mode == 'box' and boxes:
                p.extra_generation_params['Regional Attn boxes'] = format_boxes(boxes)
            used = {r['m']: r['mask'] for _, regions in parsed for r in regions if r.get('mask') is not None}
            if used:
                try:
                    p.extra_generation_params['Regional Attn mask'] = encode_mask_info(masks)
                except Exception as e:
                    print(f'{PREFIX} could not store mask in infotext: {e}')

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
            self._restore_hr_prompts(p)
            try:
                images = list(getattr(processed, 'images', None) or [])
                first = int(getattr(processed, 'index_of_first_image', 0) or 0)
                if images:
                    tab = 'img2img' if getattr(p, 'is_img2img', False) or hasattr(p, 'init_images') else 'txt2img'
                    _last_result[tab] = (images, min(first, len(images) - 1))
            except Exception:
                pass
            restore = getattr(p, '_rgn_hr_restore', None) or {}
            for j, value in restore.items():
                if j < len(p.all_hr_prompts):
                    p.all_hr_prompts[j] = value
