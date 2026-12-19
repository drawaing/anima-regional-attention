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
    'base': 0.3,
    'feather': 0.06,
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
    defaults = [True, 0.3, 0.06, True, 0, True]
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
            with gr.Accordion(f'Anima Regional Attention v{VERSION}', open=False):
                enabled = gr.Checkbox(label='사용 (문법: <rgn RW=가로시작@끝 RH=세로시작@끝 S=세기 Z=앞뒤 M=마스크> <lora:이름:가중치> ... </rgn>)', value=True)
                base = gr.Slider(label='공통 비율 (영역 안에서 공통 프롬프트가 차지하는 몫, 낮을수록 캐릭터 구분이 뚜렷)', minimum=0.0, maximum=1.0, step=0.05, value=0.3)
                feather = gr.Slider(label='경계 부드럽게 (이미지 대비 비율, 클수록 자연스럽지만 섞임)', minimum=0.0, maximum=0.15, step=0.01, value=0.06)
                prepend = gr.Checkbox(label='공통 프롬프트를 각 영역 앞에 붙이기', value=True)
                ramp = gr.Slider(label='자세 먼저 잡기 (1차 스텝 초반 몇 % 동안 영역 효과를 서서히 켬, 0 = 끔)', minimum=0, maximum=60, step=5, value=0)
                ramp_lora = gr.Checkbox(label='영역 로라도 서서히 켜기 (자세 우선, 끄면 캐릭터 특징 우선)', value=True)
                canvas_args = []
                tab = 'img2img' if is_img2img else 'txt2img'
                with gr.Accordion('영역 마스크 (M=A 빨강, B 파랑, C 초록, D 노랑, E 하늘, F 보라)', open=False):
                    gr.Markdown('1) **빈 캔버스 만들기** (현재 가로/세로 크기) 또는 **마지막 결과를 밑그림으로**. '
                                '2) 붓 색을 골라 캐릭터마다 칠하기 (**지우개** 또는 Shift를 누른 채로 지우기). '
                                '3) 프롬프트에 `<rgn M=A>` ... `</rgn>`, `<rgn M=B>` ... 처럼 쓰기. '
                                '얼굴·머리·몸통은 넉넉히, 맞닿는 곳과 배경은 비워 두기.')
                    try:
                        from modules_forge.forge_canvas.canvas import ForgeCanvas
                        canvas = ForgeCanvas(height=420, scribble_color=MASK_COLORS[0][1], scribble_width=40,
                                             scribble_alpha=55, scribble_alpha_fixed=True,
                                             scribble_softness_fixed=True, numpy=True,
                                             elem_id=f'rgn_mask_{tab}')
                        canvas_args = [canvas.background, canvas.foreground]
                        with gr.Row():
                            blank = gr.Button('빈 캔버스 만들기', size='sm')
                            # Brush opacity 0 makes Forge's canvas erase; any Brush button restores it.
                            set_alpha = ("const a = document.getElementById('scribbleAlpha_%s');"
                                         " if (a) { a.value = %d; a.dispatchEvent(new Event('input', {bubbles: true})); }"
                                         " const i = document.getElementById('scribbleIndicator_%s');"
                                         " if (i) { i.style.border = '%s'; }")
                            for letter, color, _ in MASK_COLORS:
                                btn = gr.Button(f'붓 {letter} {MASK_NAMES_KO.get(letter, "")}'.strip(), size='sm')
                                btn.click(fn=None, inputs=[], outputs=[], js=(
                                    "() => { const c = document.getElementById('scribbleColor_%s');"
                                    " if (c) { c.value = '%s'; c.dispatchEvent(new Event('input', {bubbles: true})); } "
                                    % (canvas.uuid, color.lower())
                                    + set_alpha % (canvas.uuid, 55, canvas.uuid, '1px solid') + " }"))
                            eraser = gr.Button('지우개', size='sm')
                            eraser.click(fn=None, inputs=[], outputs=[],
                                         js="() => { " + set_alpha % (canvas.uuid, 0, canvas.uuid, '2px dotted') + " }")
                        guide = gr.Button('마지막 결과를 밑그림으로', size='sm')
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

                        blank.click(fn=_blank, inputs=[hidden_w, hidden_h], outputs=[canvas.background, canvas.foreground], js=read_size)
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
