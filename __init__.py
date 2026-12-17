"""H3 Latent Steer (experimental, cond_guide mode only).

Follow pose and motion from a saved donor latent, with no VAE round trip:
- the donor's video latents ride as clean 'cond' rows at the same (t, h, w) positions as the shot being made;
- they are present only for sampling steps start_step..end_step (0-indexed, inclusive), then dropped;
- they are visible to the rest of the sequence only in `blocks`. In every other block, when hide_outside_blocks is on,
  the shot's rows attend to everything except the donor rows (the donor rows still attend to everything, so they stay
  in distribution for a later visible block; after the last visible block their output is left at zero).

Design: a Gemini model design review, 2026-12-16. Built on the patterns of roycho87's Geiru Context Suite
(https://github.com/roycho87, u/roychodraws): the step lookup and model_function_wrapper chaining of clown_keyframe.py,
and the per-block attention patch of keystone_attention.py. Not part of that suite.
"""
import types

import torch

import comfy.model_management
import comfy.quant_ops
import node_helpers
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

try:
    from comfy.nested_tensor import NestedTensor
except Exception:  # pragma: no cover
    NestedTensor = None

WHO = "H3 Latent Steer"
_WARNED = set()


def warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[{WHO}] WARNING: {msg}")
KEY = "h3_latent_steer"
MARK = "h3_steer"


def parse_ranges(text, top):
    """'0-19', '31-33, 36', 'all' -> sorted list of ints within 0..top-1."""
    text = (text or "").strip().lower()
    if text in ("", "all"):
        return list(range(top))
    out = set()
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 0 <= i < top)


def frame_of(slot):
    """First pixel frame of video latent `slot` (latents hold 1, 4, 4, 4, 4 frames per 17-frame block)."""
    b, r = divmod(int(slot), 5)
    return 17 * b + (0 if r == 0 else 1 + 4 * (r - 1))


def video_of(latent):
    s = latent["samples"]
    if NestedTensor is not None and isinstance(s, NestedTensor):
        parts = list(s.unbind())
    elif isinstance(s, (list, tuple)):
        parts = [p["samples"] if isinstance(p, dict) else p for p in s]
    else:
        parts = [s]
    return max(parts, key=lambda t: t.ndim)


def runs(slots):
    """[0,1,2,5,10,11] -> [(0,3),(5,6),(10,12)] half-open runs of consecutive slots."""
    out, start, prev = [], None, None
    for s in slots:
        if start is None:
            start = prev = s
        elif s == prev + 1:
            prev = s
        else:
            out.append((start, prev + 1)); start = prev = s
    if start is not None:
        out.append((start, prev + 1))
    return out


def _step_wrapper(start, end, prev):
    """model_function_wrapper: outside start..end drop the donor keyframes from the payload; publish the state."""
    seen = set()
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        to = dict(c.get("transformer_options", {}) or {})
        sigmas = to.get("sample_sigmas", None)
        if sigmas is None:
            # no schedule to place this call in: keep the donor out rather than leave it on for every step
            warn_once("no_sigmas", "sampler gave no sample_sigmas; the donor is left out of every step")
            step, active = -1, False
        else:
            step = int(torch.argmin((sigmas.float().cpu() - float(t.flatten()[0])).abs()))
            active = start <= step <= end
        if step not in seen:
            seen.add(step)
            print(f"[{WHO}] step {step}: donor {'present' if active else 'absent'}")
        c2 = dict(c)
        payload = c.get("minimax_payload", None)
        if isinstance(payload, dict) and not active:
            kfs = [k for k in (payload.get("keyframes") or []) if not k.get(MARK)]
            refs = payload.get("refs") or []
            p2 = {k: v for k, v in payload.items() if k != "layout"}      # the model rebuilds the layout
            p2["keyframes"] = kfs
            p2["cond_video_latents"] = ([k["latent"] for k in kfs if k.get("latent") is not None]
                                        + [r["latent"] for r in refs if "latent" in r])
            p2["cond_audio_latents"] = ([k["audio_latent"] for k in kfs if k.get("audio_latent") is not None]
                                        + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None])
            c2["minimax_payload"] = p2
        n_steer = 0
        if isinstance(payload, dict) and active:
            n_steer = sum(1 for k in (payload.get("keyframes") or []) if k.get(MARK))
        to[KEY] = {"active": active and n_steer > 0, "n": n_steer, "step": step}
        c2["transformer_options"] = to
        if prev is None:
            return apply_model(x, t, **c2)
        return prev(apply_model, {"input": x, "timestep": t, "c": c2, "cond_or_uncond": args.get("cond_or_uncond")})
    wrapper._h3_steer = True
    wrapper._prev = prev
    return wrapper


def _donor_span(topts, n_steer):
    """(a, b) rows of the donor cond segments: the last n_steer 'cond' segments, which are contiguous."""
    layout = topts.get("minimax_h3_layout")
    if layout is None:
        warn_once("no_layout", "no MiniMax H3 layout in transformer_options; the donor is NOT hidden in any block")
        return None
    cond = [(a, b) for a, b, kind in layout.segments if kind == "cond"]
    if len(cond) < n_steer or n_steer <= 0:
        warn_once("few_cond", f"expected {n_steer} donor cond segment(s), found {len(cond)}; the donor is NOT hidden")
        return None
    mine = cond[-n_steer:]
    for (a0, b0), (a1, b1) in zip(mine, mine[1:]):
        if b0 != a1:
            warn_once("gap", "donor cond segments are not contiguous; the donor is NOT hidden")
            return None
    return mine[0][0], mine[-1][1]


def _steer_span(topts):
    state = topts.get(KEY)
    if not state or not state.get("active"):
        return None
    return _donor_span(topts, state["n"])


def _make_forward(prev, span_of, last_visible, block_idx, log):
    def forward(self, x, rope_freqs=None, transformer_options={}):
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        if isinstance(x, list):
            if span_of(topts) is not None:
                warn_once("list_input", "attention got a list input (nested batch); the donor is NOT hidden for it")
            return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        span = span_of(topts)
        if span is None:
            return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        da, db = span
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))
        q = q.transpose(0, 1).unsqueeze(0)          # [1, heads, S, dim]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        def attend(qq, kk, vv):
            o = optimized_attention(AttentionTensorContainer(qq), AttentionTensorContainer(kk),
                                    AttentionTensorContainer(vv), self.heads, preferred_attention=self.comfy_attention,
                                    mask=None, skip_reshape=True, transformer_options=transformer_options)
            return o.squeeze(0)

        out = torch.zeros((s, self.heads * self.head_dim), dtype=x.dtype, device=x.device)
        keep = torch.cat([torch.arange(0, da, device=x.device), torch.arange(db, s, device=x.device)])
        # the shot's rows (text, refs, audio, video) see everything except the donor rows
        out[keep] = attend(q[:, :, keep], k[:, :, keep], v[:, :, keep]).to(out.dtype)
        if block_idx < last_visible:
            # donor rows keep attending to everything, so they are in distribution for a later visible block
            out[da:db] = attend(q[:, :, da:db], k, v).to(out.dtype)
        if not log["done"]:
            log["done"] = True
            print(f"[{WHO}] block {block_idx}: rows {da}..{db} of {s} hidden from the shot")
        return self.out_proj(out)
    return forward


class H3LatentSteer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "donor_latent": ("LATENT", {"tooltip": "Saved clip to follow (video stream used; audio ignored)."}),
            "slots": ("STRING", {"default": "all", "tooltip": "Donor video latents to use: all, or e.g. 0,5,10,15 or 0-56."}),
            "start_step": ("INT", {"default": 0, "min": 0, "max": 999}),
            "end_step": ("INT", {"default": 2, "min": 0, "max": 999, "tooltip": "Last step (0-indexed) the donor is present."}),
            "blocks": ("STRING", {"default": "0-19", "tooltip": "Transformer blocks where the shot can see the donor."}),
            "hide_outside_blocks": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "apply"
    CATEGORY = "H3 experimental"
    DESCRIPTION = ("Experimental. A donor clip's latents guide the shot for a window of steps and a set of blocks. "
                   "Design by a Gemini model review; patterns from roycho87's Geiru Context Suite.")

    def apply(self, model, positive, donor_latent, slots, start_step, end_step, blocks, hide_outside_blocks):
        vid = video_of(donor_latent)
        if vid.ndim != 5:
            raise ValueError(f"{WHO}: donor latent has no 5-D video stream")
        slot_ids = parse_ranges(slots, vid.shape[2])
        dev = comfy.model_management.intermediate_device()
        added = []
        for a, b in runs(slot_ids):
            added.append({"resolved_frame_index": frame_of(a), "latent": vid[:, :, a:b].to(dev), MARK: True})
        keyframes = list(positive[0][1].get("minimax_keyframes", []) or []) + added
        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})

        m = model.clone()
        prev = m.model_options.get("model_function_wrapper", None)
        m.set_model_unet_function_wrapper(_step_wrapper(int(start_step), int(end_step), prev))

        dm = m.get_model_object("diffusion_model")
        h3_blocks = getattr(dm, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            raise ValueError(f"{WHO}: model doesn't look like MiniMax H3")
        visible = parse_ranges(blocks, len(h3_blocks))
        hidden = [i for i in range(len(h3_blocks)) if i not in set(visible)] if hide_outside_blocks else []
        last_visible = max(visible) if visible else -1
        log = {"done": False}
        for i in hidden:
            attn = h3_blocks[i].attn
            name = f"diffusion_model.blocks.{i}.attn.forward"
            prev_f = m.object_patches.get(name)
            if prev_f is None:
                prev_f = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(name, types.MethodType(_make_forward(prev_f, _steer_span, last_visible, i, log), attn))
        print(f"[{WHO}] donor latents {slot_ids[0]}..{slot_ids[-1]} ({len(slot_ids)} of {vid.shape[2]}, {len(added)} keyframe run(s)) "
              f"present for steps {start_step}..{end_step}; visible in {len(visible)} blocks "
              f"({blocks}), hidden in {len(hidden)}")
        return (m, positive)


NODE_CLASS_MAPPINGS = {"H3LatentSteer": H3LatentSteer}
NODE_DISPLAY_NAME_MAPPINGS = {"H3LatentSteer": "H3 Latent Steer (experimental)"}
