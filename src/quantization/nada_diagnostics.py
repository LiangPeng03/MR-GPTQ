"""Opt-in diagnostics; no checkpoint exports or changes to default NADA."""
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .qlinear import QLinear
from .quantizer import Quantizer


def _unit_mean(v):
    v = v.detach().float()
    if not torch.isfinite(v).all() or (v < 0).any() or not (v.mean() > 0):
        raise ValueError("Invalid activation sensitivity vector")
    return v / v.mean()


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _rms_forward_and_pullback(x, norm):
    if norm is None:
        return x, lambda v: v
    gain, eps = norm
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    z = x * inv
    def pullback(v):
        u = gain * v
        return inv * (u - z * (z * u).mean(-1, keepdim=True))
    return z * gain, pullback


def _qk_pair_energy(q, k, wq, wk, cq, sq, ck, sk, qnorm=None, knorm=None):
    """Per-channel diagonal of the two separate attention-logit Jacobians.

    q and k: [pairs, heads, d] before RoPE, with KV heads repeated for GQA.
    Apply R_q^T R_k and R_k^T R_q to express partners in projection coordinates.
    Excludes cross terms, softmax and V; the 1/d factor cancels at normalization.
    """
    q, dq = _rms_forward_and_pullback(q, qnorm)
    k, dk = _rms_forward_and_pullback(k, knorm)
    k_local = dq(_rotate(_rotate(k, ck, sk), cq, -sq))
    q_local = dk(_rotate(_rotate(q, cq, sq), ck, -sk))
    # Sum outer products per head before contracting with the projection columns.
    def energy(partner, weight):
        h = partner.transpose(0, 1)
        cov = torch.bmm(h.transpose(1, 2), h)
        return (weight * torch.bmm(cov, weight)).sum((0, 1))
    return energy(k_local, wq) + energy(q_local, wk)


class QKSensitivity:
    """Calibration only: Llama or Qwen3 per-head RMSNorm with split-half RoPE."""
    def __init__(self, attn, seed):
        def norm_params(module):
            return (module.weight.detach().float(),
                    getattr(module, "variance_epsilon", attn.config.rms_norm_eps))
        self.norms = (None, None)
        if attn.config.model_type == "qwen3":
            self.norms = (norm_params(attn.q_norm), norm_params(attn.k_norm))
        self.attn = attn
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.count = 0
        self.rope = None
        self.total = None
        self.d = attn.head_dim
        self.rep = attn.num_key_value_groups
        self.wq = attn.q_proj.weight.detach().float().reshape(-1, self.d, attn.q_proj.in_features)
        self.wk = attn.k_proj.weight.detach().float().reshape(-1, self.d, attn.k_proj.in_features)
        if self.wq.shape[0] != self.rep * self.wk.shape[0]:
            raise ValueError("Invalid GQA mapping")

    def capture_rope(self, module, inputs, kwargs):
        self.rope = kwargs.get("position_embeddings")
        if self.rope is None and len(inputs) > 1:
            self.rope = inputs[1]
        if self.rope is None:
            raise ValueError("Missing calibration RoPE embeddings")

    @torch.no_grad()
    def collect(self, module, inputs):
        # q_proj receives the signed, DACC/BITR-transformed input before ABSO.
        x = inputs[0].detach()
        if x.ndim != 3 or x.shape[0] != 1 or self.rope is None:
            raise ValueError("Expected one sequence and corresponding RoPE embeddings")
        n = x.shape[1]
        cos, sin = self.rope
        self.rope = None
        cos, sin = (v.reshape(-1, self.d).float() for v in (cos, sin))
        if cos.shape[0] != n or sin.shape[0] != n:
            raise ValueError("Unexpected rotary sequence length")
        # 64 reproducible causal pairs per sequence; independent of global RNG.
        t = torch.randint(n, (64,), generator=self.generator)
        u = (torch.rand(64, generator=self.generator) * (t + 1)).long()
        t, u = t.to(x.device), u.to(x.device)
        def project(idx, fc):
            bias = None if fc.bias is None else fc.bias.float()
            return F.linear(x[0, idx].float(), fc.weight.float(), bias).reshape(-1, fc.out_features // self.d, self.d)
        q = project(t, module)
        k = project(u, self.attn.k_proj).repeat_interleave(self.rep, dim=1)
        energy = _qk_pair_energy(q, k, self.wq, self.wk.repeat_interleave(self.rep, dim=0),
                                 cos[t, None], sin[t, None], cos[u, None], sin[u, None], *self.norms)
        self.total = energy if self.total is None else self.total + energy
        self.count += 1

    def finish(self, expected):
        if self.count != expected:
            raise RuntimeError(f"QK calibration captured {self.count} sequences, expected {expected}")
        vector = _unit_mean(self.total.clamp_min(0)).cpu()
        for fc in (self.attn.q_proj, self.attn.k_proj, self.attn.v_proj):
            fc._abso_qk = vector
        print(f"[ABSO QK] layer={self.attn.layer_idx} pairs={64*self.count} "
              f"heads={self.wq.shape[0]} kv_heads={self.wk.shape[0]}", flush=True)


def _swiglu_energy(x, wg, wu, down_col_sq, bg=None, bu=None):
    """Per-channel diagonal of SwiGLU MLP output Jacobian weighted by ||W_down[:, r]||^2.

    For z_r = SiLU(a_r) * b_r with a = W_gate x, b = W_up x:
      dz_r/dx_j = (SiLU'(a_r) * b_r) * W_gate[r,j] + SiLU(a_r) * W_up[r,j].
    Returns sum_{t, r} down_col_sq[r] * (dz_{t,r}/dx_{t,j})^2, including the exact gate-up cross term.
    """
    a = F.linear(x, wg, bg)
    b = F.linear(x, wu, bu)
    sig = torch.sigmoid(a)
    g_up = a * sig
    g_gate = (sig * (1.0 + a * (1.0 - sig))) * b
    d_gg = down_col_sq * g_gate.square().sum(0)
    d_uu = down_col_sq * g_up.square().sum(0)
    d_gu = down_col_sq * (g_gate * g_up).sum(0)
    return (d_gg @ wg.square()) + (d_uu @ wu.square()) + 2.0 * (d_gu @ (wg * wu))


class SwiGLUSensitivity:
    """Calibration only: SwiGLU MLP bilinear Jacobian weighted by pre-GICS W_down column norms."""
    def __init__(self, mlp, down_col_sq, seed, layer_idx, hidden_act="silu", tokens_per_seq=256):
        if hidden_act != "silu":
            raise ValueError(f"SwiGLUSensitivity requires silu activation, got {hidden_act!r}")
        if down_col_sq is None or down_col_sq.numel() != mlp.gate_proj.out_features:
            raise ValueError("Invalid pre-transform down_proj column norm vector")
        self.mlp = mlp
        self.down_col_sq = down_col_sq.detach().float()
        self.generator = torch.Generator(device="cpu").manual_seed(seed + 10000)
        self.layer_idx = layer_idx
        self.tokens_per_seq = tokens_per_seq
        self.count = 0
        self.acc_gg = None
        self.acc_uu = None
        self.acc_gu = None

    @torch.no_grad()
    def collect(self, module, inputs):
        x = inputs[0].detach()
        flat = x.reshape(-1, x.shape[-1])
        n = flat.shape[0]
        k = min(self.tokens_per_seq, n)
        idx = torch.randint(n, (k,), generator=self.generator).to(flat.device)
        xs = flat[idx].float()
        wg = module.weight.detach().float()
        bg = None if module.bias is None else module.bias.detach().float()
        wu = self.mlp.up_proj.weight.detach().float()
        bu = None if self.mlp.up_proj.bias is None else self.mlp.up_proj.bias.detach().float()
        a = F.linear(xs, wg, bg)
        b = F.linear(xs, wu, bu)
        sig = torch.sigmoid(a)
        g_up = a * sig
        g_gate = (sig * (1.0 + a * (1.0 - sig))) * b
        gg = g_gate.square().sum(0)
        uu = g_up.square().sum(0)
        gu = (g_gate * g_up).sum(0)
        self.acc_gg = gg if self.acc_gg is None else self.acc_gg + gg
        self.acc_uu = uu if self.acc_uu is None else self.acc_uu + uu
        self.acc_gu = gu if self.acc_gu is None else self.acc_gu + gu
        self.count += 1

    @torch.no_grad()
    def finish(self, expected):
        if self.count != expected:
            raise RuntimeError(f"SwiGLU calibration captured {self.count} sequences, expected {expected}")
        wg = self.mlp.gate_proj.weight.detach().float()
        wu = self.mlp.up_proj.weight.detach().float()
        dc = self.down_col_sq.to(wg.device)
        d_gg = dc * self.acc_gg
        d_uu = dc * self.acc_uu
        d_gu = dc * self.acc_gu
        energy = (d_gg @ wg.square()) + (d_uu @ wu.square()) + 2.0 * (d_gu @ (wg * wu))
        vector = _unit_mean(energy.clamp_min(0)).cpu()
        for fc in (self.mlp.gate_proj, self.mlp.up_proj):
            fc._abso_swiglu = vector
        print(f"[ABSO SwiGLU] layer={self.layer_idx} tokens={self.tokens_per_seq*self.count} "
              f"d_ff={wg.shape[0]}", flush=True)


def validate_abso_sensitivity():
    """Compare the calibration proxy to explicit per-pair logit gradients."""
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(0)
        wq = torch.randn(9, 8, 16)
        wk = torch.randn(3, 8, 16).repeat_interleave(3, dim=0)
        x, y = (torch.randn(7, 16, requires_grad=True) for _ in range(2))
        q = torch.einsum("ti,hdi->thd", x, wq)
        k = torch.einsum("ti,hdi->thd", y, wk)
        angles = [torch.randn(7, 1, 4).repeat(1, 1, 2) for _ in range(2)]
        cq, sq, ck, sk = (angles[0].cos(), angles[0].sin(), angles[1].cos(), angles[1].sin())
        got = _qk_pair_energy(q, k, wq, wk, cq, sq, ck, sk)
        logits = (_rotate(q, cq, sq) * _rotate(k, ck, sk)).sum(-1)
        expected = torch.zeros_like(got)
        for head in range(9):
            gx, gy = torch.autograd.grad(logits[:, head].sum(), (x, y), retain_graph=True)
            expected += (gx.square() + gy.square()).sum(0)
        torch.testing.assert_close(got, expected, rtol=2e-5, atol=1e-4)
        print("ABSO QK GQA/RoPE gradient check: OK", flush=True)
        qnorm, knorm = [(torch.randn(8), 1e-6) for _ in range(2)]
        got = _qk_pair_energy(q, k, wq, wk, cq, sq, ck, sk, qnorm, knorm)
        qn = F.rms_norm(q, (8,), qnorm[0], eps=qnorm[1])
        kn = F.rms_norm(k, (8,), knorm[0], eps=knorm[1])
        logits = (_rotate(qn, cq, sq) * _rotate(kn, ck, sk)).sum(-1)
        expected = torch.zeros_like(got)
        for head in range(9):
            gx, gy = torch.autograd.grad(logits[:, head].sum(), (x, y), retain_graph=True)
            expected += (gx.square() + gy.square()).sum(0)
        torch.testing.assert_close(got, expected, rtol=2e-5, atol=1e-4)
        print("ABSO Qwen3 QK-Norm/GQA/RoPE gradient check: OK", flush=True)
        xm = torch.randn(11, 16, requires_grad=True)
        wg, wu = torch.randn(12, 16), torch.randn(12, 16)
        wd = torch.randn(10, 12)
        down_col_sq = wd.square().sum(0)
        got_m = _swiglu_energy(xm.detach(), wg, wu, down_col_sq)
        z = F.silu(F.linear(xm, wg)) * F.linear(xm, wu)
        exp_m = torch.zeros_like(got_m)
        for r in range(12):
            (gx,) = torch.autograd.grad(z[:, r].sum(), (xm,), retain_graph=True)
            exp_m += down_col_sq[r] * gx.square().sum(0)
        torch.testing.assert_close(got_m, exp_m, rtol=2e-5, atol=1e-4)
        print("ABSO SwiGLU Jacobian gradient check: OK", flush=True)


def _abso_arms(extended):
    # (name, normalized WH fraction on QKV, use WH on other projections).
    # None keeps the original uniform LSS on QKV.
    arms = [("NADA-Base", None, False), ("NADA-WH", 1., True),
            ("NADA-QK", 0., False), ("NADA-WHQK", .5, True)]
    if extended:
        arms.extend([("NADA-WHQK-QKV-only", .5, False),
                     ("NADA-WHQK-25", .25, True), ("NADA-WHQK-75", .75, True),
                     ("NADA-QK-VWH", "A4B", False),
                     ("NADA-WH-Other-only", None, True),
                     ("NADA-QK-VWH-25", ("A4B", .25), False),
                     ("NADA-QK-VWH-75", ("A4B", .75), False),
                     ("NADA-QK-VWH-OtherWH", ("A4B", .5), True)])
    return arms


def _abso_sweep_arms():
    # Ceiling, ScaleSweep (-8..+7, global_scale_max=448), QKV-only transition, and SwiGLU arms.
    # arm_id -> (method, mode, qkv_fraction, other_wh)
    #   other_wh: False (Uniform), True (all 4 non-QKV WH), "swiglu" (gate/up SwiGLU only)
    return {
        "S0": ("NADA-A16", "a16", None, False),
        "S1": ("SW-Uniform", "scalesweep_wmse", None, False),
        "S2": ("SW-WH", "scalesweep_wmse", 1., True),
        "S3": ("SW-A4", "scalesweep_wmse", .5, False),
        "S4": ("SW-A9", "scalesweep_wmse", ("A4B", .25), False),
        "S5": ("SW-A6", "scalesweep_wmse", .75, True),
        "Q0": ("NADA-QKV-WH-only", "lss_wmse", 1., False),
        "Q25": ("NADA-QKV-QK25", "lss_wmse", .75, False),
        "Q75": ("NADA-QKV-QK75", "lss_wmse", .25, False),
        "M1": ("NADA-SwiGLU-only", "lss_wmse", None, "swiglu"),
        "M2": ("NADA-QK-SwiGLU", "lss_wmse", 0., "swiglu"),
    }


def _abso_mix(wh, qk, fraction):
    if fraction == 1.:
        return wh
    if fraction == 0.:
        return qk
    return fraction * wh + (1. - fraction) * qk


@torch.no_grad()
def apply_abso_m2(model):
    """Install frozen M2 (QKV=100% QK, Gate/Up=100% SwiGLU, O/Down=Uniform) lss_wmse quantizers."""
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, QLinear)]
    if len(layers) != 7 * model.config.num_hidden_layers:
        raise RuntimeError(f"Unexpected projection count: {len(layers)}")
    cache = {}
    count = 0
    for n, layer in layers:
        original = layer.act_quantizer
        if (layer._train_mode or original is None
                or original.observer.value != "lss" or original._track_global_scale):
            raise RuntimeError(f"Expected frozen LSS activation quantizer on {n}")
        is_qkv = hasattr(layer, "_abso_qk")
        is_gate_up = hasattr(layer, "_abso_swiglu")
        if is_qkv != n.endswith((".q_proj", ".k_proj", ".v_proj")):
            raise RuntimeError(f"QK sensitivity assigned to wrong projection: {n}")
        if is_gate_up != n.endswith((".gate_proj", ".up_proj")):
            raise RuntimeError(f"SwiGLU sensitivity assigned to wrong projection: {n}")
        if not (is_qkv or is_gate_up):
            continue
        if id(original) not in cache:
            importance = _unit_mean(layer._abso_qk if is_qkv else layer._abso_swiglu)
            aq = Quantizer(bits=4, format="nvfp", granularity="group", group_size=16,
                           scale_precision="e4m3", observer="lss_wmse")
            aq.global_scale = original.global_scale.clone()
            aq._track_global_scale = False
            aq.importance = importance.to(layer.weight.device)
            cache[id(original)] = aq
        layer.act_quantizer = cache[id(original)]
        count += 1
    expected = 5 * model.config.num_hidden_layers
    if count != expected:
        raise RuntimeError(f"M2: expected {expected} weighted projections, got {count}")
    print(f"[ABSO M2] Installed bilinear weighted ABSO on {count}/{len(layers)} projections.", flush=True)


@torch.no_grad()
def run_abso_sensitivity(model, tokenizer, args):
    """One fixed-weight A0/A1/A2/A3 pilot. No model files are written."""
    from ..metrics.perplexity import compute_perplexity
    from ..utils.data_utils import get_wikitext2, get_c4_eval
    model.eval()
    root = Path(args.abso_sensitivity)
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, QLinear)]
    if len(layers) != 7 * model.config.num_hidden_layers:
        raise RuntimeError(f"Unexpected projection count: {len(layers)}")
    base = {n: m.act_quantizer for n, m in layers}
    extended = getattr(args, "abso_extended", False)
    arms = _abso_arms(extended)
    catalog = {f"A{i}": (name, "lss_wmse", fraction, other)
               for i, (name, fraction, other) in enumerate(arms)}
    catalog.update(_abso_sweep_arms())
    if getattr(args, "abso_select", None):
        selected_ids = []
        for token in (t.strip() for t in args.abso_select.split(",") if t.strip()):
            if token not in catalog:
                raise ValueError(f"Unknown ABSO arm {token!r}; valid: {sorted(catalog)}")
            if token not in selected_ids:
                selected_ids.append(token)
        if not selected_ids:
            raise ValueError("Empty --abso_select")
    else:
        selected_ids = [f"A{i}" for i in range(len(arms))]
    run_arms = [(arm_id, catalog[arm_id]) for arm_id in selected_ids]
    needs_vwh = extended or any(
        frac == "A4B" or (isinstance(frac, tuple) and frac[0] == "A4B")
        for _, (_, _, frac, _) in run_arms
    )
    needs_swiglu = any(other == "swiglu" for _, (_, _, _, other) in run_arms)
    for n, m in layers:
        if (m._train_mode or base[n].observer.value != "lss" or base[n]._track_global_scale
                or not hasattr(m, "_nada_diag_importance")):
            raise RuntimeError(f"Expected frozen ABSO and calibrated importance for {n}")
        if hasattr(m, "_abso_qk") != n.endswith((".q_proj", ".k_proj", ".v_proj")):
            raise RuntimeError(f"QK sensitivity assigned to wrong projection: {n}")
        if needs_vwh and hasattr(m, "_nada_v_wh_importance") != n.endswith((".q_proj", ".k_proj", ".v_proj")):
            raise RuntimeError(f"V-only WH sensitivity assigned to wrong projection: {n}")
        if needs_swiglu and hasattr(m, "_abso_swiglu") != n.endswith((".gate_proj", ".up_proj")):
            raise RuntimeError(f"SwiGLU sensitivity assigned to wrong projection: {n}")
    state = tensor_hash(model.state_dict().items())
    globals_hash = tensor_hash((n, q.global_scale) for n, q in base.items())
    tests = [get_wikitext2(tokenizer, args.sequence_length), get_c4_eval(tokenizer, args.sequence_length)]
    if not all(len(t) for t in tests):
        raise ValueError("Empty PPL evaluation set")
    print("[ABSO] frozen model SHA256:", state, flush=True)
    info = dict(model=args.model_name_or_path, seed=args.seed, samples=args.num_sequences,
                sequence_length=args.sequence_length, calibration_sha256=args.abso_token_hash,
                model_sha256=state, activation_global_sha256=globals_hash,
                weight_observer=args.w_observer, nada_wmse=getattr(args, "nada_wmse", None),
                qk="64 causal pairs per sequence, GQA + relative RoPE, no softmax",
                arms={arm_id: dict(method=name, mode=mode, qkv_wh_fraction=fraction, other_wh=other)
                      for arm_id, (name, mode, fraction, other) in run_arms},
                qk_norm_jacobian=model.config.model_type == "qwen3",
                eval_blocks=[len(t) for t in tests], gpu=torch.cuda.get_device_name(0),
                torch_version=torch.__version__)
    (root / "manifest.json").write_text(json.dumps(info, indent=2))
    with (root / "summary.tsv").open("x", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["arm", "method", "weighted_projections", "WKT2", "C4",
                         "delta_WKT2_vs_A0", "delta_C4_vs_A0", "delta_WKT2_vs_A1", "delta_C4_vs_A1"]
                        + (["delta_WKT2_vs_A3", "delta_C4_vs_A3"] if extended else []))
        results = {}
        try:
            for arm_id, (method, mode, fraction, other_wh) in run_arms:
                cache = {}
                count = 0
                for n, layer in layers:
                    original = base[n]
                    if mode == "a16":
                        layer.act_quantizer = None
                        continue
                    layer.act_quantizer = original
                    is_qkv = hasattr(layer, "_abso_qk")
                    is_gate_up = hasattr(layer, "_abso_swiglu")
                    if mode == "lss_wmse":
                        if is_qkv and fraction is None:
                            continue
                        if not is_qkv and not (other_wh is True or (other_wh == "swiglu" and is_gate_up)):
                            continue
                    if id(original) not in cache:
                        wh = _unit_mean(layer._nada_diag_importance)
                        if is_qkv:
                            if fraction is None:
                                importance = torch.ones_like(wh)
                            elif fraction == "A4B" or (isinstance(fraction, tuple) and fraction[0] == "A4B"):
                                if not hasattr(layer, "_nada_v_wh_importance"):
                                    raise RuntimeError(f"Missing V-only WH sensitivity for {n}")
                                v_frac = .5 if fraction == "A4B" else fraction[1]
                                vwh = _unit_mean(layer._nada_v_wh_importance)
                                importance = _abso_mix(vwh, _unit_mean(layer._abso_qk), v_frac)
                            else:
                                importance = _abso_mix(wh, layer._abso_qk, fraction)
                        elif other_wh == "swiglu" and is_gate_up:
                            importance = _unit_mean(layer._abso_swiglu)
                        else:
                            importance = wh if other_wh is True else torch.ones_like(wh)
                        q_kwargs = dict(bits=4, format="nvfp", granularity="group", group_size=16,
                                        scale_precision="e4m3", observer=mode)
                        if mode == "scalesweep_wmse":
                            q_kwargs["global_scale_max"] = 448
                        aq = Quantizer(**q_kwargs)
                        aq.global_scale = original.global_scale.clone()
                        aq._track_global_scale = False
                        aq.importance = importance.to(layer.weight.device)
                        cache[id(original)] = aq
                    layer.act_quantizer = cache[id(original)]
                    count += 1
                if mode == "a16":
                    expected = 0
                elif mode == "scalesweep_wmse":
                    expected = 7 * model.config.num_hidden_layers
                else:
                    other_count = 4 if other_wh is True else (2 if other_wh == "swiglu" else 0)
                    expected = ((3 if fraction is not None else 0)
                                + other_count) * model.config.num_hidden_layers
                if count != expected:
                    raise RuntimeError(f"{arm_id}: expected {expected} weighted projections, got {count}")
                print(f"START {arm_id} {method} weighted={count}/{len(layers)}", flush=True)
                scores = [compute_perplexity(model, data, batch_size=1) for data in tests]
                if not all(math.isfinite(v) and v > 0 for v in scores):
                    raise ValueError(f"Invalid PPL: {scores}")
                if (tensor_hash(model.state_dict().items()) != state or
                        tensor_hash((n, q.global_scale) for n, q in base.items()) != globals_hash or
                        (mode != "a16" and
                         tensor_hash((n, m.act_quantizer.global_scale) for n, m in layers) != globals_hash)):
                    raise RuntimeError("Frozen weights/transforms or global scales changed")
                results[arm_id] = scores
                def delta(key):
                    return [a - b for a, b in zip(scores, results[key])] if key in results else ["", ""]
                row = [arm_id, method, count, *scores, *delta("A0"), *delta("A1")]
                if extended:
                    row.extend(delta("A3"))
                writer.writerow(row)
                out.flush()
                print("[ABSO RESULT]", *row, flush=True)
        finally:
            for n, layer in layers:
                layer.act_quantizer = base[n]
    print("ALL ABSO ARMS DONE:", root / "summary.tsv", flush=True)


@torch.no_grad()
def run_abso_mechanism_eval(model, tokenizer, args):
    """Controlled layer-isolated downstream distortion check: Uniform vs WH vs BASO.

    Feeds identical A16 (unquantized activation, frozen WMSE-W quantized weight)
    inputs into each layer on held-out WikiText-2 and C4 validation sequences,
    measuring both control errors (raw input MSE, linear projection MSE) and
    exact full-sequence nonlinear downstream errors (causal attention logits
    MSE, softmax KL divergence, attention output MSE, SwiGLU product MSE, and
    full MLP output MSE through down_proj).
    """
    from ..utils.data_utils import get_wikitext2, get_c4_eval

    model.eval()
    root = Path(args.abso_mechanism_eval)
    blocks = list(model.model.layers)
    num_layers = len(blocks)
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, QLinear)]
    if len(layers) != 7 * num_layers:
        raise RuntimeError(f"Unexpected projection count: {len(layers)}")
    base = {n: m.act_quantizer for n, m in layers}
    for n, m in layers:
        if (m._train_mode or base[n] is None or base[n].observer.value != "lss"
                or base[n]._track_global_scale or not hasattr(m, "_nada_diag_importance")):
            raise RuntimeError(f"Expected frozen LSS quantizer and calibrated WH importance on {n}")
        if hasattr(m, "_abso_qk") != n.endswith((".q_proj", ".k_proj", ".v_proj")):
            raise RuntimeError(f"QK sensitivity mismatch on {n}")
        if hasattr(m, "_abso_swiglu") != n.endswith((".gate_proj", ".up_proj")):
            raise RuntimeError(f"SwiGLU sensitivity mismatch on {n}")

    arms = ("Uniform", "WH", "BASO")

    def make_quantizers(fc, baso_vec):
        orig = fc.act_quantizer
        dev = fc.weight.device
        q_wh = Quantizer(bits=4, format="nvfp", granularity="group", group_size=16,
                         scale_precision="e4m3", observer="lss_wmse")
        q_wh.global_scale = orig.global_scale.clone()
        q_wh._track_global_scale = False
        q_wh.importance = _unit_mean(fc._nada_diag_importance).to(dev)

        q_baso = Quantizer(bits=4, format="nvfp", granularity="group", group_size=16,
                           scale_precision="e4m3", observer="lss_wmse")
        q_baso.global_scale = orig.global_scale.clone()
        q_baso._track_global_scale = False
        q_baso.importance = _unit_mean(baso_vec).to(dev)
        return {"Uniform": orig, "WH": q_wh, "BASO": q_baso}

    qkv_qtz = [make_quantizers(b.self_attn.q_proj, b.self_attn.q_proj._abso_qk) for b in blocks]
    mlp_qtz = [make_quantizers(b.mlp.gate_proj, b.mlp.gate_proj._abso_swiglu) for b in blocks]

    n_seqs = max(1, int(getattr(args, "abso_mechanism_seqs", 16)))
    datasets_eval = [
        ("wikitext2", get_wikitext2(tokenizer, args.sequence_length)[:n_seqs]),
        ("c4", get_c4_eval(tokenizer, args.sequence_length)[:n_seqs]),
    ]
    if not all(len(d) for _, d in datasets_eval):
        raise ValueError("Empty held-out evaluation set")

    metric_keys = (
        "qkv_scale_change_pct", "qkv_x_rel_mse", "qkv_lin_rel_mse",
        "attn_logit_rel_mse", "attn_kl", "attn_out_rel_mse",
        "mlp_scale_change_pct", "mlp_x_rel_mse", "mlp_lin_rel_mse",
        "swiglu_rel_mse", "mlp_out_rel_mse",
    )

    device = next(model.parameters()).device
    causal_masks = {}

    def get_causal_mask(seq_len, dev):
        key = (seq_len, dev)
        if key not in causal_masks:
            causal_masks[key] = torch.tril(
                torch.ones((seq_len, seq_len), device=dev, dtype=torch.bool)
            )
        return causal_masks[key]

    def project_qkv(attn, x_in, cos, sin):
        seq_len = x_in.shape[1]
        d = attn.head_dim
        rep = attn.num_key_value_groups
        q_lin = F.linear(x_in, attn.q_proj.weight, attn.q_proj.bias)
        k_lin = F.linear(x_in, attn.k_proj.weight, attn.k_proj.bias)
        v_lin = F.linear(x_in, attn.v_proj.weight, attn.v_proj.bias)
        q = q_lin.view(1, seq_len, -1, d)
        k = k_lin.view(1, seq_len, -1, d)
        v = v_lin.view(1, seq_len, -1, d)
        if hasattr(attn, "q_norm"):
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        q = _rotate(q[0].transpose(0, 1).float(), cos, sin)
        k = _rotate(k[0].transpose(0, 1).float(), cos, sin)
        v = v[0].transpose(0, 1).float()
        if rep != 1:
            k = k.repeat_interleave(rep, dim=0)
            v = v.repeat_interleave(rep, dim=0)
        return q_lin.float(), k_lin.float(), v_lin.float(), q, k, v

    per_layer_rows = []
    summary_rows = []

    # Temporarily disable all activation quantizers so every block receives
    # the exact same A16 hidden states under frozen WMSE-W quantized weights.
    for _, layer in layers:
        layer.act_quantizer = None

    try:
        for ds_name, samples in datasets_eval:
            stats = [
                {
                    arm: dict(
                        qkv_changed=0, qkv_groups=0,
                        qkv_x_sse=0.0, qkv_x_ref=0.0,
                        qkv_lin_sse=0.0, qkv_lin_ref=0.0,
                        logit_sse=0.0, logit_ref=0.0,
                        kl_sum=0.0, kl_tokens=0,
                        attn_out_sse=0.0, attn_out_ref=0.0,
                        mlp_changed=0, mlp_groups=0,
                        mlp_x_sse=0.0, mlp_x_ref=0.0,
                        mlp_lin_sse=0.0, mlp_lin_ref=0.0,
                        glu_sse=0.0, glu_ref=0.0,
                        mlp_out_sse=0.0, mlp_out_ref=0.0,
                    )
                    for arm in arms
                }
                for _ in range(num_layers)
            ]
            rope_cache = [None] * num_layers
            hooks = []

            def make_rope_hook(li):
                def _hook(_mod, inputs, kwargs):
                    pe = kwargs.get("position_embeddings")
                    if pe is None and len(inputs) > 1:
                        pe = inputs[1]
                    rope_cache[li] = pe
                return _hook

            def make_qkv_hook(li, attn):
                def _hook(_mod, inputs):
                    x = inputs[0].detach()
                    pe = rope_cache[li]
                    rope_cache[li] = None
                    if pe is None or x.ndim != 3 or x.shape[0] != 1:
                        raise RuntimeError(f"Unexpected QKV hook state at layer {li}")
                    seq_len = x.shape[1]
                    d = attn.head_dim
                    cos, sin = (t.reshape(1, seq_len, d).float().to(x.device) for t in pe)
                    mask = get_causal_mask(seq_len, x.device)
                    q_lin_r, k_lin_r, v_lin_r, qr, kr, vr = project_qkv(attn, x, cos, sin)
                    x_f = x.float()
                    x_ref_sq = x_f.square().sum().item()
                    lin_ref_sq = (
                        q_lin_r.square().sum().item()
                        + k_lin_r.square().sum().item()
                        + v_lin_r.square().sum().item()
                    )
                    arm_qkv = {}
                    s_uniform = None
                    for arm in arms:
                        qtz = qkv_qtz[li][arm]
                        sc, zr = qtz.get_quantization_params(x)
                        xh = qtz(x, sc, zr)
                        st = stats[li][arm]
                        if arm == "Uniform":
                            s_uniform = sc
                        else:
                            st["qkv_changed"] += int((sc != s_uniform).sum().item())
                        st["qkv_groups"] += sc.numel()
                        st["qkv_x_sse"] += (xh.float() - x_f).square().sum().item()
                        st["qkv_x_ref"] += x_ref_sq
                        q_lin_h, k_lin_h, v_lin_h, qh, kh, vh = project_qkv(attn, xh, cos, sin)
                        st["qkv_lin_sse"] += (
                            (q_lin_h - q_lin_r).square().sum().item()
                            + (k_lin_h - k_lin_r).square().sum().item()
                            + (v_lin_h - v_lin_r).square().sum().item()
                        )
                        st["qkv_lin_ref"] += lin_ref_sq
                        arm_qkv[arm] = (qh, kh, vh)

                    n_heads = qr.shape[0]
                    scaling = attn.scaling
                    for h0 in range(0, n_heads, 8):
                        h1 = min(h0 + 8, n_heads)
                        s_ref = torch.bmm(qr[h0:h1], kr[h0:h1].transpose(1, 2)) * scaling
                        s_ref_sq = s_ref.masked_fill(~mask, 0.0).square().sum().item()
                        log_p_ref = F.log_softmax(s_ref.masked_fill(~mask, float("-inf")), dim=-1)
                        p_ref = log_p_ref.exp()
                        out_ref = torch.bmm(p_ref, vr[h0:h1])
                        out_ref_sq = out_ref.square().sum().item()
                        for arm in arms:
                            qh, kh, vh = arm_qkv[arm]
                            s_hat = torch.bmm(qh[h0:h1], kh[h0:h1].transpose(1, 2)) * scaling
                            st = stats[li][arm]
                            st["logit_sse"] += (s_hat - s_ref).masked_fill(~mask, 0.0).square().sum().item()
                            st["logit_ref"] += s_ref_sq
                            log_p_hat = F.log_softmax(s_hat.masked_fill(~mask, float("-inf")), dim=-1)
                            p_hat = log_p_hat.exp()
                            kl_val = torch.where(
                                mask, p_ref * (log_p_ref - log_p_hat), torch.zeros_like(p_ref)
                            ).sum().item()
                            st["kl_sum"] += kl_val
                            st["kl_tokens"] += (h1 - h0) * seq_len
                            out_hat = torch.bmm(p_hat, vh[h0:h1])
                            st["attn_out_sse"] += (out_hat - out_ref).square().sum().item()
                            st["attn_out_ref"] += out_ref_sq
                return _hook

            def make_mlp_hook(li, mlp):
                def _hook(_mod, inputs):
                    x = inputs[0].detach()
                    x_f = x.float()
                    x_ref_sq = x_f.square().sum().item()
                    a_ref = F.linear(x, mlp.gate_proj.weight, mlp.gate_proj.bias).float()
                    b_ref = F.linear(x, mlp.up_proj.weight, mlp.up_proj.bias).float()
                    z_ref = F.silu(a_ref) * b_ref
                    y_ref = F.linear(
                        mlp.down_in_transform(z_ref.to(x.dtype)),
                        mlp.down_proj.weight, mlp.down_proj.bias,
                    ).float()
                    lin_ref_sq = a_ref.square().sum().item() + b_ref.square().sum().item()
                    glu_ref_sq = z_ref.square().sum().item()
                    mlp_ref_sq = y_ref.square().sum().item()
                    s_uniform = None
                    for arm in arms:
                        qtz = mlp_qtz[li][arm]
                        sc, zr = qtz.get_quantization_params(x)
                        xh = qtz(x, sc, zr)
                        st = stats[li][arm]
                        if arm == "Uniform":
                            s_uniform = sc
                        else:
                            st["mlp_changed"] += int((sc != s_uniform).sum().item())
                        st["mlp_groups"] += sc.numel()
                        st["mlp_x_sse"] += (xh.float() - x_f).square().sum().item()
                        st["mlp_x_ref"] += x_ref_sq
                        a_hat = F.linear(xh, mlp.gate_proj.weight, mlp.gate_proj.bias).float()
                        b_hat = F.linear(xh, mlp.up_proj.weight, mlp.up_proj.bias).float()
                        z_hat = F.silu(a_hat) * b_hat
                        y_hat = F.linear(
                            mlp.down_in_transform(z_hat.to(x.dtype)),
                            mlp.down_proj.weight, mlp.down_proj.bias,
                        ).float()
                        st["mlp_lin_sse"] += (
                            (a_hat - a_ref).square().sum().item()
                            + (b_hat - b_ref).square().sum().item()
                        )
                        st["mlp_lin_ref"] += lin_ref_sq
                        st["glu_sse"] += (z_hat - z_ref).square().sum().item()
                        st["glu_ref"] += glu_ref_sq
                        st["mlp_out_sse"] += (y_hat - y_ref).square().sum().item()
                        st["mlp_out_ref"] += mlp_ref_sq
                return _hook

            for li, block in enumerate(blocks):
                hooks.append(block.self_attn.register_forward_pre_hook(
                    make_rope_hook(li), with_kwargs=True
                ))
                hooks.append(block.self_attn.q_proj.register_forward_pre_hook(
                    make_qkv_hook(li, block.self_attn)
                ))
                hooks.append(block.mlp.gate_proj.register_forward_pre_hook(
                    make_mlp_hook(li, block.mlp)
                ))

            try:
                for si, sample in enumerate(samples):
                    model(sample.to(device))
                    if (si + 1) % 4 == 0 or si + 1 == len(samples):
                        print(f"[MECH] {ds_name} seq {si + 1}/{len(samples)}", flush=True)
            finally:
                for h in hooks:
                    h.remove()

            # Compute per-layer metrics and macro averages
            ds_layer_metrics = {arm: {k: [] for k in metric_keys} for arm in arms}
            for li in range(num_layers):
                for arm in arms:
                    st = stats[li][arm]
                    m = {
                        "qkv_scale_change_pct": 100.0 * st["qkv_changed"] / max(1, st["qkv_groups"]),
                        "qkv_x_rel_mse": st["qkv_x_sse"] / max(1e-30, st["qkv_x_ref"]),
                        "qkv_lin_rel_mse": st["qkv_lin_sse"] / max(1e-30, st["qkv_lin_ref"]),
                        "attn_logit_rel_mse": st["logit_sse"] / max(1e-30, st["logit_ref"]),
                        "attn_kl": st["kl_sum"] / max(1, st["kl_tokens"]),
                        "attn_out_rel_mse": st["attn_out_sse"] / max(1e-30, st["attn_out_ref"]),
                        "mlp_scale_change_pct": 100.0 * st["mlp_changed"] / max(1, st["mlp_groups"]),
                        "mlp_x_rel_mse": st["mlp_x_sse"] / max(1e-30, st["mlp_x_ref"]),
                        "mlp_lin_rel_mse": st["mlp_lin_sse"] / max(1e-30, st["mlp_lin_ref"]),
                        "swiglu_rel_mse": st["glu_sse"] / max(1e-30, st["glu_ref"]),
                        "mlp_out_rel_mse": st["mlp_out_sse"] / max(1e-30, st["mlp_out_ref"]),
                    }
                    for k in metric_keys:
                        ds_layer_metrics[arm][k].append(m[k])
                    per_layer_rows.append(dict(dataset=ds_name, layer=li, arm=arm, **m))

            # Aggregate summary rows + layer win counts
            means = {
                arm: {k: sum(ds_layer_metrics[arm][k]) / num_layers for k in metric_keys}
                for arm in arms
            }
            for arm in arms:
                row = dict(model=args.model_name_or_path, dataset=ds_name, arm=arm,
                           num_layers=num_layers, num_seqs=len(samples))
                for k in metric_keys:
                    row[k] = means[arm][k]
                    if k.endswith("_pct"):
                        continue
                    row[f"{k}_rel_vs_Uniform_pct"] = (
                        (means[arm][k] / means["Uniform"][k] - 1.0) * 100.0
                        if means["Uniform"][k] > 0 else 0.0
                    )
                    if arm == "BASO":
                        wins_u = sum(
                            ds_layer_metrics["BASO"][k][li] < ds_layer_metrics["Uniform"][k][li]
                            for li in range(num_layers)
                        )
                        wins_w = sum(
                            ds_layer_metrics["BASO"][k][li] < ds_layer_metrics["WH"][k][li]
                            for li in range(num_layers)
                        )
                        row[f"{k}_wins_vs_Uniform"] = f"{wins_u}/{num_layers}"
                        row[f"{k}_wins_vs_WH"] = f"{wins_w}/{num_layers}"
                    else:
                        row[f"{k}_wins_vs_Uniform"] = ""
                        row[f"{k}_wins_vs_WH"] = ""
                summary_rows.append(row)
                print(
                    f"[MECH SUMMARY] {ds_name} {arm:7s} | "
                    f"QKV_x={means[arm]['qkv_x_rel_mse']:.6e} "
                    f"QKV_lin={means[arm]['qkv_lin_rel_mse']:.6e} "
                    f"Logit={means[arm]['attn_logit_rel_mse']:.6e} "
                    f"KL={means[arm]['attn_kl']:.6e} "
                    f"AttnOut={means[arm]['attn_out_rel_mse']:.6e} | "
                    f"MLP_x={means[arm]['mlp_x_rel_mse']:.6e} "
                    f"MLP_lin={means[arm]['mlp_lin_rel_mse']:.6e} "
                    f"SwiGLU={means[arm]['swiglu_rel_mse']:.6e} "
                    f"MLPOut={means[arm]['mlp_out_rel_mse']:.6e}",
                    flush=True,
                )
            print(
                f"[MECH WINS BASO ({ds_name}, {num_layers} layers)] "
                + " | ".join(
                    f"{k}: vsU={summary_rows[-1][f'{k}_wins_vs_Uniform']} vsWH={summary_rows[-1][f'{k}_wins_vs_WH']}"
                    for k in ("qkv_x_rel_mse", "qkv_lin_rel_mse", "attn_logit_rel_mse",
                              "attn_kl", "attn_out_rel_mse", "mlp_x_rel_mse",
                              "mlp_lin_rel_mse", "swiglu_rel_mse", "mlp_out_rel_mse")
                ),
                flush=True,
            )
    finally:
        for n, layer in layers:
            layer.act_quantizer = base[n]

    (root / "manifest.json").write_text(json.dumps(dict(
        model=args.model_name_or_path, seed=args.seed,
        calibration_samples=args.num_sequences, sequence_length=args.sequence_length,
        eval_seqs_per_dataset=n_seqs, datasets=[d for d, _ in datasets_eval],
        num_layers=num_layers, qk_norm=model.config.model_type == "qwen3",
        gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
    ), indent=2))
    with (root / "per_layer.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(per_layer_rows[0]))
        writer.writeheader()
        writer.writerows(per_layer_rows)
    with (root / "summary.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)
    print("MECHANISM EVAL DONE:", root / "summary.tsv", flush=True)


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def decode_codes(packed, device):
    """Decode E2M1 nibbles; retain the exact packed bytes as the invariant."""
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6,
                          -0., -.5, -1, -1.5, -2, -3, -4, -6], device=device)
    packed = packed.to(device)
    indices = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    return table[indices].flatten(-2)


@torch.no_grad()
def refit_layer(layer, max_groups=8):
    """One sparse coordinate sweep of E4M3 scales; freeze FP4/global scale.

    Two tokens per original calibration sequence were captured. First 3/4
    sequences fit the update; the last 1/4 accept/reject the whole linear layer.
    These are internal update-validation samples, not unseen GPTQ samples.
    """
    meta = layer._nada_diag
    device, dtype = layer.weight.device, layer.weight.dtype
    codes = decode_codes(meta["codes"], device)
    scales = meta["scales"].to(device).clone()
    gamma = meta["global_scale"].to(device)
    original = layer.weight.detach().clone()
    if not torch.isfinite(gamma).all() or not (gamma > 0).all():
        raise ValueError("Invalid frozen weight global scale")
    reconstructed = (codes.reshape(*scales.shape, 16) * scales[..., None]).flatten(-2).to(dtype)
    if not torch.equal(original, reconstructed):
        raise RuntimeError("Captured FP4 codes/scales do not reconstruct the GPTQ weights exactly")

    chunks = meta["samples"]
    split = min(len(chunks) - 1, max(1, 3 * len(chunks) // 4))
    x_fit = torch.cat(chunks[:split]).to(device)
    x_val = torch.cat(chunks[split:]).to(device)
    aq = layer.act_quantizer
    if aq is None or aq.observer.value != "lss" or aq._track_global_scale:
        raise RuntimeError("Post-GPTQ refit requires original frozen ABSO/LSS")

    def inputs(x):
        s, z = aq.get_quantization_params(x)
        return aq(x, s, z).float()

    xq_fit, xq_val = inputs(x_fit), inputs(x_val)
    reference = meta["reference_weight"].to(device).float()
    fit_residual = F.linear(x_fit.float(), reference) - F.linear(xq_fit, original.float())
    val_residual = F.linear(x_val.float(), reference) - F.linear(xq_val, original.float())
    before_fit = fit_residual.square().mean().item()
    before_val = val_residual.square().mean().item()
    importance = xq_fit.square().mean(0)
    priority = ((original.float() - reference).square() * importance).reshape(
        original.shape[0], -1, 16).sum((0, 2))
    groups = priority.topk(min(max_groups, priority.numel())).indices.tolist()
    table = torch.arange(1, 127, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    changed = 0
    for group in groups:
        sl = slice(group * 16, (group + 1) * 16)
        old_block = layer.weight[:, sl].detach().clone()
        code_block = codes[:, sl]
        old_fit = F.linear(xq_fit[:, sl], old_block.float())
        basis = F.linear(xq_fit[:, sl], code_block)
        target = fit_residual + old_fit
        denominator = basis.square().sum(0)
        proposal = torch.where(denominator > 0,
                               (basis * target).sum(0) / denominator.clamp_min(1e-30),
                               scales[:, group])
        raw = (proposal * gamma).clamp(table[0], table[-1])
        upper = torch.searchsorted(table, raw.contiguous()).clamp(0, 125)
        lower = (torch.searchsorted(table, raw.contiguous(), right=True) - 1).clamp(0, 125)
        candidates = (scales[:, group], table[lower] / gamma, table[upper] / gamma)
        best_loss = fit_residual.square().sum(0)
        best_block, best_scale = old_block.clone(), scales[:, group].clone()
        for candidate in candidates[1:]:
            block = (code_block * candidate[:, None]).to(dtype)
            delta = F.linear(xq_fit[:, sl], block.float()) - old_fit
            loss = (fit_residual - delta).square().sum(0)
            improve = loss < best_loss
            best_loss = torch.where(improve, loss, best_loss)
            best_block[improve] = block[improve]
            best_scale = torch.where(improve, candidate, best_scale)
        difference = best_block.float() - old_block.float()
        fit_residual -= F.linear(xq_fit[:, sl], difference)
        val_residual -= F.linear(xq_val[:, sl], difference)
        changed += int((best_scale != scales[:, group]).sum().item())
        layer.weight[:, sl] = best_block
        scales[:, group] = best_scale

    # Verify the full output objectives rather than relying on accumulated deltas.
    after_fit = (F.linear(x_fit.float(), reference) - F.linear(xq_fit, layer.weight.float())).square().mean().item()
    after_val = (F.linear(x_val.float(), reference) - F.linear(xq_val, layer.weight.float())).square().mean().item()
    accepted = (all(math.isfinite(v) for v in (after_fit, after_val)) and changed > 0
                and after_fit <= before_fit + max(1e-9, before_fit * 1e-6)
                and after_val < before_val - max(1e-9, before_val * 1e-6))
    if accepted:
        meta["scales"] = scales.cpu()
    else:
        layer.weight.copy_(original)
    return dict(fit_before=before_fit, fit_proposed=after_fit,
                validation_before=before_val, validation_proposed=after_val,
                accepted=accepted, changed_scales=changed if accepted else 0,
                groups_tried=len(groups), fit_sequences=split,
                validation_sequences=len(chunks) - split)


@torch.no_grad()
def run_diagnostics(model, tokenizer, args):
    from ..metrics.perplexity import compute_perplexity
    from ..utils.data_utils import get_wikitext2, get_c4_eval

    output = Path(args.nada_diagnostics)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.tsv").exists():
        raise FileExistsError("Use a fresh diagnostic output directory")
    linears = [(name, module) for name, module in model.named_modules() if isinstance(module, QLinear)]
    if not linears or any(not hasattr(layer, "_nada_diag") for _, layer in linears):
        raise RuntimeError("Missing post-GPTQ diagnostic tensors")
    originals = {name: layer.act_quantizer for name, layer in linears}
    before_state = tensor_hash(model.state_dict().items())
    before_codes = tensor_hash((name, layer._nada_diag["codes"]) for name, layer in linears)
    global_hash = tensor_hash((name, aq.global_scale) for name, aq in originals.items())
    datasets = {"wikitext2": get_wikitext2(tokenizer, args.sequence_length),
                "c4": get_c4_eval(tokenizer, args.sequence_length)}
    rows, updates = [], []
    with (output / "summary.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "wikitext2_ppl", "c4_ppl",
                                "model_state_sha256", "fp4_codes_sha256", "activation_global_sha256"], delimiter="\t")
        writer.writeheader()
        handle.flush()
        try:
            for mode in ("NADA_WMSE_W_ABSO", "FIXED_W_A16", "FIXED_W_A_SCALESWEEP_WMSE", "POST_GPTQ_SCALE_ABSO"):
                for name, layer in linears:
                    layer.act_quantizer = originals[name]
                if mode == "FIXED_W_A16":
                    for _, layer in linears:
                        layer.act_quantizer = None
                elif mode == "FIXED_W_A_SCALESWEEP_WMSE":
                    shared = {}
                    for name, layer in linears:
                        old = originals[name]
                        if id(old) not in shared:
                            new = Quantizer(bits=4, format="nvfp", granularity="group", group_size=16,
                                            scale_precision="e4m3", observer="scalesweep_wmse",
                                            global_scale_max=448)
                            new.global_scale = old.global_scale.clone()
                            new._track_global_scale = False
                            new.importance = layer._nada_diag_importance.to(layer.weight.device)
                            shared[id(old)] = new
                        layer.act_quantizer = shared[id(old)]
                elif mode == "POST_GPTQ_SCALE_ABSO":
                    for name, layer in linears:
                        result = refit_layer(layer, args.nada_refit_groups)
                        updates.append(dict(layer=name, **result))
                        print("[POST_GPTQ_REFIT]", name, json.dumps(result), flush=True)
                        (output / "scale_updates.json").write_text(json.dumps(updates, indent=2))

                state_hash = tensor_hash(model.state_dict().items())
                codes_hash = tensor_hash((name, layer._nada_diag["codes"]) for name, layer in linears)
                assert codes_hash == before_codes, "FP4 codes changed"
                if mode != "POST_GPTQ_SCALE_ABSO":
                    assert state_hash == before_state, "Fixed-weight diagnostic changed model tensors"
                for name, layer in linears:
                    if layer.act_quantizer is not None:
                        assert torch.equal(layer.act_quantizer.global_scale, originals[name].global_scale)
                row = dict(method=mode, model_state_sha256=state_hash,
                           fp4_codes_sha256=codes_hash, activation_global_sha256=global_hash)
                print("START DIAGNOSTIC", mode, flush=True)
                for dataset, data in datasets.items():
                    row[dataset + "_ppl"] = compute_perplexity(model, data, batch_size=1)
                assert tensor_hash((name, aq.global_scale) for name, aq in originals.items()) == global_hash, "Original activation globals changed"
                for name, layer in linears:
                    if layer.act_quantizer is not None:
                        assert torch.equal(layer.act_quantizer.global_scale, originals[name].global_scale)
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print("[DIAGNOSTIC_RESULT]", json.dumps(row), flush=True)
        finally:
            for name, layer in linears:
                layer.act_quantizer = originals[name]
    (output / "results.json").write_text(json.dumps(dict(
        reference="nada-wmse-w, not original NADA", seed=args.seed,
        calibration_sequences=args.num_sequences, sequence_length=args.sequence_length,
        selection="calibration only; sparse one-sweep scale refit",
        refit_groups_per_layer=args.nada_refit_groups, results=rows, updates=updates), indent=2))
    print("DIAGNOSTICS DONE:", output / "summary.tsv", flush=True)


@torch.no_grad()
def validate_diagnostics(device="cuda"):
    """Small real-operator check before loading/quantizing a model."""
    from .gptq import GPTQ
    from .quant_ops import pack_fp4_to_uint8

    torch.manual_seed(0)
    kwargs = dict(bits=4, format="nvfp", granularity="group", group_size=16,
                  scale_precision="e4m3", observer="scalesweep_wmse", global_scale_max=448)
    w = torch.randn(16, 32, device=device, dtype=torch.bfloat16)
    x = torch.randn(32, 32, device=device, dtype=torch.bfloat16)
    hessian = x.float().T @ x.float() + torch.eye(32, device=device)
    outputs = []
    for export in ("", "realquant"):
        layer = torch.nn.Linear(32, 16, bias=False, device=device, dtype=torch.bfloat16)
        layer.weight.copy_(w)
        quantizer = Quantizer(**kwargs)
        quantizer.global_scale = torch.tensor([32.], device=device)
        quantizer._track_global_scale = False
        handle = GPTQ(layer, quantizer, quantization_order="activation", export_quantized_model=export)
        handle.H = hessian.clone()
        outputs.append(handle.quantize())
    assert torch.equal(outputs[0][0], outputs[1][0]), "Code capture changed GPTQ weights"
    assert torch.equal(outputs[0][2], outputs[1][2]), "Code capture changed GPTQ scales"
    quantized, codes, scales = outputs[1]
    packed = pack_fp4_to_uint8(codes).cpu()
    assert torch.equal(decode_codes(packed, device), codes.float())
    reconstructed = (codes.reshape(16, 2, 16).float() * scales[..., None]).flatten(-2).to(w.dtype)
    assert torch.equal(reconstructed, quantized), "FP4 scale reconstruction mismatch"

    aq = Quantizer(bits=4, format="nvfp", granularity="group", group_size=16,
                   scale_precision="e4m3", observer="lss")
    aq.global_scale = torch.tensor([64.], device=device)
    aq._track_global_scale = False
    layer = QLinear(32, 16, bias=False, device=device, dtype=w.dtype, act_quantizer=aq)
    layer.weight.copy_(quantized)
    layer._train_mode = False
    layer._nada_diag = dict(codes=packed, scales=scales.cpu(),
                            global_scale=torch.tensor([32.]), reference_weight=w.cpu(),
                            samples=[sample.cpu() for sample in x.reshape(8, 4, 32)])
    before_codes = tensor_hash([("codes", packed)])
    result = refit_layer(layer, max_groups=2)
    assert all(math.isfinite(result[key]) for key in
               ("fit_before", "fit_proposed", "validation_before", "validation_proposed"))
    assert tensor_hash([("codes", layer._nada_diag["codes"])]) == before_codes
    if result["accepted"]:
        assert result["validation_proposed"] < result["validation_before"]
    else:
        assert torch.equal(layer.weight, quantized), "Rejected refit did not restore weights"
    final = (decode_codes(packed, device).reshape(16, 2, 16)
             * layer._nada_diag["scales"].to(device)[..., None]).flatten(-2).to(w.dtype)
    assert torch.equal(final, layer.weight), "Updated scales do not reconstruct the same-code weights"

    sweep = Quantizer(**kwargs)
    sweep.global_scale = aq.global_scale.clone()
    sweep._track_global_scale = False
    sweep.importance = w.float().square().mean(0)
    s, z = sweep.get_quantization_params(x)
    assert torch.isfinite(sweep(x, s, z)).all()
    assert torch.equal(sweep.global_scale, aq.global_scale)
    print("DIAGNOSTIC PREFLIGHT: code capture/packing/refit/rollback/frozen globals OK", flush=True)
    print("REFIT TEST:", json.dumps(result), flush=True)
