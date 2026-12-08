"""Benchmark custom 1x-L4 W4A16/W8A16 + FP8-PLE Qwen4-35B-A3B in vLLM vs Qwen3 (vLLM) and Qwen4 (llama.cpp)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
from statistics import mean, median
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
VLLM_DIR = ROOT / "engines" / "vllm"
if str(VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(VLLM_DIR))

from long_context_quality_benchmark import (  # noqa: E402
    build_haystack_document, evaluate_quality_suite,
)
from optimization_benchmark import extract_stream_text, parse_kv_cache_tokens, sync_to_drive  # noqa: E402
from smoke_test import (  # noqa: E402
    available_port, fetch_json, log_tail, request, run_logged, save_json,
    serve_command, vllm_subprocess_env,
)
from speculative_benchmark import (  # noqa: E402
    GENERAL_PROMPTS, build_grounded_prompts, read_spec_metrics, spec_stats_delta,
)
from stream_benchmark import (  # noqa: E402
    measure_request, save_request_records, stream_request, summarize_itl, summarize_latency,
)


VLLM_NIGHTLY_INDEX = "https://wheels.vllm.ai/nightly"
SERVED_MODEL = "qwen4-35b-a3b-w4a16-l4"

TECH2WILD_REPO_ID = "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"
TECH2WILD_REVISION = "ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"
RADIXARK_NVFP4_REPO_ID = "RadixArk/Qwen4-35B-A3B-NVFP4"
RADIXARK_NVFP4_REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"

MAX_MODEL_LEN = 16896
MAX_NUM_SEQS = 16
MAX_NUM_SEQS_A100 = 32
MAX_NUM_BATCHED_TOKENS_V2 = 2048
GPU_MEMORY_UTIL = 0.94
GPU_MEMORY_UTIL_V2 = 0.985
GPU_MEMORY_UTIL_A100 = 0.92
MAX_OUTPUT_TOKENS = 256
CONCURRENCIES_DEFAULT = (1, 2, 4, 8)
L4_HOURLY_USD = 0.75
A100_HOURLY_USD_RATES = (1.80, 2.20, 2.50)
G4_BLACKWELL_HOURLY_USD_RATES = (1.70, 2.00, 2.40)

# Archived measured L4 & A100-80GB references for multi-way comparison.
ARCHIVED_L4_REFS = (
    dict(
        arm="ref_qwen3_vllm_l4",
        label="Qwen3-30B-A3B-AWQ (vLLM 0.19.1, FP8 KV, L4)",
        solo_gen_tok_s=93.2,
        solo_grounded_tok_s=91.3,
        c2_agg_tok_s=163.9,
        c4_agg_tok_s=219.2,
        c8_agg_tok_s=274.2,
        long_8k_tok_s=81.7,
        long_16k_tok_s=73.1,
        quality_passed=23,
        quality_total=24,
    ),
    dict(
        arm="ref_qwen4_llamacpp_l4",
        label="Qwen4-35B-A3B UD-IQ4_XS (llama.cpp MTP k=2, L4)",
        solo_gen_tok_s=79.7,
        solo_grounded_tok_s=85.7,
        c2_agg_tok_s=97.8,
        c4_agg_tok_s=126.3,
        c8_agg_tok_s=173.6,
        long_8k_tok_s=70.6,
        long_16k_tok_s=70.8,
        quality_passed=23,
        quality_total=24,
    ),
    dict(
        arm="ref_qwen4_vllm_l4_v2_base",
        label="Qwen4-35B-A3B Custom vLLM v2-lm8 (base, L4)",
        solo_gen_tok_s=71.90,
        solo_grounded_tok_s=71.40,
        c2_agg_tok_s=116.43,
        c4_agg_tok_s=177.18,
        c8_agg_tok_s=262.65,
        long_8k_tok_s=70.21,
        long_16k_tok_s=70.21,
        quality_passed=22,
        quality_total=24,
    ),
    dict(
        arm="ref_qwen4_vllm_l4_v2_mtp1",
        label="Qwen4-35B-A3B Custom vLLM v2-lm8 (MTP k=1 + fix, L4)",
        solo_gen_tok_s=97.72,
        solo_grounded_tok_s=103.53,
        c2_agg_tok_s=151.42,
        c4_agg_tok_s=181.09,
        c8_agg_tok_s=182.54,
        long_8k_tok_s=94.30,
        long_16k_tok_s=77.91,
        quality_passed=None,
        quality_total=None,
    ),
    dict(
        arm="ref_qwen4_vllm_a100_v2_mtp2",
        label="Qwen4-35B-A3B Custom vLLM v2-lm8 (MTP k=2 + fix, A100-80GB)",
        solo_gen_tok_s=268.49,
        solo_grounded_tok_s=313.44,
        c2_agg_tok_s=425.21,
        c4_agg_tok_s=657.62,
        c8_agg_tok_s=1010.94,
        c16_agg_tok_s=1846.86,
        long_8k_tok_s=262.11,
        long_16k_tok_s=260.74,
        quality_passed=21,
        quality_total=24,
    ),
)


def detect_vllm_serve_flags(python: Path) -> set[str]:
    """Return the subset of optional optimization CLI flags supported by the installed vLLM serve binary."""
    wanted = {
        "--mamba-ssm-cache-dtype",
        "--mamba-cache-dtype",
        "--enable-mamba-cache-stochastic-rounding",
        "--max-num-batched-tokens",
    }
    try:
        proc = subprocess.run(
            [str(python.parent / "vllm"), "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, **vllm_subprocess_env(python)},
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return {"--max-num-batched-tokens"}
    return {flag for flag in wanted if flag in help_text}


def parse_server_memory_metrics(log_path: Path) -> dict:
    """Extract exact GPU weight load, KV cache budget, block size, MTP audit, and KV error from a vLLM server.log."""
    metrics = dict(
        model_load_gib=None,
        available_kv_gib=None,
        attention_block_size=None,
        kv_cache_tokens=None,
        kv_error=None,
        mtp_audit=None,
    )
    if not log_path.is_file():
        return metrics
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m_load = re.findall(r"Model loading took ([0-9.]+) GiB memory", text)
    if m_load:
        metrics["model_load_gib"] = float(m_load[-1])
    m_kv = re.findall(r"Available KV cache memory:\s*([0-9.]+) GiB", text)
    if m_kv:
        metrics["available_kv_gib"] = float(m_kv[-1])
    m_blk = re.findall(r"Setting attention block size to (\d+) tokens", text)
    if m_blk:
        metrics["attention_block_size"] = int(m_blk[-1])
    metrics["kv_cache_tokens"] = parse_kv_cache_tokens(log_path)
    m_err = re.search(r"(ValueError: To serve at least one request[^\n]+)", text)
    if m_err:
        metrics["kv_error"] = m_err.group(1)
    m_aud = re.findall(r"\[INFERENCE_LAB_MTP_AUDIT\]\s*(\{[^\n]+\})", text)
    if m_aud:
        try:
            metrics["mtp_audit"] = json.loads(m_aud[-1])
        except Exception:
            metrics["mtp_audit"] = m_aud[-1]
    return metrics


def manage_vllm_qwen4_mtp_patch(python: Path, out: Path, *, action: str = "apply") -> dict:
    """Apply or revert our 2-file Qwen4ExpMTP weight-sharing leak fix inside isolated .venv-vllm-qwen4.

    Saves pristine `.orig` copies on first run, records exact SHA-256 hashes + unified diffs,
    and supports clean revert for controlled unpatched-vs-patched A/B verification.
    """
    if action not in ("apply", "revert"):
        raise ValueError(f"Unsupported action: {action}")
    patch_code = r"""
import difflib, hashlib, json, sys
from pathlib import Path
import vllm

action = sys.argv[1]
root = Path(vllm.__file__).resolve().parent
mtp_file = root / "models" / "qwen4_exp" / "nvidia" / "mtp.py"
eagle_file = root / "v1" / "worker" / "gpu" / "spec_decode" / "eagle" / "utils.py"
spec_file = root / "config" / "speculative.py"

def sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def ensure_orig(p: Path) -> Path:
    orig = p.with_suffix(p.suffix + ".inference_lab_orig")
    if p.is_file() and not orig.is_file():
        orig.write_bytes(p.read_bytes())
    return orig

report = {
    "action": action,
    "vllm_version": vllm.__version__,
    "mtp_patched": False,
    "eagle_utils_patched": False,
    "speculative_qwen4_moe_patched": False,
    "upstream_already_has_flag": False,
    "sha256": {},
    "unified_diff": {},
    "notes": [],
}

if mtp_file.is_file():
    mtp_orig = ensure_orig(mtp_file)
    orig_src = mtp_orig.read_text(encoding="utf-8")
    if "has_own_embed_tokens" in orig_src:
        report["upstream_already_has_flag"] = True
    if action == "revert":
        mtp_file.write_text(orig_src, encoding="utf-8")
        report["notes"].append("reverted mtp.py to stock upstream")
    else:
        src = orig_src
        anchor = "        self.config = config\n        self.model = Qwen4ExpMultiTokenPredictor(\n"
        lm_anchor = (
            "            self.lm_head = ParallelLMHead(\n"
            "                config.vocab_size,\n"
            "                config.hidden_size,\n"
            "                prefix=maybe_prefix(prefix, \"lm_head\"),\n"
            "            )\n"
        )
        lm_inject = (
            "            self.lm_head = ParallelLMHead(\n"
            "                config.vocab_size,\n"
            "                config.hidden_size,\n"
            "                quant_config=self.quant_config,\n"
            "                prefix=maybe_prefix(prefix, \"lm_head\"),\n"
            "            )\n"
        )
        new_src = src
        changed = False
        if "has_own_embed_tokens" in new_src:
            report["mtp_patched"] = True
            report["notes"].append("mtp.py already declares has_own_embed_tokens upstream")
        elif anchor in new_src:
            inject = (
                "        self.config = config\n"
                "        self.has_own_embed_tokens = bool(getattr(config, 'mtp_use_dedicated_embeddings', False))\n"
                "        self.has_own_lm_head = False\n"
                "        self.model = Qwen4ExpMultiTokenPredictor(\n"
            )
            new_src = new_src.replace(anchor, inject, 1)
            report["mtp_patched"] = True
            changed = True
        else:
            report["notes"].append("mtp.py anchor not found")
        if lm_anchor in new_src:
            new_src = new_src.replace(lm_anchor, lm_inject, 1)
            report["notes"].append("patched Qwen4ExpMTP ParallelLMHead to pass quant_config (PR #71999)")
            changed = True
        if changed:
            mtp_file.write_text(new_src, encoding="utf-8")
            report["unified_diff"]["mtp.py"] = "".join(difflib.unified_diff(
                orig_src.splitlines(keepends=True), new_src.splitlines(keepends=True),
                fromfile="a/vllm/models/qwen4_exp/nvidia/mtp.py",
                tofile="b/vllm/models/qwen4_exp/nvidia/mtp.py", n=2,
            ))
            report["notes"].append(f"patched {mtp_file}")
    report["sha256"]["mtp.py"] = sha256(mtp_file)

if eagle_file.is_file():
    eagle_orig = ensure_orig(eagle_file)
    eorig_src = eagle_orig.read_text(encoding="utf-8")
    if action == "revert":
        eagle_file.write_text(eorig_src, encoding="utf-8")
        report["notes"].append("reverted eagle/utils.py to stock upstream")
    else:
        pre_anchor = "    maybe_share_target_embed(eagle_model, draft_inner, target_inner)\n"
        eanchor = "    return eagle_model\n"
        if "# inference-lab: release freed draft embed/lm_head" in eorig_src:
            report["eagle_utils_patched"] = True
        elif eanchor in eorig_src:
            enew_src = eorig_src
            if pre_anchor in enew_src:
                pre_inject = (
                    "    _il_old_embed = getattr(draft_inner, 'embed_tokens', None)\n"
                    "    _il_old_lm_head = getattr(eagle_model, 'lm_head', None)\n"
                    "    maybe_share_target_embed(eagle_model, draft_inner, target_inner)\n"
                )
                enew_src = enew_src.replace(pre_anchor, pre_inject, 1)
            einject = (
                "    # inference-lab: release freed draft embed/lm_head & log live GPU tensor audit\n"
                "    import gc, json as _il_json\n"
                "    try:\n"
                "        _t_ptrs = {p.data_ptr() for p in target_model.parameters() if p.is_cuda}\n"
                "        _t_ptrs |= {b.data_ptr() for b in target_model.buffers() if b.is_cuda}\n"
                "        _e_ptrs = {p.data_ptr() for p in eagle_model.parameters() if p.is_cuda}\n"
                "        _e_ptrs |= {b.data_ptr() for b in eagle_model.buffers() if b.is_cuda}\n"
                "        _owned_ptrs = _t_ptrs | _e_ptrs\n"
                "        _alloc_before = round(torch.cuda.memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None\n"
                "        _freed_mib = 0.0\n"
                "        _freed_names = []\n"
                "        _cur_emb = getattr(draft_inner, 'embed_tokens', None)\n"
                "        _cur_lm = getattr(eagle_model, 'lm_head', None)\n"
                "        for _lbl, _old_mod in (('old_embed', locals().get('_il_old_embed')), ('old_lm_head', locals().get('_il_old_lm_head'))):\n"
                "            if _old_mod is None or _old_mod is _cur_emb or _old_mod is _cur_lm:\n"
                "                continue\n"
                "            _cands = list(_old_mod.named_parameters()) + list(_old_mod.named_buffers())\n"
                "            for _k, _v in list(getattr(_old_mod, '__dict__', {}).items()):\n"
                "                if isinstance(_v, torch.Tensor):\n"
                "                    _cands.append((_k, _v))\n"
                "            _seen_f = set()\n"
                "            for _cn, _ct in _cands:\n"
                "                if isinstance(_ct, torch.Tensor) and _ct.is_cuda and _ct.data_ptr() not in _owned_ptrs and _ct.data_ptr() not in _seen_f:\n"
                "                    _seen_f.add(_ct.data_ptr())\n"
                "                    _mb = round(_ct.numel() * _ct.element_size() / 1024**2, 2)\n"
                "                    if _mb > 0:\n"
                "                        _ct.untyped_storage().resize_(0)\n"
                "                        _freed_mib += _mb\n"
                "                        _freed_names.append(f'{_lbl}.{_cn}:{_mb}MiB')\n"
                "        _il_old_embed = None\n"
                "        _il_old_lm_head = None\n"
                "        _old_mod = None\n"
                "        _cands = None\n"
                "        _ct = None\n"
                "        gc.collect()\n"
                "        if torch.cuda.is_available():\n"
                "            torch.cuda.empty_cache()\n"
                "        _alloc_after = round(torch.cuda.memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None\n"
                "        _uniq = []\n"
                "        _seen = set()\n"
                "        for _n, _t in list(eagle_model.named_parameters()) + list(eagle_model.named_buffers()):\n"
                "            if _t.is_cuda and _t.data_ptr() not in _t_ptrs and _t.data_ptr() not in _seen:\n"
                "                _seen.add(_t.data_ptr())\n"
                "                _uniq.append((round(_t.numel() * _t.element_size() / 1024**2, 2), _n, list(_t.shape), str(_t.dtype)))\n"
                "        _uniq.sort(reverse=True)\n"
                "        _orphans = []\n"
                "        _oseen = set()\n"
                "        for _obj in gc.get_objects():\n"
                "            try:\n"
                "                if isinstance(_obj, torch.Tensor) and _obj.is_cuda and _obj.data_ptr() not in _owned_ptrs and _obj.data_ptr() not in _oseen:\n"
                "                    _omb = round(_obj.numel() * _obj.element_size() / 1024**2, 2)\n"
                "                    if _omb >= 16.0:\n"
                "                        _oseen.add(_obj.data_ptr())\n"
                "                        _refs = [type(_r).__name__ for _r in gc.get_referrers(_obj)[:5]]\n"
                "                        _orphans.append((_omb, list(_obj.shape), str(_obj.dtype), _refs))\n"
                "            except Exception:\n"
                "                pass\n"
                "        _orphans.sort(reverse=True)\n"
                "        _d_emb = getattr(draft_inner, 'embed_tokens', None)\n"
                "        _t_emb = getattr(target_inner, 'embed_tokens', None)\n"
                "        _d_w = getattr(_d_emb, 'weight', None)\n"
                "        _t_w = getattr(_t_emb, 'weight', None)\n"
                "        _audit = dict(\n"
                "            eagle_cls=type(eagle_model).__name__,\n"
                "            has_own_embed=getattr(eagle_model, 'has_own_embed_tokens', '<MISSING>'),\n"
                "            has_own_lm_head=getattr(eagle_model, 'has_own_lm_head', '<MISSING>'),\n"
                "            embed_shared=bool(_d_w is not None and _t_w is not None and _d_w.data_ptr() == _t_w.data_ptr()),\n"
                "            lm_head_shared=bool(getattr(eagle_model, 'lm_head', None) is get_target_lm_head(target_model, target_language_model)),\n"
                "            cuda_alloc_before_gib=_alloc_before,\n"
                "            cuda_alloc_after_gib=_alloc_after,\n"
                "            explicitly_freed_mib=round(_freed_mib, 2),\n"
                "            freed_tensors=_freed_names,\n"
                "            draft_unique_mib=round(sum(x[0] for x in _uniq), 2),\n"
                "            orphans_gt16mib=_orphans[:12],\n"
                "        )\n"
                "        print('[INFERENCE_LAB_MTP_AUDIT] ' + _il_json.dumps(_audit), flush=True)\n"
                "    except Exception as _ae:\n"
                "        print(f'[INFERENCE_LAB_MTP_AUDIT] {{\"error\": \"{_ae}\"}}', flush=True)\n"
                "    return eagle_model\n"
            )
            enew_src = enew_src.replace(eanchor, einject, 1)
            eagle_file.write_text(enew_src, encoding="utf-8")
            report["eagle_utils_patched"] = True
            report["unified_diff"]["eagle_utils.py"] = "".join(difflib.unified_diff(
                eorig_src.splitlines(keepends=True), enew_src.splitlines(keepends=True),
                fromfile="a/vllm/v1/worker/gpu/spec_decode/eagle/utils.py",
                tofile="b/vllm/v1/worker/gpu/spec_decode/eagle/utils.py", n=2,
            ))
            report["notes"].append(f"patched {eagle_file}")
        else:
            report["notes"].append("eagle/utils.py anchor not found")
    report["sha256"]["eagle_utils.py"] = sha256(eagle_file)

if spec_file.is_file():
    spec_orig = ensure_orig(spec_file)
    sorig_src = spec_orig.read_text(encoding="utf-8")
    if action == "revert":
        spec_file.write_text(sorig_src, encoding="utf-8")
        report["notes"].append("reverted config/speculative.py to stock upstream")
    else:
        sanchor = '        if hf_config.model_type in {"qwen4_exp", "qwen4_exp_text"}:\n'
        if '"qwen4_moe"' in sorig_src:
            spec_file.write_text(sorig_src, encoding="utf-8")
            report["speculative_qwen4_moe_patched"] = True
            report["notes"].append("config/speculative.py already maps qwen4_moe upstream")
        elif sanchor in sorig_src:
            snew_src = sorig_src.replace(
                sanchor,
                '        if hf_config.model_type in {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}:\n',
                1,
            )
            spec_file.write_text(snew_src, encoding="utf-8")
            report["speculative_qwen4_moe_patched"] = True
            report["unified_diff"]["speculative.py"] = "".join(difflib.unified_diff(
                sorig_src.splitlines(keepends=True), snew_src.splitlines(keepends=True),
                fromfile="a/vllm/config/speculative.py",
                tofile="b/vllm/config/speculative.py", n=2,
            ))
            report["notes"].append(f"patched {spec_file}")
        else:
            report["notes"].append("config/speculative.py qwen4_exp anchor not found")
    report["sha256"]["speculative.py"] = sha256(spec_file)

print(json.dumps(report), flush=True)
"""
    log_file = out / f"mtp_sharing_patch_{action}.log"
    run_logged([str(python), "-c", patch_code, action], log_file, env_overrides=vllm_subprocess_env(python))
    info = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    save_json(out / f"mtp_sharing_patch_{action}.json", info)
    return info


def patch_vllm_qwen4_mtp_weight_sharing(python: Path, out: Path) -> dict:
    """Backwards-compatible wrapper to apply the isolated Qwen4ExpMTP weight-sharing patch."""
    return manage_vllm_qwen4_mtp_patch(python, out, action="apply")


def run_mtp_pointer_ab_proof(python: Path, out: Path) -> dict:
    """White-box GPU pointer & allocation proof of maybe_share_target_embed without vs with has_own_embed_tokens=False."""
    proof_code = r"""
import gc, json, types
import torch, torch.nn as nn
from vllm.v1.worker.gpu.spec_decode.eagle.utils import maybe_share_target_embed, share_target_lm_head

def run_case(declare_flag: bool) -> dict:
    torch.cuda.empty_cache()
    gc.collect()
    base_alloc = torch.cuda.memory_allocated()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32768, 512, device="cuda", dtype=torch.bfloat16)

    class Model(nn.Module):
        def __init__(self, with_flag: bool):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(512, 32768, bias=False, device="cuda", dtype=torch.bfloat16)
            if with_flag:
                self.has_own_embed_tokens = False
                self.has_own_lm_head = False

    target = Model(False)
    after_target = torch.cuda.memory_allocated()
    draft = Model(declare_flag)
    before_share = torch.cuda.memory_allocated()

    maybe_share_target_embed(draft, draft.model, target.model)
    share_target_lm_head(draft, target.lm_head, quantization=None)
    gc.collect()
    torch.cuda.empty_cache()
    after_share = torch.cuda.memory_allocated()

    res = dict(
        declare_flag=declare_flag,
        embed_shared=bool(draft.model.embed_tokens.weight.data_ptr() == target.model.embed_tokens.weight.data_ptr()),
        lm_head_shared=bool(draft.lm_head.weight.data_ptr() == target.lm_head.weight.data_ptr()),
        target_mib=round((after_target - base_alloc) / 1024**2, 2),
        before_share_mib=round((before_share - base_alloc) / 1024**2, 2),
        after_share_mib=round((after_share - base_alloc) / 1024**2, 2),
        reclaimed_mib=round((before_share - after_share) / 1024**2, 2),
    )
    del target, draft
    gc.collect()
    torch.cuda.empty_cache()
    return res

# Note: in_single_pp_stage() defaults to True when PP is single stage or uninitialized; patch if needed.
import vllm.v1.worker.gpu.spec_decode.eagle.utils as eu
orig_pp = eu.in_single_pp_stage
eu.in_single_pp_stage = lambda: True
try:
    unpatched = run_case(False)
    patched = run_case(True)
finally:
    eu.in_single_pp_stage = orig_pp

print(json.dumps({"unpatched_behavior": unpatched, "patched_behavior": patched}), flush=True)
"""
    log_file = out / "mtp_pointer_ab_proof.log"
    run_logged([str(python), "-c", proof_code], log_file, env_overrides=vllm_subprocess_env(python))
    proof = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    save_json(out / "mtp_pointer_ab_proof.json", proof)
    return proof


def patch_vllm_blackwell_humming_priority(python: Path, out: Path) -> dict:
    """Install humming-kernels and prioritize Humming over Marlin on Blackwell SM 100/120/121.

    On Blackwell (SM 12.0, e.g. Colab G4 RTX PRO 6000 with driver 580.82.07), prebuilt vLLM
    Marlin kernels rely on `8.0+PTX` JIT compilation that fails with `cudaErrorUnsupportedPtxVersion`
    (vllm#36579). Installing `humming-kernels` and adding `{100, 120, 121}` to vLLM's
    `_HUMMING_PREFERRED_CAPABILITIES` switches both W4A16/W8A16 linear layers and W4A16 MoE
    experts to JIT-compiled native SM 120 CUDA kernels matching the local toolkit/driver.
    """
    uv = shutil.which("uv")
    install_cmd = (
        [uv, "pip", "install", "--python", str(python), "humming-kernels"]
        if uv else
        [str(python), "-m", "pip", "install", "humming-kernels"]
    )
    run_logged(install_cmd, out / "install_humming_kernels.log")

    patch_code = r"""
import difflib, hashlib, importlib, json, re
from pathlib import Path
import vllm

root = Path(vllm.__file__).resolve().parent
prio_file = root / "model_executor" / "layers" / "quantization" / "utils" / "humming" / "priority.py"

def sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

report = {
    "vllm_version": vllm.__version__,
    "priority_file": str(prio_file),
    "patched": False,
    "has_humming": False,
    "prefers_humming_120": False,
    "sha256": None,
    "unified_diff": None,
    "notes": [],
}

if prio_file.is_file():
    orig = prio_file.with_suffix(prio_file.suffix + ".inference_lab_orig")
    if not orig.is_file():
        orig.write_bytes(prio_file.read_bytes())
    orig_src = orig.read_text(encoding="utf-8")
    m = re.search(r"(_HUMMING_PREFERRED_CAPABILITIES\s*=\s*frozenset\(\{)([^}]*)(\}\))", orig_src)
    if m:
        existing = {int(x.strip()) for x in m.group(2).split(",") if x.strip().isdigit()}
        merged = sorted(existing | {90, 100, 120, 121})
        replacement = f"{m.group(1)}{', '.join(str(x) for x in merged)}{m.group(3)}"
        new_src = orig_src[:m.start()] + replacement + orig_src[m.end():]
        prio_file.write_text(new_src, encoding="utf-8")
        report["patched"] = True
        report["unified_diff"] = "".join(difflib.unified_diff(
            orig_src.splitlines(keepends=True), new_src.splitlines(keepends=True),
            fromfile="a/vllm/model_executor/layers/quantization/utils/humming/priority.py",
            tofile="b/vllm/model_executor/layers/quantization/utils/humming/priority.py", n=2,
        ))
        report["notes"].append(f"updated _HUMMING_PREFERRED_CAPABILITIES -> {merged}")
    else:
        report["notes"].append("_HUMMING_PREFERRED_CAPABILITIES pattern not found")
    report["sha256"] = sha256(prio_file)
else:
    report["notes"].append("priority.py not found in installed vLLM")

try:
    from vllm.utils.import_utils import has_humming
    import vllm.model_executor.layers.quantization.utils.humming.priority as hp
    importlib.reload(hp)
    report["has_humming"] = bool(has_humming())
    report["prefers_humming_120"] = bool(hp.prefers_humming(120))
except Exception as exc:
    report["notes"].append(f"verification warning: {exc}")

print(json.dumps(report), flush=True)
"""
    log_file = out / "blackwell_humming_patch.log"
    run_logged([str(python), "-c", patch_code], log_file, env_overrides=vllm_subprocess_env(python))
    info = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    save_json(out / "blackwell_humming_patch.json", info)
    return info


def setup_qwen4_vllm_env(out: Path, *, apply_mtp_patch: bool = True, enable_blackwell_humming: bool = False) -> tuple[Path, dict]:
    """Create isolated .venv-vllm-qwen4 with vLLM nightly (Day-0 Qwen4), transformers, compressed-tensors, ninja."""
    env_dir = ROOT / ".venv-vllm-qwen4"
    python = env_dir / "bin" / "python"
    uv = shutil.which("uv")
    if not python.is_file():
        create = [uv, "venv", "--python", sys.executable] if uv else [sys.executable, "-m", "venv"]
        run_logged(create + [str(env_dir)], out / "venv_qwen4.log")

    pkgs = ["vllm", "transformers", "compressed-tensors", "safetensors", "huggingface_hub", "ninja", "matplotlib"]
    if uv:
        install = [
            uv, "pip", "install", "--python", str(python),
            "--prerelease=allow",
            "--index-strategy", "unsafe-best-match",
            "--extra-index-url", VLLM_NIGHTLY_INDEX,
            *pkgs,
        ]
    else:
        install = [
            str(python), "-m", "pip", "install", "--pre",
            "--extra-index-url", VLLM_NIGHTLY_INDEX,
            *pkgs,
        ]
    save_json(out / "install_command.json", install)
    run_logged(install, out / "install_qwen4.log")
    # Day-0 Qwen4 model_type `qwen4_moe` lives on transformers main (not yet in PyPI release).
    tf_main = (
        [uv, "pip", "install", "--python", str(python), "--no-deps", "--force-reinstall", "git+https://github.com/huggingface/transformers.git"]
        if uv else
        [str(python), "-m", "pip", "install", "--no-deps", "--force-reinstall", "git+https://github.com/huggingface/transformers.git"]
    )
    run_logged(tf_main, out / "install_transformers_main.log")
    freeze = [uv, "pip", "freeze", "--python", str(python)] if uv else [str(python), "-m", "pip", "freeze"]
    run_logged(freeze, out / "requirements_qwen4.txt")

    probe = (
        "import dataclasses, json, shutil, sys, torch, transformers, vllm; "
        "from vllm.model_executor.models.registry import ModelRegistry; "
        "from vllm.engine.arg_utils import AsyncEngineArgs; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert shutil.which('ninja'), 'ninja missing on PATH'; "
        "q4_archs = sorted(a for a in ModelRegistry.get_supported_archs() if 'Qwen4' in a); "
        "fnames = {f.name for f in dataclasses.fields(AsyncEngineArgs)}; "
        "opt_map = {'mamba_ssm_cache_dtype': '--mamba-ssm-cache-dtype', 'mamba_cache_dtype': '--mamba-cache-dtype', "
        "'max_num_batched_tokens': '--max-num-batched-tokens', "
        "'enable_mamba_cache_stochastic_rounding': '--enable-mamba-cache-stochastic-rounding'}; "
        "opt_flags = sorted(cli for attr, cli in opt_map.items() if attr in fnames); "
        "print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, "
        "vllm=vllm.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), "
        "compute_capability=list(torch.cuda.get_device_capability()), memory=list(torch.cuda.mem_get_info()), "
        "qwen4_archs=q4_archs, supported_opt_flags=opt_flags)), flush=True)"
    )
    run_logged([str(python), "-c", probe], out / "cuda_qwen4_probe.log", env_overrides=vllm_subprocess_env(python))
    runtime = json.loads((out / "cuda_qwen4_probe.log").read_text(encoding="utf-8").splitlines()[-1])
    if apply_mtp_patch:
        runtime["mtp_sharing_patch"] = patch_vllm_qwen4_mtp_weight_sharing(python, out)
    cc = runtime.get("compute_capability") or [0, 0]
    if enable_blackwell_humming and cc[0] >= 10:
        runtime["blackwell_humming_patch"] = patch_vllm_blackwell_humming_priority(python, out)
    save_json(out / "runtime.json", runtime)
    if not runtime.get("qwen4_archs"):
        raise RuntimeError(
            f"Installed vLLM {runtime.get('vllm')} does not register any Qwen4* architecture. "
            f"Check install_qwen4.log and wheels.vllm.ai/nightly."
        )
    return python, runtime


def build_qwen4_vllm_arms(
    *,
    model_path: Path,
    kv_cache_dtype: str = "fp8",
    cpu_offload_gb: float = 0.0,
    gpu_memory_utilization: float = GPU_MEMORY_UTIL,
    mamba_ssm_cache_dtype: str = "auto",
    max_num_batched_tokens: int | None = None,
    mode: str = "path1_custom_l4",
    selected_names=None,
) -> list[dict]:
    is_l4_v2 = mode == "path1_custom_l4_v2"
    is_g4 = mode in ("path2_custom_g4_blackwell", "path2_g4_nvfp4")
    is_big_gpu = mode in ("path2_custom_a100", "path2_tech2wild_a100", "path2_custom_g4_blackwell", "path2_g4_nvfp4")
    if mode == "path2_g4_nvfp4":
        tag = "G4 Blackwell native NVFP4, RAM-PLE"
    elif mode == "path2_custom_g4_blackwell":
        tag = "G4 Blackwell custom v2-lm8 (Humming), RAM-PLE"
    elif mode == "path2_custom_a100":
        tag = "A100 custom v2-lm8, RAM-PLE"
    elif mode == "path2_tech2wild_a100":
        tag = "A100 Tech2wild W4A16, RAM-PLE"
    elif is_l4_v2:
        tag = "L4-v2 mixed W4/W8, RAM-PLE"
    else:
        tag = "W4A16-g128, FP8-PLE"
    base_max_seqs = MAX_NUM_SEQS_A100 if is_big_gpu else 16
    mtp_max_seqs = MAX_NUM_SEQS_A100 if is_big_gpu else (12 if is_l4_v2 else 8)
    mtp_gpu_util = max(gpu_memory_utilization, 0.995) if is_l4_v2 else gpu_memory_utilization
    arms = [
        dict(
            name="vllm_qwen4_base",
            label=f"Qwen4-35B-A3B vLLM ({tag}, no MTP)",
            model_path=str(model_path),
            kv_cache_dtype=kv_cache_dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            cpu_offload_gb=cpu_offload_gb,
            ple_cpu_offload=True,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=base_max_seqs,
            cudagraph_capture_sizes=None,
            mtp_tokens=0,
            run_quality=True,
        ),
        dict(
            name="vllm_qwen4_mtp1",
            label=f"Qwen4-35B-A3B vLLM ({tag}, MTP k=1)",
            model_path=str(model_path),
            kv_cache_dtype=kv_cache_dtype,
            gpu_memory_utilization=mtp_gpu_util,
            cpu_offload_gb=cpu_offload_gb,
            ple_cpu_offload=True,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=mtp_max_seqs,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16] if is_l4_v2 else None,
            mtp_tokens=1,
            run_quality=not (is_l4_v2 or is_big_gpu),
        ),
        dict(
            name="vllm_qwen4_mtp2",
            label=f"Qwen4-35B-A3B vLLM ({tag}, MTP k=2)",
            model_path=str(model_path),
            kv_cache_dtype=kv_cache_dtype,
            gpu_memory_utilization=mtp_gpu_util,
            cpu_offload_gb=cpu_offload_gb,
            ple_cpu_offload=True,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=mtp_max_seqs,
            cudagraph_capture_sizes=[1, 3, 6, 12, 24] if is_l4_v2 else None,
            mtp_tokens=2,
            run_quality=is_l4_v2 or is_big_gpu,
        ),
    ]
    if is_g4:
        vram_tag = "G4 Blackwell native NVFP4" if mode == "path2_g4_nvfp4" else "G4 Blackwell custom v2-lm8 (Humming)"
        arms.append(
            dict(
                name="vllm_qwen4_mtp2_vrample",
                label=f"Qwen4-35B-A3B vLLM ({vram_tag}, VRAM-PLE, MTP k=2)",
                model_path=str(model_path),
                kv_cache_dtype=kv_cache_dtype,
                gpu_memory_utilization=mtp_gpu_util,
                cpu_offload_gb=cpu_offload_gb,
                ple_cpu_offload=False,
                mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
                max_num_batched_tokens=max_num_batched_tokens,
                max_num_seqs=mtp_max_seqs,
                cudagraph_capture_sizes=None,
                mtp_tokens=2,
                run_quality=False,
            )
        )
    if selected_names:
        wanted = set(selected_names)
        arms = [a for a in arms if a["name"] in wanted]
    return arms


def build_vllm_qwen4_command(
    python: Path,
    arm: dict,
    port: int,
    *,
    max_model_len: int = MAX_MODEL_LEN,
    max_num_seqs: int = MAX_NUM_SEQS,
    arch_override: str | None = None,
    ple_disk_offload: bool = False,
    supported_opt_flags: set[str] | None = None,
) -> list[str]:
    flags = supported_opt_flags if supported_opt_flags is not None else {
        "--mamba-ssm-cache-dtype",
        "--mamba-cache-dtype",
        "--max-num-batched-tokens",
    }
    ple_cpu = bool(arm.get("ple_cpu_offload", True))
    cmd = [
        str(python.parent / "vllm"), "serve", str(arm["model_path"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--served-model-name", SERVED_MODEL,
        "--trust-remote-code",
        "--language-model-only",
        "--engram-config.cpu_offload", "true" if ple_cpu else "false",
        "--engram-config.disk_offload", "true" if (ple_disk_offload and ple_cpu) else "false",
        "--dtype", "bfloat16",
        "--kv-cache-dtype", str(arm["kv_cache_dtype"]),
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(arm.get("max_num_seqs", max_num_seqs)),
        "--gpu-memory-utilization", str(arm["gpu_memory_utilization"]),
        "--enable-prefix-caching",
        "--generation-config", "vllm",
    ]
    if arm.get("max_num_batched_tokens") and "--max-num-batched-tokens" in flags:
        cmd.extend(["--max-num-batched-tokens", str(int(arm["max_num_batched_tokens"]))])
    ssm_dtype = str(arm.get("mamba_ssm_cache_dtype") or "auto")
    if ssm_dtype != "auto":
        if "--mamba-ssm-cache-dtype" in flags:
            cmd.extend(["--mamba-ssm-cache-dtype", ssm_dtype])
        if "--mamba-cache-dtype" in flags:
            cmd.extend(["--mamba-cache-dtype", ssm_dtype])
    if arch_override:
        cmd.extend(["--hf-overrides", json.dumps({"architectures": [arch_override]})])
    chat_tmpl = arm.get("chat_template")
    if chat_tmpl:
        cmd.extend(["--chat-template", str(chat_tmpl)])
    if arm.get("cudagraph_capture_sizes"):
        cmd.extend(["--compilation-config", json.dumps({"cudagraph_capture_sizes": list(arm["cudagraph_capture_sizes"])})])
    if arm.get("cpu_offload_gb", 0.0) > 0:
        cmd.extend(["--cpu-offload-gb", str(arm["cpu_offload_gb"])])
    if arm.get("mtp_tokens", 0) > 0:
        spec_cfg = {
            "method": "mtp",
            "num_speculative_tokens": int(arm["mtp_tokens"]),
            "index_share_for_mtp_iteration": True,
        }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
    return cmd


def make_payload(prompt: str, *, max_tokens: int = MAX_OUTPUT_TOKENS, ignore_eos: bool = False) -> dict:
    return dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        seed=0,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
        ignore_eos=ignore_eos,
        chat_template_kwargs={"enable_thinking": False},
    )


def run_prompt_batch(port: int, items: list[dict], *, concurrency: int, max_tokens: int = MAX_OUTPUT_TOKENS, phase: str = "measured"):
    started_wall = time.perf_counter()

    def _one(idx: int, item: dict):
        payload = make_payload(item["prompt"], max_tokens=max_tokens, ignore_eos=False)
        body = json.dumps(payload).encode("utf-8")
        rec = measure_request(
            idx + 1, phase, port, body, started_wall,
            send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
        )
        rec["prompt_id"] = item["id"]
        rec["workload"] = item.get("workload", "general")
        return rec

    if concurrency <= 1:
        records = [_one(i, it) for i, it in enumerate(items)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, it) for i, it in enumerate(items)]
            records = [f.result() for f in futs]
    return records, time.perf_counter() - started_wall


def summarize_slice(records: list[dict], wall_s: float, spec_delta: dict | None = None) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    per_user = [1000.0 / r["tpot_ms"] for r in ok if r.get("tpot_ms") and r["tpot_ms"] > 0]
    out_tokens = sum(r["output_tokens"] or 0 for r in ok)
    in_tokens = sum(r["input_tokens"] or 0 for r in ok)
    lat = summarize_latency(ok)
    return dict(
        requests=len(records),
        succeeded=len(ok),
        failed=len(records) - len(ok),
        wall_seconds=round(wall_s, 4),
        total_input_tokens=in_tokens,
        total_output_tokens=out_tokens,
        aggregate_output_tok_s=round(out_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        mean_per_user_decode_tok_s=round(mean(per_user), 2) if per_user else None,
        p50_per_user_decode_tok_s=round(median(per_user), 2) if per_user else None,
        ttft_ms=lat.get("ttft_ms", {}),
        tpot_ms=lat.get("tpot_ms", {}),
        e2e_ms=lat.get("e2e_ms", {}),
        itl_ms=summarize_itl(ok),
        spec_decode=spec_delta,
    )


def compute_unit_cost_comparison(arm_results: list[dict], *, mode: str) -> dict:
    """Compare $/1M output tokens across measured arms vs archived L4 winners."""
    def _usd_per_1m(hourly_usd: float, tok_s: float | None) -> float | None:
        if not tok_s or tok_s <= 0:
            return None
        return round((hourly_usd / 3600.0) * (1_000_000.0 / tok_s), 4)

    is_g4 = mode in ("path2_custom_g4_blackwell", "path2_g4_nvfp4")
    is_a100 = mode in ("path2_custom_a100", "path2_tech2wild_a100")
    rates = G4_BLACKWELL_HOURLY_USD_RATES if is_g4 else (A100_HOURLY_USD_RATES if is_a100 else (L4_HOURLY_USD,))
    l4_refs = {
        "qwen3_vllm_l4_c8": {"tok_s": 274.2, "usd_per_1m_at_0_75": _usd_per_1m(L4_HOURLY_USD, 274.2)},
        "qwen4_vllm_l4_v2_base_c8": {"tok_s": 262.65, "usd_per_1m_at_0_75": _usd_per_1m(L4_HOURLY_USD, 262.65)},
        "qwen4_vllm_l4_v2_mtp1_solo": {"tok_s": 97.72, "usd_per_1m_at_0_75": _usd_per_1m(L4_HOURLY_USD, 97.72)},
        "qwen4_llamacpp_l4_c8": {"tok_s": 173.6, "usd_per_1m_at_0_75": _usd_per_1m(L4_HOURLY_USD, 173.6)},
        "qwen4_vllm_a100_80gb_mtp2_c8": {"tok_s": 1010.94, "usd_per_1m_at_1_80": _usd_per_1m(1.80, 1010.94)},
        "qwen4_vllm_a100_80gb_mtp2_c16": {"tok_s": 1846.86, "usd_per_1m_at_1_80": _usd_per_1m(1.80, 1846.86)},
    }
    arm_costs = []
    for a in arm_results:
        if a.get("status") != "ok":
            continue
        concs = a.get("concurrencies", {})
        peak_key, peak_tok_s = "1", (a.get("solo_general") or {}).get("aggregate_output_tok_s") or 0.0
        for ck in ("2", "4", "8", "16"):
            val = (concs.get(ck) or {}).get("aggregate_output_tok_s") or 0.0
            if val > peak_tok_s:
                peak_key, peak_tok_s = ck, val
        c8_tok_s = (concs.get("8") or {}).get("aggregate_output_tok_s")
        arm_costs.append(dict(
            arm=a["arm"],
            solo_gen_tok_s=(a.get("solo_general") or {}).get("mean_per_user_decode_tok_s"),
            c8_agg_tok_s=c8_tok_s,
            peak_concurrency=int(peak_key),
            peak_agg_tok_s=round(peak_tok_s, 2),
            usd_per_1m_at_peak={f"${r:.2f}/hr": _usd_per_1m(r, peak_tok_s) for r in rates},
            usd_per_1m_at_c8={f"${r:.2f}/hr": _usd_per_1m(r, c8_tok_s) for r in rates},
        ))
    return dict(mode=mode, l4_hourly_usd=L4_HOURLY_USD, l4_references=l4_refs, measured_arms=arm_costs)


def save_comparison_outputs(out: Path, arm_results: list[dict], *, mode: str = "path1_custom_l4_v2"):
    save_json(out / "summary.json", dict(mode=mode, archived_l4_references=ARCHIVED_L4_REFS, arms=arm_results))
    save_json(out / "unit_cost_comparison.json", compute_unit_cost_comparison(arm_results, mode=mode))
    fields = [
        "arm", "label", "status", "kv_cache_tokens", "server_ready_seconds",
        "solo_gen_tok_s", "solo_gen_tpot_p50_ms", "solo_gen_accept_len",
        "solo_grounded_tok_s", "c2_agg_tok_s", "c4_agg_tok_s",
        "c8_user_tok_s", "c8_agg_tok_s", "c16_user_tok_s", "c16_agg_tok_s",
        "long_8k_cold_ttft_ms", "long_8k_warm_ttft_ms", "long_8k_tok_s",
        "long_16k_cold_ttft_ms", "long_16k_warm_ttft_ms", "long_16k_tok_s",
        "quality_passed", "quality_total", "error",
    ]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for ref in ARCHIVED_L4_REFS:
            w.writerow(dict(
                arm=ref["arm"], label=ref["label"], status="archived_ref",
                solo_gen_tok_s=ref["solo_gen_tok_s"],
                solo_grounded_tok_s=ref["solo_grounded_tok_s"],
                c2_agg_tok_s=ref["c2_agg_tok_s"],
                c4_agg_tok_s=ref["c4_agg_tok_s"],
                c8_agg_tok_s=ref["c8_agg_tok_s"],
                c16_agg_tok_s=ref.get("c16_agg_tok_s"),
                long_8k_tok_s=ref["long_8k_tok_s"],
                long_16k_tok_s=ref["long_16k_tok_s"],
                quality_passed=ref["quality_passed"],
                quality_total=ref["quality_total"],
            ))
        for a in arm_results:
            if a["status"] != "ok":
                w.writerow(dict(arm=a["arm"], label=a["label"], status="failed", error=a.get("error", "")))
                continue
            concs = a.get("concurrencies", {})
            lc = a.get("long_context", {})
            q = a.get("quality") or {}
            w.writerow(dict(
                arm=a["arm"], label=a["label"], status="ok",
                kv_cache_tokens=a.get("kv_cache_tokens"),
                server_ready_seconds=round(a["server_ready_seconds"], 2),
                solo_gen_tok_s=a["solo_general"]["mean_per_user_decode_tok_s"],
                solo_gen_tpot_p50_ms=a["solo_general"]["tpot_ms"].get("p50"),
                solo_gen_accept_len=(a["solo_general"].get("spec_decode") or {}).get("mean_accepted_tokens_per_step"),
                solo_grounded_tok_s=a["solo_grounded"]["mean_per_user_decode_tok_s"],
                c2_agg_tok_s=concs.get("2", {}).get("aggregate_output_tok_s"),
                c4_agg_tok_s=concs.get("4", {}).get("aggregate_output_tok_s"),
                c8_user_tok_s=concs.get("8", {}).get("mean_per_user_decode_tok_s"),
                c8_agg_tok_s=concs.get("8", {}).get("aggregate_output_tok_s"),
                c16_user_tok_s=concs.get("16", {}).get("mean_per_user_decode_tok_s"),
                c16_agg_tok_s=concs.get("16", {}).get("aggregate_output_tok_s"),
                long_8k_cold_ttft_ms=(lc.get("ctx_8k_cold") or {}).get("ttft_ms", {}).get("p50"),
                long_8k_warm_ttft_ms=(lc.get("ctx_8k_warm") or {}).get("ttft_ms", {}).get("p50"),
                long_8k_tok_s=(lc.get("ctx_8k_cold") or {}).get("mean_per_user_decode_tok_s"),
                long_16k_cold_ttft_ms=(lc.get("ctx_16k_cold") or {}).get("ttft_ms", {}).get("p50"),
                long_16k_warm_ttft_ms=(lc.get("ctx_16k_warm") or {}).get("ttft_ms", {}).get("p50"),
                long_16k_tok_s=(lc.get("ctx_16k_cold") or {}).get("mean_per_user_decode_tok_s"),
                quality_passed=q.get("passed"),
                quality_total=q.get("total"),
                error="",
            ))


PLOT_SCRIPT = """
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
refs = data["archived_l4_references"]
arms = [a for a in data.get("arms", []) if a.get("status") == "ok"]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

ax0 = axes[0]
ref_labels = ["Qwen3 vLLM\\n(L4 ref)", "Qwen4 llama.cpp\\n(L4 ref)", "Qwen4 v2 base\\n(L4 ref)", "Qwen4 v2 mtp1\\n(L4 ref)", "Qwen4 v2 mtp2\\n(A100 ref)"]
labels = ref_labels[:len(refs)] + [a["arm"] for a in arms]
gen = [r["solo_gen_tok_s"] for r in refs] + [a["solo_general"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
grd = [r["solo_grounded_tok_s"] for r in refs] + [a["solo_grounded"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
x = list(range(len(labels)))
ax0.bar([i - 0.18 for i in x], gen, width=0.35, label="Solo General (tok/s)")
ax0.bar([i + 0.18 for i in x], grd, width=0.35, label="Solo Grounded (tok/s)")
ax0.set_xticks(x)
ax0.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
ax0.set_ylabel("Per-User Output tok/s")
ax0.set_title("Solo Decode: Measured Arms vs Archived L4 & A100 References")
ax0.legend(fontsize=8)

ax1 = axes[1]
styles = [("s", "--", "black"), ("^", ":", "tab:red"), ("x", "-.", "gray"), ("d", "--", "tab:purple"), ("*", "-.", "tab:green")]
for idx, r in enumerate(refs):
    mk, ls, col = styles[idx % len(styles)]
    cs_r = [1, 2, 4, 8]
    vs_r = [r["solo_gen_tok_s"], r["c2_agg_tok_s"], r["c4_agg_tok_s"], r["c8_agg_tok_s"]]
    if r.get("c16_agg_tok_s") is not None:
        cs_r.append(16)
        vs_r.append(r["c16_agg_tok_s"])
    ax1.plot(cs_r, vs_r, marker=mk, linestyle=ls, color=col, label=r["label"].split("(")[0].strip() + " (" + r["arm"].split("_")[-1] + ")")
for a in arms:
    cs = [1]
    vals = [a["solo_general"]["aggregate_output_tok_s"] or 0]
    for ck in ("2", "4", "8", "16"):
        if ck in a.get("concurrencies", {}):
            cs.append(int(ck))
            vals.append(a["concurrencies"][ck]["aggregate_output_tok_s"] or 0)
    ax1.plot(cs, vals, marker="o", linewidth=2.2, label=a["arm"])
ax1.set_xlabel("Concurrency")
ax1.set_ylabel("Aggregate Output tok/s")
ax1.set_title("Multi-User Throughput Scaling")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

fig.tight_layout()
fig.savefig(out / "metrics.png", dpi=150)
"""


def ensure_qwen4_chat_template(model_dir: Path) -> Path | None:
    """Ensure Qwen4's official `chat_template.jinja` exists at `model_dir/chat_template.jinja` for vLLM 0.35.0+."""
    dst = model_dir / "chat_template.jinja"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    compat = model_dir / "tokenizer-compat" / "chat_template.jinja"
    if compat.is_file() and compat.stat().st_size > 0:
        shutil.copy2(compat, dst)
        return dst
    # Download the tiny official Qwen4 Jinja chat template if missing (e.g. Drive-restored v2-lm8).
    url = (
        "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/"
        "4d35041fcd017a5608bd83bb65388757919d029c/tokenizer-compat/chat_template.jinja"
    )
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "inference-lab"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            dst.write_bytes(resp.read())
        print(f"Downloaded official Qwen4 chat_template.jinja -> {dst}", flush=True)
        return dst
    except Exception as exc:
        print(f"Warning: could not fetch Qwen4 chat_template.jinja: {exc}", file=sys.stderr, flush=True)
        return None


def prepare_model_for_mode(python: Path, args, out: Path) -> Path:
    if args.checkpoint_dir:
        return args.checkpoint_dir.resolve()

    if args.mode in ("path1_custom_l4", "path1_custom_l4_v2", "path2_custom_a100", "path2_custom_g4_blackwell"):
        is_v2 = args.mode in ("path1_custom_l4_v2", "path2_custom_a100", "path2_custom_g4_blackwell")
        ckpt_name = "custom--Qwen4-35B-A3B-L4-v2-lm8" if is_v2 else "custom--Qwen4-35B-A3B-W4A16-g128-L4"
        model_dir = ROOT / "models" / ckpt_name
        drive_dir = args.drive / "checkpoints" / ckpt_name

        if not (model_dir / "model.safetensors.index.json").is_file():
            if (drive_dir / "model.safetensors.index.json").is_file():
                print(f"Restoring {ckpt_name} from Drive: {drive_dir}", flush=True)
                shutil.copytree(drive_dir, model_dir, dirs_exist_ok=True)
            else:
                q_cmd = [
                    str(python), str(ROOT / "scripts/quantize_qwen4_l4.py"),
                    "--out", str(model_dir),
                    "--temp", str(ROOT / "tmp_qwen4_fp8_shards"),
                    "--profile", "l4_v2" if is_v2 else "l4_v1",
                ]
                if is_v2:
                    # Prefer local SSD cached checkpoint (instant hardlinks!) before Drive fallback.
                    candidates = (
                        ROOT / "models" / "custom--Qwen4-35B-A3B-L4-v2",
                        ROOT / "models" / "custom--Qwen4-35B-A3B-W4A16-g128-L4",
                        args.drive / "checkpoints" / "custom--Qwen4-35B-A3B-L4-v2",
                        args.drive / "checkpoints" / "custom--Qwen4-35B-A3B-W4A16-g128-L4",
                    )
                    reuse_dir = next((c for c in candidates if (c / "model.safetensors.index.json").is_file()), None)
                    if reuse_dir is not None:
                        print(f"Building {ckpt_name} (reusing unchanged shards from {reuse_dir})...", flush=True)
                        q_cmd.extend(["--reuse-v1-dir", str(reuse_dir)])
                    else:
                        print(f"Building {ckpt_name} (mixed W4/W8 + W8 lm_head + FP8-PLE) from HF...", flush=True)
                else:
                    print("Building custom ~18.7 GiB GPU W4A16-g128 + 19.1 GiB FP8-PLE Qwen4 checkpoint...", flush=True)

                run_logged(q_cmd, out / "quantize_qwen4_l4.log", env_overrides=vllm_subprocess_env(python))
                if (model_dir / "l4_quant_summary.json").is_file():
                    shutil.copy2(model_dir / "l4_quant_summary.json", out / "l4_quant_summary.json")
                if shutil.disk_usage(args.drive).free >= 45 * 1024**3:
                    print(f"Backing up {ckpt_name} to Drive...", flush=True)
                    shutil.copytree(model_dir, drive_dir, dirs_exist_ok=True)
        return model_dir

    if args.mode == "path2_g4_nvfp4":
        model_dir = ROOT / "models" / RADIXARK_NVFP4_REPO_ID.replace("/", "--") / RADIXARK_NVFP4_REVISION
        drive_dir = args.drive / "checkpoints" / RADIXARK_NVFP4_REPO_ID.replace("/", "--") / RADIXARK_NVFP4_REVISION
        if not (model_dir / "model.safetensors.index.json").is_file():
            if (drive_dir / "model.safetensors.index.json").is_file():
                print(f"Restoring {RADIXARK_NVFP4_REPO_ID} from Drive: {drive_dir}", flush=True)
                shutil.copytree(drive_dir, model_dir, dirs_exist_ok=True)
            else:
                print(f"Downloading {RADIXARK_NVFP4_REPO_ID}@{RADIXARK_NVFP4_REVISION[:7]} (native Blackwell NVFP4)...", flush=True)
                dl_code = (
                    "from huggingface_hub import snapshot_download; import sys; "
                    "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
                )
                run_logged([str(python), "-c", dl_code, RADIXARK_NVFP4_REPO_ID, RADIXARK_NVFP4_REVISION, str(model_dir)], out / "download_radixark_nvfp4.log")
                if shutil.disk_usage(args.drive).free >= 55 * 1024**3:
                    print(f"Backing up {RADIXARK_NVFP4_REPO_ID} to Drive...", flush=True)
                    shutil.copytree(model_dir, drive_dir, dirs_exist_ok=True)
        return model_dir

    # path2_tech2wild_a100 or path3_tech2wild_l4_offload
    model_dir = ROOT / "models" / TECH2WILD_REPO_ID.replace("/", "--") / TECH2WILD_REVISION
    if not (model_dir / "model.safetensors.index.json").is_file():
        print(f"Downloading {TECH2WILD_REPO_ID}@{TECH2WILD_REVISION[:7]} (45.7 GB)...", flush=True)
        dl_code = (
            "from huggingface_hub import snapshot_download; import sys; "
            "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
        )
        run_logged([str(python), "-c", dl_code, TECH2WILD_REPO_ID, TECH2WILD_REVISION, str(model_dir)], out / "download_tech2wild.log")
    return model_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--notebook-config", type=Path)
    parser.add_argument(
        "--mode",
        choices=("path1_custom_l4_v2", "path1_custom_l4", "path2_custom_a100", "path2_custom_g4_blackwell", "path2_g4_nvfp4", "path2_tech2wild_a100", "path3_tech2wild_l4_offload"),
        default="path1_custom_l4_v2",
    )
    parser.add_argument("--checkpoint-dir", type=Path, help="Optional pre-staged local Qwen4 checkpoint dir.")
    parser.add_argument("--arms", help="Optional comma-separated arm names.")
    parser.add_argument("--concurrencies", default=None, help="Comma-separated concurrencies (default: 1,2,4,8,16 on A100/G4; 1,2,4,8 on L4).")
    parser.add_argument("--kv-cache-dtype", default="fp8", help="Use 'fp8' on L4 (SM 8.9) & G4 Blackwell (SM 12.0); auto-switches to 'auto' on A100 (SM 8.0).")
    parser.add_argument("--mamba-ssm-cache-dtype", default=None, help="Override Mamba/DeltaNet SSM state dtype (default: bfloat16 in v2/A100/G4, auto otherwise).")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None, help="Chunked prefill cap (default: 2048 on L4 v2, auto on A100/G4).")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--cpu-offload-gb", type=float, default=0.0)
    parser.add_argument("--ple-disk-offload", action="store_true", help="Read FP8 PLE from disk instead of keeping it in host RAM.")
    parser.add_argument("--verify-mtp-ab", action="store_true", help="Run controlled stock-unpatched vs patched MTP A/B proof before benchmarking.")
    parser.add_argument("--skip-long-context", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    args = parser.parse_args()
    args.drive = args.drive.resolve()
    if not args.drive.is_dir():
        parser.error("Mount Google Drive and create the experiment root before running.")

    is_l4_v2 = args.mode == "path1_custom_l4_v2"
    is_big_gpu = args.mode in ("path2_custom_a100", "path2_tech2wild_a100", "path2_custom_g4_blackwell", "path2_g4_nvfp4")
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = GPU_MEMORY_UTIL_A100 if is_big_gpu else (GPU_MEMORY_UTIL_V2 if is_l4_v2 else GPU_MEMORY_UTIL)
    if args.mamba_ssm_cache_dtype is None:
        args.mamba_ssm_cache_dtype = "bfloat16" if (is_l4_v2 or is_big_gpu) else "auto"
    if args.max_num_batched_tokens is None and is_l4_v2:
        args.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS_V2
    if args.concurrencies is None:
        args.concurrencies = "1,2,4,8,16" if is_big_gpu else "1,2,4,8"
    if args.mode == "path3_tech2wild_l4_offload" and args.cpu_offload_gb <= 0:
        args.cpu_offload_gb = 3.0

    concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    relative = Path("results") / f"qwen4_vllm_{args.mode}" / run_id
    out = ROOT / relative
    out.mkdir(parents=True)
    print(f"Local artifacts: {out}", flush=True)
    phase = "initializing"

    try:
        for src in (Path(__file__), ROOT / "scripts/quantize_qwen4_l4.py"):
            if src.is_file():
                shutil.copy2(src, out / src.name)
        if args.notebook_config and args.notebook_config.is_file():
            shutil.copy2(args.notebook_config, out / "notebook_command.json")

        phase = "GPU preflight & vLLM nightly install"
        run_logged(["nvidia-smi"], out / "nvidia_smi_before.txt")
        python, runtime = setup_qwen4_vllm_env(
            out,
            apply_mtp_patch=not args.verify_mtp_ab,
            enable_blackwell_humming=(args.mode == "path2_custom_g4_blackwell"),
        )
        supported_opt_flags = set(runtime.get("supported_opt_flags") or [])
        print(
            f"vLLM {runtime['vllm']} ready on {runtime['gpu']} | "
            f"Qwen4 archs: {runtime['qwen4_archs']} | opt flags: {sorted(supported_opt_flags)} | "
            f"mtp_patch: {runtime.get('mtp_sharing_patch')} | "
            f"humming_patch: {runtime.get('blackwell_humming_patch')}",
            flush=True,
        )

        # Auto-protect Ampere A100 (SM 8.0) from native-FP8 assumption if running path2 on A100.
        kv_dtype = args.kv_cache_dtype
        if runtime["compute_capability"][0] == 8 and runtime["compute_capability"][1] < 9 and kv_dtype == "fp8":
            print("Ampere SM 8.0 detected (no native FP8 Tensor Cores); switching --kv-cache-dtype to auto (BF16).", flush=True)
            kv_dtype = "auto"

        phase = "preparing Qwen4 checkpoint"
        model_path = prepare_model_for_mode(python, args, out)
        chat_template_path = ensure_qwen4_chat_template(model_path)

        arms = build_qwen4_vllm_arms(
            model_path=model_path,
            kv_cache_dtype=kv_dtype,
            cpu_offload_gb=args.cpu_offload_gb,
            gpu_memory_utilization=args.gpu_memory_utilization,
            mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
            max_num_batched_tokens=args.max_num_batched_tokens,
            mode=args.mode,
            selected_names=selected,
        )
        if chat_template_path is not None:
            for a in arms:
                a["chat_template"] = str(chat_template_path)
        general = [{**p, "workload": "general"} for p in GENERAL_PROMPTS]
        grounded = [{**p, "workload": "grounded"} for p in build_grounded_prompts()]
        mixed_16 = (general[:8] + grounded[:6] + general[:2])[:16]

        save_json(out / "benchmark_config.json", dict(
            mode=args.mode, model_path=str(model_path), kv_cache_dtype=kv_dtype,
            mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
            max_num_batched_tokens=args.max_num_batched_tokens,
            ple_disk_offload=args.ple_disk_offload,
            gpu_memory_utilization=args.gpu_memory_utilization, cpu_offload_gb=args.cpu_offload_gb,
            max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS_A100 if is_big_gpu else MAX_NUM_SEQS,
            concurrencies=concurrencies, max_output_tokens=MAX_OUTPUT_TOKENS, arms=arms,
        ))

        phase = "benchmarking Qwen4 vLLM arms"
        arm_results = []
        vllm_env = {
            **vllm_subprocess_env(python),
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_MARLIN_USE_ATOMIC_ADD": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }

        import long_context_quality_benchmark as lcq_mod
        lcq_mod.SERVED_MODEL = SERVED_MODEL

        q4_archs = runtime.get("qwen4_archs", [])
        arch_override = None
        if "Qwen4MoeForConditionalGeneration" not in q4_archs and "Qwen4ExpForConditionalGeneration" in q4_archs:
            arch_override = "Qwen4ExpForConditionalGeneration"
            print(f"Using --hf-overrides architecture alias: {arch_override}", flush=True)

        ab_report = None
        mtp_arms = [a for a in arms if a.get("mtp_tokens", 0) > 0]
        if args.verify_mtp_ab and mtp_arms:
            phase = "MTP unpatched-vs-patched A/B verification"
            print("\n=== Layer 1: White-Box GPU Pointer & Allocation Proof ===", flush=True)
            revert_info = manage_vllm_qwen4_mtp_patch(python, out, action="revert")
            pointer_proof = run_mtp_pointer_ab_proof(python, out)
            print(f"  Pointer proof: {json.dumps(pointer_proof)}", flush=True)

            target_mtp_arm = mtp_arms[0]
            ctrl_dir = out / f"{target_mtp_arm['name']}_ab_unpatched"
            ctrl_dir.mkdir()
            save_json(ctrl_dir / "arm_config.json", target_mtp_arm)
            print(f"\n=== Layer 2A: Stock Unpatched Upstream Control ({target_mtp_arm['name']}) ===", flush=True)
            ctrl_port = available_port()
            ctrl_cmd = build_vllm_qwen4_command(
                python, target_mtp_arm, ctrl_port,
                arch_override=arch_override,
                ple_disk_offload=args.ple_disk_offload,
                supported_opt_flags=supported_opt_flags,
            )
            unpatched_status = "failed"
            unpatched_error = ""
            unpatched_ready_s = None
            try:
                with serve_command(ctrl_cmd, ctrl_port, ctrl_dir, engine="vLLM-Qwen4-Unpatched", env_overrides=vllm_env) as (_, r_s):
                    unpatched_status = "ok"
                    unpatched_ready_s = round(r_s, 2)
            except Exception as exc:
                unpatched_error = str(exc)
            unpatched_mem = parse_server_memory_metrics(ctrl_dir / "server.log")
            print(
                f"  Unpatched control: status={unpatched_status} | model_load={unpatched_mem['model_load_gib']} GiB | "
                f"avail_kv={unpatched_mem['available_kv_gib']} GiB | kv_tokens={unpatched_mem['kv_cache_tokens']}",
                flush=True,
            )

            print("\n=== Layer 2B: Applying Isolated 2-File Qwen4ExpMTP Weight-Sharing Fix ===", flush=True)
            apply_info = manage_vllm_qwen4_mtp_patch(python, out, action="apply")
            print(
                f"  Patch status: mtp_patched={apply_info.get('mtp_patched')} | "
                f"eagle_utils_patched={apply_info.get('eagle_utils_patched')} | "
                f"notes={apply_info.get('notes')}",
                flush=True,
            )
            runtime["mtp_sharing_patch"] = apply_info
            save_json(out / "runtime.json", runtime)
            ab_report = dict(
                vllm_version=runtime["vllm"],
                target_arm=target_mtp_arm["name"],
                upstream_already_has_flag=revert_info.get("upstream_already_has_flag", False),
                unpatched_sha256=revert_info.get("sha256", {}),
                patched_sha256=apply_info.get("sha256", {}),
                unified_diff=apply_info.get("unified_diff", {}),
                pointer_proof=pointer_proof,
                unpatched_control=dict(
                    status=unpatched_status,
                    server_ready_seconds=unpatched_ready_s,
                    **unpatched_mem,
                    error_summary=unpatched_mem.get("kv_error") or unpatched_error[:400],
                ),
                patched_result=None,
                deltas=None,
            )
            save_json(out / "mtp_ab_verification.json", ab_report)
            sync_to_drive(out, args.drive, relative)
            phase = "benchmarking Qwen4 vLLM arms"
        elif args.verify_mtp_ab and not mtp_arms:
            # Ensure patch is still applied if user ran base-only with --verify-mtp-ab.
            runtime["mtp_sharing_patch"] = manage_vllm_qwen4_mtp_patch(python, out, action="apply")
            save_json(out / "runtime.json", runtime)

        for arm in arms:
            arm_dir = out / arm["name"]
            arm_dir.mkdir()
            save_json(arm_dir / "arm_config.json", arm)
            print(f"\n=== Qwen4 vLLM Arm: {arm['name']} ({arm['label']}) ===", flush=True)
            port = available_port()
            cmd = build_vllm_qwen4_command(
                python, arm, port,
                arch_override=arch_override,
                ple_disk_offload=args.ple_disk_offload,
                supported_opt_flags=supported_opt_flags,
            )
            try:
                with serve_command(cmd, port, arm_dir, engine="vLLM-Qwen4", env_overrides=vllm_env) as (live_port, ready_s):
                    server_mem = parse_server_memory_metrics(arm_dir / "server.log")
                    kv_tokens = server_mem["kv_cache_tokens"]
                    save_json(arm_dir / "server_startup.json", {
                        **server_mem,
                        "server_ready_seconds": ready_s,
                    })
                    print(
                        f"  Server ready in {ready_s:.1f}s | model_load={server_mem['model_load_gib']} GiB | "
                        f"avail_kv={server_mem['available_kv_gib']} GiB | KV capacity={kv_tokens} tokens",
                        flush=True,
                    )

                    w_recs, _ = run_prompt_batch(live_port, [general[0]], concurrency=1, max_tokens=24, phase="warmup")
                    if any(r["status"] != "ok" for r in w_recs):
                        raise RuntimeError(f"Warmup failed: {[r.get('error') for r in w_recs if r['status'] != 'ok']}")

                    m0 = read_spec_metrics(live_port)
                    gen_recs, gen_wall = run_prompt_batch(live_port, general, concurrency=1)
                    m1 = read_spec_metrics(live_port)
                    solo_gen = summarize_slice(gen_recs, gen_wall, spec_stats_delta(m0, m1))

                    m2 = read_spec_metrics(live_port)
                    grd_recs, grd_wall = run_prompt_batch(live_port, grounded, concurrency=1)
                    m3 = read_spec_metrics(live_port)
                    solo_grd = summarize_slice(grd_recs, grd_wall, spec_stats_delta(m2, m3))

                    save_request_records(arm_dir, [*gen_recs, *grd_recs], extra_fields=("prompt_id", "workload"))
                    save_json(arm_dir / "solo_answers.json", {
                        r["prompt_id"]: extract_stream_text(r["events"])[0]
                        for r in (*gen_recs, *grd_recs) if r["status"] == "ok"
                    })

                    conc_summaries = {}
                    for conc in concurrencies:
                        if conc == 1:
                            continue
                        c_dir = arm_dir / f"concurrency_{conc}"
                        c_dir.mkdir()
                        mc0 = read_spec_metrics(live_port)
                        c_recs, c_wall = run_prompt_batch(live_port, mixed_16, concurrency=conc)
                        mc1 = read_spec_metrics(live_port)
                        c_sum = summarize_slice(c_recs, c_wall, spec_stats_delta(mc0, mc1))
                        save_request_records(c_dir, c_recs, extra_fields=("prompt_id", "workload"))
                        save_json(c_dir / "summary.json", c_sum)
                        conc_summaries[str(conc)] = c_sum

                    long_ctx_res = {}
                    if not args.skip_long_context:
                        for lbl, tgt in (("ctx_8k", 8000), ("ctx_16k", 15600)):
                            doc = build_haystack_document(doc_id=f"q4v_{arm['name']}_{lbl}", target_tokens=tgt, needle_code=f"QWEN4VLLM-{lbl.upper()}", needle_depth=0.5)
                            cold_it = dict(id=f"{lbl}_cold", workload="long_context", prompt=f"{doc}\n\nState the exact verification token and summarize in 3 bullets.")
                            warm_it = dict(id=f"{lbl}_warm", workload="long_context", prompt=f"{doc}\n\nFollow-up: repeat the exact verification token and list 3 functions.")
                            c_r, c_w = run_prompt_batch(live_port, [cold_it], concurrency=1, max_tokens=128)
                            w_r, w_w = run_prompt_batch(live_port, [warm_it], concurrency=1, max_tokens=128)
                            long_ctx_res[f"{lbl}_cold"] = summarize_slice(c_r, c_w)
                            long_ctx_res[f"{lbl}_warm"] = summarize_slice(w_r, w_w)

                    quality_res = None
                    if arm.get("run_quality") and not args.skip_quality:
                        q_dir = arm_dir / "quality_24tasks"
                        q_dir.mkdir()
                        quality_res = evaluate_quality_suite(live_port, python_exe=str(python), out_dir=q_dir)

                    entry = dict(
                        arm=arm["name"], label=arm["label"], status="ok",
                        server_ready_seconds=ready_s, kv_cache_tokens=kv_tokens,
                        server_memory=server_mem,
                        solo_general=solo_gen, solo_grounded=solo_grd,
                        concurrencies=conc_summaries, long_context=long_ctx_res, quality=quality_res,
                    )
                    save_json(arm_dir / "summary.json", entry)
                    arm_results.append(entry)
                    c8_agg = conc_summaries.get("8", {}).get("aggregate_output_tok_s") or 0.0
                    c16_agg = conc_summaries.get("16", {}).get("aggregate_output_tok_s")
                    c16_str = f" | c16_agg={c16_agg:.2f} tok/s" if c16_agg is not None else ""
                    s_gen = solo_gen["mean_per_user_decode_tok_s"] or 0.0
                    s_grd = solo_grd["mean_per_user_decode_tok_s"] or 0.0
                    spec_info = solo_gen.get("spec_decode") or {}
                    acc_str = (
                        f" | accept_len={spec_info.get('mean_accepted_tokens_per_step')} "
                        f"(rate={spec_info.get('draft_acceptance_rate')})"
                        if spec_info.get("mean_accepted_tokens_per_step") is not None else ""
                    )
                    print(
                        f"  {arm['name']}: solo_gen={s_gen:.2f} tok/s (vs L4 mtp1 97.7: {s_gen-97.72:+.2f}) | "
                        f"solo_grd={s_grd:.2f} tok/s (vs L4 mtp1 103.5: {s_grd-103.53:+.2f}) | "
                        f"c8_agg={c8_agg:.2f} tok/s (vs L4 base 262.7: {c8_agg-262.65:+.2f}){c16_str}{acc_str}"
                        + (f" | quality={quality_res['passed']}/{quality_res['total']}" if quality_res else ""),
                        flush=True,
                    )
            except Exception as exc:
                server_mem = parse_server_memory_metrics(arm_dir / "server.log")
                print(f"Arm {arm['name']} failed: {exc}", file=sys.stderr, flush=True)
                save_json(arm_dir / "error.json", {"error": str(exc), "server_memory": server_mem, "traceback": traceback.format_exc()})
                arm_results.append(dict(arm=arm["name"], label=arm["label"], status="failed", server_memory=server_mem, error=str(exc)))
            finally:
                if ab_report is not None and arm["name"] == ab_report["target_arm"]:
                    last = arm_results[-1]
                    p_mem = last.get("server_memory") or {}
                    u_mem = ab_report["unpatched_control"]
                    d_load = (
                        round(p_mem["model_load_gib"] - u_mem["model_load_gib"], 3)
                        if p_mem.get("model_load_gib") is not None and u_mem.get("model_load_gib") is not None
                        else None
                    )
                    d_kv = (
                        round(p_mem["available_kv_gib"] - u_mem["available_kv_gib"], 3)
                        if p_mem.get("available_kv_gib") is not None and u_mem.get("available_kv_gib") is not None
                        else None
                    )
                    ab_report["patched_result"] = dict(
                        status=last["status"],
                        server_ready_seconds=round(last["server_ready_seconds"], 2) if last.get("server_ready_seconds") else None,
                        **p_mem,
                        solo_gen_tok_s=(last.get("solo_general") or {}).get("mean_per_user_decode_tok_s"),
                        solo_gen_spec_decode=(last.get("solo_general") or {}).get("spec_decode"),
                        quality_passed=(last.get("quality") or {}).get("passed"),
                        quality_total=(last.get("quality") or {}).get("total"),
                    )
                    ab_report["deltas"] = dict(
                        model_load_gib_delta=d_load,
                        available_kv_gib_delta=d_kv,
                        unpatched_to_patched_status=f"{u_mem['status']} -> {last['status']}",
                        verified_vram_reclaimed=bool(d_load is not None and d_load <= -0.5),
                    )
                    save_json(out / "mtp_ab_verification.json", ab_report)
                    print(
                        f"\n=== MTP A/B VERIFICATION VERDICT ({arm['name']}) ===\n"
                        f"  Unpatched: status={u_mem['status']} | model_load={u_mem['model_load_gib']} GiB | avail_kv={u_mem['available_kv_gib']} GiB\n"
                        f"  Patched:   status={last['status']} | model_load={p_mem.get('model_load_gib')} GiB | avail_kv={p_mem.get('available_kv_gib')} GiB | kv_tokens={p_mem.get('kv_cache_tokens')}\n"
                        f"  Deltas:    model_load={d_load} GiB | avail_kv={d_kv:+.3f} GiB" if d_kv is not None else
                        f"\n=== MTP A/B VERIFICATION VERDICT ({arm['name']}) ===\n"
                        f"  Unpatched: status={u_mem['status']} | model_load={u_mem['model_load_gib']} GiB\n"
                        f"  Patched:   status={last['status']} | model_load={p_mem.get('model_load_gib')} GiB",
                        flush=True,
                    )
                    if p_mem.get("mtp_audit"):
                        print(f"  Live MTP Tensor Audit: {json.dumps(p_mem['mtp_audit'])}", flush=True)
                save_comparison_outputs(out, arm_results, mode=args.mode)
                sync_to_drive(out, args.drive, relative)

        run_logged(
            [str(python), "-c", PLOT_SCRIPT, str(out)],
            out / "plot.log",
            env_overrides={"MPLBACKEND": "Agg"},
        )
        save_json(out / "status.json", {"status": "completed"})
        sync_to_drive(out, args.drive, relative)
        if not any(a["status"] == "ok" for a in arm_results):
            raise RuntimeError("No Qwen4 vLLM arm succeeded. Inspect arm server.log files.")
    except (Exception, KeyboardInterrupt) as exc:
        save_json(out / "status.json", {"status": "failed", "phase": phase, "error": traceback.format_exc()})
        print(f"Qwen4 vLLM benchmark failed during {phase}: {exc}", file=sys.stderr, flush=True)
        sync_to_drive(out, args.drive, relative)
        raise


if __name__ == "__main__":
    main()
