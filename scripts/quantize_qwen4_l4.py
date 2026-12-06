"""Stream-quantize Qwen/Qwen4-35B-A3B-FP8 into custom L4 W4A16/W8A16 + FP8-PLE checkpoints for 1x NVIDIA L4."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen, urlretrieve

import torch
from safetensors import safe_open
from safetensors.torch import save_file


SOURCE_REPO_ID = "Qwen/Qwen4-35B-A3B-FP8"
SOURCE_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
SOURCE_LICENSE = "apache-2.0"

GROUP_SIZE = 128
FP8_BLOCK = 128
CLIP_SHRINK_RATIOS_4BIT = (1.0, 0.975, 0.95, 0.925, 0.90, 0.875, 0.85, 0.825, 0.80)
CLIP_SHRINK_RATIOS_8BIT = (1.0, 0.99, 0.98, 0.97, 0.95)

PLE_TABLE_SUBSTR = ".ple.ple_embedding.ngram_embedding."

# ---------------------------------------------------------------------------
# Profile v1 (uniform W4A16-g128 on MoE + linear_attn + self_attn + shared_expert)
# ---------------------------------------------------------------------------
QUANT_TARGET_PATTERNS = (
    r"re:.*\.experts\..*",
    r"re:.*\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    r"re:.*\.shared_expert\.(gate_proj|up_proj|down_proj)$",
)

QUANT_IGNORE_PATTERNS = (
    "lm_head",
    r"re:.*embed_tokens.*",
    r"re:.*visual.*",
    r"re:.*conv1d.*",
    r"re:.*in_proj_a.*",
    r"re:.*in_proj_b.*",
    r"re:.*indexer.*",
    r"re:.*mlp\.gate$",
    r"re:.*shared_expert_gate.*",
    r"re:.*hyper_connection.*",
    r"re:.*fc_embedding.*",
    r"re:.*fc_hidden.*",
    r"re:.*\.ple\..*",
)

# ---------------------------------------------------------------------------
# Profile v2 (mixed-precision L4 breakthrough):
#   - W4A16-g128 Marlin: MoE experts + linear_attn + shared_expert (+ optional embed_tokens)
#   - W8A16-g128 Marlin: self_attn (lossless 8-bit full-attention quality!)
#                        + optional lm_head (halves 1.02 GB decode read & saves 478 MiB VRAM!)
# ---------------------------------------------------------------------------
V2_W4_LINEAR_PATTERNS = (
    r"re:.*\.experts\..*",
    r"re:.*\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    r"re:.*\.shared_expert\.(gate_proj|up_proj|down_proj)$",
)

V2_W8_SELF_ATTN_PATTERN = r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
V2_LM_HEAD_PATTERN = r"re:.*lm_head$"
V2_EMBED_TOKENS_PATTERN = r"re:.*embed_tokens$"

V2_BASE_IGNORE_PATTERNS = (
    r"re:.*visual.*",
    r"re:.*conv1d.*",
    r"re:.*in_proj_a.*",
    r"re:.*in_proj_b.*",
    r"re:.*indexer.*",
    r"re:.*mlp\.gate$",
    r"re:.*shared_expert_gate.*",
    r"re:.*hyper_connection.*",
    r"re:.*fc_embedding.*",
    r"re:.*fc_hidden.*",
    r"re:.*\.ple\..*",
)

_COMPILED_V1_TARGETS = tuple(re.compile(p.removeprefix("re:")) for p in QUANT_TARGET_PATTERNS)
_COMPILED_V2_W4_LINEAR = tuple(re.compile(p.removeprefix("re:")) for p in V2_W4_LINEAR_PATTERNS)
_COMPILED_V2_SELF_ATTN = re.compile(V2_W8_SELF_ATTN_PATTERN.removeprefix("re:"))
_COMPILED_V2_LM_HEAD = re.compile(V2_LM_HEAD_PATTERN.removeprefix("re:"))
_COMPILED_V2_EMBED = re.compile(V2_EMBED_TOKENS_PATTERN.removeprefix("re:"))


def module_name_from_weight_key(key: str) -> str | None:
    if not key.endswith(".weight"):
        return None
    return key[:-len(".weight")]


def target_bits_for_module(
    module_name: str,
    *,
    profile: str = "l4_v1",
    quantize_lm_head_bits: int | None = None,
    quantize_embed_bits: int | None = None,
) -> int | None:
    """Return target bitwidth (4 or 8) for module_name under profile, or None to keep BF16."""
    if "visual." in module_name or ".ple." in module_name:
        return None
    if profile == "l4_v1":
        return 4 if any(rx.search(module_name) for rx in _COMPILED_V1_TARGETS) else None
    if profile != "l4_v2":
        raise ValueError(f"Unknown quantization profile: {profile}")

    if quantize_lm_head_bits in (4, 8) and _COMPILED_V2_LM_HEAD.search(module_name):
        return quantize_lm_head_bits
    if quantize_embed_bits in (4, 8) and _COMPILED_V2_EMBED.search(module_name):
        return quantize_embed_bits
    if _COMPILED_V2_SELF_ATTN.search(module_name):
        return 8
    if any(rx.search(module_name) for rx in _COMPILED_V2_W4_LINEAR):
        return 4
    return None


def should_quantize_module(module_name: str, *, profile: str = "l4_v1", **kwargs) -> bool:
    """Return True iff module_name is quantized under the chosen profile (excluding visual/PLE)."""
    return target_bits_for_module(module_name, profile=profile, **kwargs) is not None


def _make_pack_group(targets: list[str], num_bits: int, group_size: int) -> dict:
    return {
        "targets": targets,
        "weights": {
            "num_bits": num_bits,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": group_size,
            "dynamic": False,
            "actorder": None,
            "observer": "mse",
        },
        "input_activations": None,
        "output_activations": None,
        "format": "pack-quantized",
    }


def build_quantization_config(
    group_size: int = GROUP_SIZE,
    *,
    profile: str = "l4_v1",
    quantize_lm_head_bits: int | None = None,
    quantize_embed_bits: int | None = None,
) -> dict:
    """Build exact compressed-tensors quantization_config for vLLM."""
    if profile == "l4_v1":
        return {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": _make_pack_group(list(QUANT_TARGET_PATTERNS), 4, group_size),
            },
            "ignore": list(QUANT_IGNORE_PATTERNS),
            "kv_cache_scheme": None,
            "sparsity_config": {},
        }

    if profile != "l4_v2":
        raise ValueError(f"Unknown quantization profile: {profile}")

    w4_targets = list(V2_W4_LINEAR_PATTERNS)
    w8_targets = [V2_W8_SELF_ATTN_PATTERN]
    ignore = list(V2_BASE_IGNORE_PATTERNS)

    if quantize_lm_head_bits == 8:
        w8_targets.append(V2_LM_HEAD_PATTERN)
    elif quantize_lm_head_bits == 4:
        w4_targets.append(V2_LM_HEAD_PATTERN)
    else:
        ignore.insert(0, "lm_head")

    config_groups = {
        "group_0": _make_pack_group(w4_targets, 4, group_size),
        "group_1": _make_pack_group(w8_targets, 8, group_size),
    }

    if quantize_embed_bits in (4, 8):
        config_groups["group_2"] = _make_pack_group([V2_EMBED_TOKENS_PATTERN], quantize_embed_bits, group_size)
    else:
        ignore.insert(0, r"re:.*embed_tokens.*")

    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": config_groups,
        "ignore": ignore,
        "kv_cache_scheme": None,
        "sparsity_config": {},
    }


def probe_vllm_qwen4_quant_support(group_size: int = GROUP_SIZE) -> dict:
    """Inspect live vLLM installation to verify whether Qwen4 wires quant_config into lm_head & embed_tokens."""
    result = dict(
        vllm_available=False,
        lm_head_w8_supported=False,
        embed_tokens_w4_supported=False,
        embed_tokens_w8_supported=False,
        details=[],
    )
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
        from vllm.model_executor.models.registry import ModelRegistry
    except Exception as exc:
        result["details"].append(f"vllm import unavailable in this env: {exc}")
        return result

    result["vllm_available"] = True
    # 1. Inspect Qwen4 model source files (including vllm/models/qwen4_exp/nvidia/model.py) to confirm quant_config wiring.
    import vllm as _vllm_pkg
    q4_src_chunks: list[str] = []
    q4_root = Path(_vllm_pkg.__file__).resolve().parent / "models" / "qwen4_exp"
    if q4_root.is_dir():
        for py_file in sorted(q4_root.rglob("*.py")):
            if py_file.name in ("model.py", "mtp.py"):
                try:
                    q4_src_chunks.append(py_file.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pass
    for arch in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"):
        try:
            cls = ModelRegistry.resolve_model_cls(arch)[0]
            q4_src_chunks.append(inspect.getsource(cls))
        except Exception:
            continue
    q4_src = "\n".join(q4_src_chunks)

    lm_head_wired = bool(re.search(r"ParallelLMHead\([^)]*quant_config\s*=\s*(?!None\b)", q4_src, re.S))
    embed_wired = bool(re.search(r"VocabParallelEmbedding\([^)]*quant_config\s*=\s*(?!None\b)", q4_src, re.S))
    result["details"].append(f"qwen4_source_wiring: lm_head={lm_head_wired}, embed_tokens={embed_wired} (q4_root={q4_root.is_dir()})")

    # 2. Verify CompressedTensorsConfig resolves a quantized scheme for ParallelLMHead (W8A16) without needing TP init.
    if lm_head_wired:
        try:
            cfg_dict = build_quantization_config(group_size=group_size, profile="l4_v2", quantize_lm_head_bits=8)
            ct_cfg = CompressedTensorsConfig.from_config(cfg_dict)
            lm_stub = object.__new__(ParallelLMHead)
            qm = ct_cfg.get_quant_method(lm_stub, prefix="lm_head")
            qm_name = type(qm).__name__
            scheme_name = type(getattr(qm, "scheme", None)).__name__
            is_quant = qm is not None and "Unquantized" not in qm_name
            result["lm_head_w8_supported"] = is_quant
            result["details"].append(f"ParallelLMHead(W8A16) -> {qm_name} (scheme={scheme_name})")
        except Exception as exc:
            result["details"].append(f"ParallelLMHead(W8A16) probe failed: {exc}")

    # 3. Verify CompressedTensorsConfig resolves W4A16 / W8A16 for VocabParallelEmbedding without needing TP init.
    if embed_wired:
        for bits, key in ((4, "embed_tokens_w4_supported"), (8, "embed_tokens_w8_supported")):
            try:
                cfg_dict = build_quantization_config(group_size=group_size, profile="l4_v2", quantize_embed_bits=bits)
                ct_cfg = CompressedTensorsConfig.from_config(cfg_dict)
                emb_stub = object.__new__(VocabParallelEmbedding)
                qm = ct_cfg.get_quant_method(emb_stub, prefix="model.language_model.embed_tokens")
                qm_name = type(qm).__name__
                scheme_name = type(getattr(qm, "scheme", None)).__name__
                is_quant = qm is not None and "Unquantized" not in qm_name
                result[key] = is_quant
                result["details"].append(f"VocabParallelEmbedding(W{bits}A16) -> {qm_name} (scheme={scheme_name})")
            except Exception as exc:
                result["details"].append(f"VocabParallelEmbedding(W{bits}A16) probe failed: {exc}")

    return result


def dequantize_fp8_blockwise(weight_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size: int = FP8_BLOCK) -> torch.Tensor:
    """Dequantize a 2D FP8 E4M3 block-quantized weight [N, K] with scale_inv [ceil(N/B), ceil(K/B)] to float32."""
    n, k = weight_fp8.shape
    s_expanded = scale_inv.float().repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    s_expanded = s_expanded[:n, :k]
    return weight_fp8.float() * s_expanded


def quantize_int_symmetric_mse(
    weight: torch.Tensor,
    *,
    num_bits: int = 4,
    group_size: int = GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize 2D float/bf16 weight [N, K] to symmetric INT4 [-8,7] or INT8 [-128,127] + BF16 scales via MSE search."""
    if num_bits not in (4, 8):
        raise ValueError(f"Unsupported num_bits={num_bits}; expected 4 or 8.")
    pack_factor = 32 // num_bits
    n, k = weight.shape
    if k % group_size != 0 or k % pack_factor != 0 or n % 8 != 0:
        raise ValueError(f"Tensor shape {(n, k)} incompatible with num_bits={num_bits}, group_size={group_size}.")

    qmin = -(1 << (num_bits - 1))
    qmax = (1 << (num_bits - 1)) - 1
    ratios = CLIP_SHRINK_RATIOS_4BIT if num_bits == 4 else CLIP_SHRINK_RATIOS_8BIT

    wg = weight.float().reshape(n, k // group_size, group_size)
    pos = wg.amax(-1, keepdim=True).clamp(min=0.0) / float(qmax)
    neg = (-wg.amin(-1, keepdim=True)).clamp(min=0.0) / float(-qmin)
    base = torch.maximum(pos, neg).clamp(min=1e-12)

    best_err = None
    best_scale = None
    for ratio in ratios:
        s = (base * ratio).to(torch.bfloat16).float().clamp(min=1e-30)
        q_try = torch.clamp(torch.round(wg / s), qmin, qmax)
        err = ((q_try * s - wg) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_scale = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, s, best_scale)
    q = torch.clamp(torch.round(wg / best_scale), qmin, qmax).to(torch.int8).reshape(n, k)
    rel_rmse = float((best_err.sum() / (wg ** 2).sum().clamp(min=1e-30)).sqrt().item())
    return q, best_scale.squeeze(-1).to(torch.bfloat16), rel_rmse


def quantize_int4_symmetric_mse(weight: torch.Tensor, group_size: int = GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Backwards-compatible wrapper for 4-bit symmetric MSE quantization."""
    return quantize_int_symmetric_mse(weight, num_bits=4, group_size=group_size)


def pack_int_to_int32(q: torch.Tensor, num_bits: int = 4) -> torch.Tensor:
    """Pack int8 [N, K] into compressed-tensors int32 [N, K//(32//num_bits)] layout (offset +2^(b-1), LSB first)."""
    if num_bits not in (4, 8):
        raise ValueError(f"Unsupported num_bits={num_bits}; expected 4 or 8.")
    pack_factor = 32 // num_bits
    offset = 1 << (num_bits - 1)
    n, k = q.shape
    if k % pack_factor != 0:
        raise ValueError(f"Last dimension K={k} must be divisible by {pack_factor} for INT{num_bits} packing.")
    u = (q.to(torch.int32) + offset).reshape(n, k // pack_factor, pack_factor)
    shifts = torch.arange(pack_factor, device=q.device, dtype=torch.int32) * num_bits
    return (u << shifts).sum(-1, dtype=torch.int32)


def pack_int4_to_int32(q: torch.Tensor) -> torch.Tensor:
    """Backwards-compatible wrapper for 4-bit packing."""
    return pack_int_to_int32(q, num_bits=4)


def self_test_pack_layout(device: torch.device) -> None:
    """Verify pack_int_to_int32 matches compressed_tensors (if installed) for both INT4 and INT8."""
    w = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
    for num_bits in (4, 8):
        pack_factor = 32 // num_bits
        mask = (1 << num_bits) - 1
        offset = 1 << (num_bits - 1)
        q, s, rel = quantize_int_symmetric_mse(w, num_bits=num_bits, group_size=GROUP_SIZE)
        packed = pack_int_to_int32(q, num_bits=num_bits)
        assert packed.shape == (64, 256 // pack_factor) and packed.dtype == torch.int32
        shifts = torch.arange(pack_factor, device=device, dtype=torch.int32) * num_bits
        unpacked = (((packed.unsqueeze(-1) >> shifts) & mask) - offset).reshape(64, 256).to(torch.int8)
        assert torch.equal(unpacked, q), f"INT{num_bits} unpack roundtrip mismatch!"
        try:
            from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
            ref = pack_to_int32(q.cpu(), num_bits)
            assert torch.equal(ref, packed.cpu()), f"INT{num_bits} pack layout differs from compressed_tensors.pack_to_int32!"
            print(f"[self-test] INT{num_bits} pack_int_to_int32 matches compressed_tensors exactly (rel_rmse={rel:.4f}).", flush=True)
        except ImportError:
            print(f"[self-test] INT{num_bits} roundtrip passed (compressed_tensors not installed; rel_rmse={rel:.4f}).", flush=True)


def _fetch_json(url: str) -> dict:
    with urlopen(url, timeout=60) as resp:
        return json.load(resp)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path, expected_size: int | None = None, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and (expected_size is None or dst.stat().st_size == expected_size):
        if not expected_sha256 or _sha256_file(dst) == expected_sha256:
            return
    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "-fsSL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(dst), url],
            check=True,
        )
    else:
        urlretrieve(url, dst)
    if expected_size is not None and dst.stat().st_size != expected_size:
        raise RuntimeError(f"Download size mismatch for {dst.name}: got {dst.stat().st_size}, expected {expected_size}")
    if expected_sha256 and _sha256_file(dst) != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {dst.name}!")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _shard_changes_between_v1_and_v2(keys: list[str], *, quantize_lm_head_bits: int | None, quantize_embed_bits: int | None) -> bool:
    """Return True if any weight tensor in this source shard has a different quantization bitwidth in v2 vs v1."""
    for k in keys:
        mod = module_name_from_weight_key(k)
        if not mod:
            continue
        b1 = target_bits_for_module(mod, profile="l4_v1")
        b2 = target_bits_for_module(
            mod,
            profile="l4_v2",
            quantize_lm_head_bits=quantize_lm_head_bits,
            quantize_embed_bits=quantize_embed_bits,
        )
        if b1 != b2:
            return True
    return False


def stream_quantize_qwen4_for_l4(
    *,
    out_dir: Path,
    temp_dir: Path,
    device_str: str = "cuda:0",
    profile: str = "l4_v1",
    quantize_lm_head_bits: int | None = None,
    quantize_embed_bits: int | None = None,
    auto_probe_vllm: bool = True,
    reuse_v1_dir: Path | None = None,
    keep_visual: bool = False,
    delete_temp_shards: bool = True,
    verify_source_sha: bool = True,
) -> dict:
    """Stream all 33 shards of Qwen/Qwen4-35B-A3B-FP8 into a custom L4 checkpoint (v1 uniform W4 or v2 mixed W4/W8)."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    self_test_pack_layout(device)

    probe_info = None
    if profile == "l4_v2" and auto_probe_vllm:
        probe_info = probe_vllm_qwen4_quant_support(group_size=GROUP_SIZE)
        print(f"[v2 probe] {json.dumps(probe_info)}", flush=True)
        if quantize_lm_head_bits is None and probe_info["lm_head_w8_supported"]:
            quantize_lm_head_bits = 8
        elif quantize_lm_head_bits == 8 and probe_info["vllm_available"] and not probe_info["lm_head_w8_supported"]:
            print("[v2 probe] ParallelLMHead W8A16 not wired in installed vLLM; keeping lm_head BF16.", flush=True)
            quantize_lm_head_bits = None

        if quantize_embed_bits is None:
            if probe_info["embed_tokens_w4_supported"]:
                quantize_embed_bits = 4
            elif probe_info["embed_tokens_w8_supported"]:
                quantize_embed_bits = 8
        elif quantize_embed_bits in (4, 8) and probe_info["vllm_available"]:
            ok = probe_info["embed_tokens_w4_supported"] if quantize_embed_bits == 4 else probe_info["embed_tokens_w8_supported"]
            if not ok:
                print(f"[v2 probe] VocabParallelEmbedding W{quantize_embed_bits}A16 not wired in installed vLLM; keeping embed_tokens BF16.", flush=True)
                quantize_embed_bits = None

    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    hub = "https://huggingface.co"
    info = _fetch_json(f"{hub}/api/models/{SOURCE_REPO_ID}/revision/{SOURCE_REVISION}?blobs=true")
    if info.get("sha") != SOURCE_REVISION or info.get("cardData", {}).get("license") != SOURCE_LICENSE:
        raise RuntimeError("Source Qwen4-35B-A3B-FP8 revision or license mismatch!")
    siblings = {entry["rfilename"]: entry for entry in info["siblings"]}

    src_config = _fetch_json(f"{hub}/{SOURCE_REPO_ID}/resolve/{SOURCE_REVISION}/config.json")
    src_index = _fetch_json(f"{hub}/{SOURCE_REPO_ID}/resolve/{SOURCE_REVISION}/model.safetensors.index.json")
    src_weight_map: dict[str, str] = src_index["weight_map"]

    # Copy tokenizer / processor / chat_template auxiliary files first.
    for fname in siblings:
        if fname.endswith(".safetensors") or fname in ("config.json", "model.safetensors.index.json", ".gitattributes", "README.md"):
            continue
        dst = out_dir / fname
        if not dst.is_file():
            if reuse_v1_dir and (reuse_v1_dir / fname).is_file():
                _link_or_copy(reuse_v1_dir / fname, dst)
            else:
                url = f"{hub}/{SOURCE_REPO_ID}/resolve/{SOURCE_REVISION}/{fname}"
                _download_file(url, dst, expected_size=siblings[fname].get("size"))

    shards = sorted(set(src_weight_map.values()))
    shard_to_keys: dict[str, list[str]] = {s: [] for s in shards}
    for k, s in src_weight_map.items():
        shard_to_keys[s].append(k)

    new_weight_map: dict[str, str] = {}
    stats = dict(
        profile=profile,
        source_repo=SOURCE_REPO_ID,
        source_revision=SOURCE_REVISION,
        group_size=GROUP_SIZE,
        quantize_lm_head_bits=quantize_lm_head_bits,
        quantize_embed_bits=quantize_embed_bits,
        vllm_probe=probe_info,
        keep_visual=keep_visual,
        reused_v1_shards=0,
        quantized_w4_tensors=0,
        quantized_w8_tensors=0,
        quantized_tensors=0,
        copied_ple_tensors=0,
        copied_bf16_tensors=0,
        skipped_visual_tensors=0,
        gpu_weight_bytes=0,
        ple_weight_bytes=0,
        max_rel_rmse=0.0,
    )
    t0 = time.perf_counter()

    for idx_num, shard_name in enumerate(shards, start=1):
        keys = shard_to_keys[shard_name]
        if not keep_visual and all(k.startswith("model.visual.") for k in keys):
            stats["skipped_visual_tensors"] += len(keys)
            print(f"[{idx_num:02d}/{len(shards)}] Skipping pure-visual shard {shard_name} ({len(keys)} tensors)", flush=True)
            continue

        is_pure_ple = all(PLE_TABLE_SUBSTR in k for k in keys)
        tag = "w4a16-l4" if profile == "l4_v1" else "l4-v2"
        out_shard_name = f"model-fp8-ple-{idx_num:05d}.safetensors" if is_pure_ple else f"model-{tag}-{idx_num:05d}.safetensors"
        out_shard_path = out_dir / out_shard_name
        done_marker = out_dir / (out_shard_name + ".done.json")

        if done_marker.is_file() and out_shard_path.is_file():
            done_meta = json.loads(done_marker.read_text(encoding="utf-8"))
            for k in done_meta["keys"]:
                new_weight_map[k] = out_shard_name
            stats["gpu_weight_bytes"] += done_meta["gpu_bytes"]
            stats["ple_weight_bytes"] += done_meta["ple_bytes"]
            print(f"[{idx_num:02d}/{len(shards)}] Resume hit: {out_shard_name}", flush=True)
            continue

        # Fast path: reuse unchanged pure-PLE or unchanged v1/v2 shards directly from a cached local/Drive checkpoint!
        if reuse_v1_dir is not None:
            candidate_names = (
                [f"model-fp8-ple-{idx_num:05d}.safetensors"]
                if is_pure_ple
                else [f"model-l4-v2-{idx_num:05d}.safetensors", f"model-w4a16-l4-{idx_num:05d}.safetensors"]
            )
            can_reuse = is_pure_ple or (
                profile == "l4_v2"
                and not _shard_changes_between_v1_and_v2(
                    keys,
                    quantize_lm_head_bits=quantize_lm_head_bits,
                    quantize_embed_bits=quantize_embed_bits,
                )
            )
            reused = False
            if can_reuse:
                for cand_name in candidate_names:
                    v1_shard_path = reuse_v1_dir / cand_name
                    v1_done_marker = reuse_v1_dir / (cand_name + ".done.json")
                    if v1_shard_path.is_file() and v1_done_marker.is_file():
                        v1_meta = json.loads(v1_done_marker.read_text(encoding="utf-8"))
                        _link_or_copy(v1_shard_path, out_shard_path)
                        for k in v1_meta["keys"]:
                            new_weight_map[k] = out_shard_name
                        done_marker.write_text(json.dumps(v1_meta), encoding="utf-8")
                        stats["gpu_weight_bytes"] += v1_meta["gpu_bytes"]
                        stats["ple_weight_bytes"] += v1_meta["ple_bytes"]
                        stats["reused_v1_shards"] += 1
                        print(
                            f"[{idx_num:02d}/{len(shards)}] Reused unchanged shard {cand_name} -> {out_shard_name} "
                            f"(GPU={v1_meta['gpu_bytes']/1024**3:.2f} GiB, PLE={v1_meta['ple_bytes']/1024**3:.2f} GiB)",
                            flush=True,
                        )
                        reused = True
                        break
            if reused:
                continue

        meta = siblings[shard_name]
        expected_sha = meta.get("lfs", {}).get("sha256") if verify_source_sha else None
        url = f"{hub}/{SOURCE_REPO_ID}/resolve/{SOURCE_REVISION}/{shard_name}"

        if is_pure_ple:
            _download_file(url, out_shard_path, expected_size=meta["size"], expected_sha256=expected_sha)
            for k in keys:
                new_weight_map[k] = out_shard_name
            sz = out_shard_path.stat().st_size
            stats["copied_ple_tensors"] += len(keys)
            stats["ple_weight_bytes"] += sz
            done_marker.write_text(json.dumps({"keys": keys, "gpu_bytes": 0, "ple_bytes": sz}), encoding="utf-8")
            print(f"[{idx_num:02d}/{len(shards)}] Copied pure FP8-PLE shard -> {out_shard_name} ({sz/1024**3:.2f} GiB)", flush=True)
            continue

        tmp_shard = temp_dir / shard_name
        _download_file(url, tmp_shard, expected_size=meta["size"], expected_sha256=expected_sha)

        extra_scales: dict[str, torch.Tensor] = {}
        needed_extra_shards: set[str] = set()
        key_set = set(keys)
        for k in keys:
            if k.endswith(".weight"):
                sc_key = k + "_scale_inv"
                if sc_key in src_weight_map and sc_key not in key_set:
                    needed_extra_shards.add(src_weight_map[sc_key])
        for ex_shard in sorted(needed_extra_shards):
            ex_path = temp_dir / ex_shard
            ex_meta = siblings[ex_shard]
            _download_file(
                f"{hub}/{SOURCE_REPO_ID}/resolve/{SOURCE_REVISION}/{ex_shard}",
                ex_path,
                expected_size=ex_meta["size"],
                expected_sha256=ex_meta.get("lfs", {}).get("sha256") if verify_source_sha else None,
            )
            with safe_open(str(ex_path), framework="pt", device="cpu") as sf_ex:
                for ek in sf_ex.keys():
                    if ek.endswith(".weight_scale_inv"):
                        extra_scales[ek] = sf_ex.get_tensor(ek)

        t_shard = time.perf_counter()
        out_tensors: dict[str, torch.Tensor] = {}
        shard_gpu_bytes = 0
        shard_ple_bytes = 0

        with safe_open(str(tmp_shard), framework="pt", device="cpu") as sf:
            sf_keys = list(sf.keys())
            sf_key_set = set(sf_keys)
            for k in sf_keys:
                if not keep_visual and k.startswith("model.visual."):
                    stats["skipped_visual_tensors"] += 1
                    continue
                if k.endswith(".weight_scale_inv"):
                    paired_mod = k[:-len(".weight_scale_inv")]
                    if target_bits_for_module(
                        paired_mod,
                        profile=profile,
                        quantize_lm_head_bits=quantize_lm_head_bits,
                        quantize_embed_bits=quantize_embed_bits,
                    ) is not None:
                        continue

                if PLE_TABLE_SUBSTR in k:
                    t = sf.get_tensor(k).contiguous()
                    out_tensors[k] = t
                    shard_ple_bytes += t.numel() * t.element_size()
                    stats["copied_ple_tensors"] += 1
                    continue

                mod = module_name_from_weight_key(k)
                bits = (
                    target_bits_for_module(
                        mod,
                        profile=profile,
                        quantize_lm_head_bits=quantize_lm_head_bits,
                        quantize_embed_bits=quantize_embed_bits,
                    )
                    if mod
                    else None
                )
                if mod and bits in (4, 8):
                    raw_w = sf.get_tensor(k)
                    pack_factor = 32 // bits
                    if raw_w.ndim == 2 and raw_w.shape[1] % GROUP_SIZE == 0 and raw_w.shape[1] % pack_factor == 0 and raw_w.shape[0] % 8 == 0:
                        sc_key = k + "_scale_inv"
                        if raw_w.dtype == torch.float8_e4m3fn:
                            sc_inv = sf.get_tensor(sc_key) if sc_key in sf_key_set else extra_scales[sc_key]
                            w_fp32 = dequantize_fp8_blockwise(raw_w.to(device), sc_inv.to(device), block_size=FP8_BLOCK)
                        else:
                            w_fp32 = raw_w.to(device)
                        q, s, rel = quantize_int_symmetric_mse(w_fp32, num_bits=bits, group_size=GROUP_SIZE)
                        packed = pack_int_to_int32(q, num_bits=bits).cpu().contiguous()
                        s_cpu = s.cpu().contiguous()
                        shape_t = torch.tensor(list(raw_w.shape), dtype=torch.int64)
                        out_tensors[f"{mod}.weight_packed"] = packed
                        out_tensors[f"{mod}.weight_scale"] = s_cpu
                        out_tensors[f"{mod}.weight_shape"] = shape_t
                        shard_gpu_bytes += (
                            packed.numel() * packed.element_size()
                            + s_cpu.numel() * s_cpu.element_size()
                            + shape_t.numel() * shape_t.element_size()
                        )
                        stats["quantized_tensors"] += 1
                        if bits == 4:
                            stats["quantized_w4_tensors"] += 1
                        else:
                            stats["quantized_w8_tensors"] += 1
                        if rel > stats["max_rel_rmse"]:
                            stats["max_rel_rmse"] = round(rel, 5)
                        del w_fp32, q, s
                        continue

                t = sf.get_tensor(k).contiguous()
                out_tensors[k] = t
                shard_gpu_bytes += t.numel() * t.element_size()
                stats["copied_bf16_tensors"] += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if out_tensors:
            tmp_out = out_shard_path.with_suffix(".safetensors.tmp")
            save_file(out_tensors, str(tmp_out), metadata={"format": "pt"})
            tmp_out.replace(out_shard_path)
            for k in out_tensors:
                new_weight_map[k] = out_shard_name
            done_marker.write_text(
                json.dumps({"keys": list(out_tensors.keys()), "gpu_bytes": shard_gpu_bytes, "ple_bytes": shard_ple_bytes}),
                encoding="utf-8",
            )
            stats["gpu_weight_bytes"] += shard_gpu_bytes
            stats["ple_weight_bytes"] += shard_ple_bytes
            print(
                f"[{idx_num:02d}/{len(shards)}] {shard_name} -> {out_shard_name} | "
                f"{len(out_tensors)} tensors | GPU={shard_gpu_bytes/1024**3:.2f} GiB | "
                f"{time.perf_counter()-t_shard:.1f}s (total {time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

        if delete_temp_shards and tmp_shard.is_file():
            tmp_shard.unlink()

    total_disk_bytes = sum((out_dir / f).stat().st_size for f in set(new_weight_map.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_disk_bytes}, "weight_map": dict(sorted(new_weight_map.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    out_cfg = json.loads(json.dumps(src_config))
    out_cfg.setdefault("text_config", {})["ple_embedding_dtype"] = "float8_e4m3fn"
    out_cfg["quantization_config"] = build_quantization_config(
        group_size=GROUP_SIZE,
        profile=profile,
        quantize_lm_head_bits=quantize_lm_head_bits,
        quantize_embed_bits=quantize_embed_bits,
    )
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    stats["total_disk_gib"] = round(total_disk_bytes / 1024**3, 3)
    stats["gpu_weight_gib"] = round(stats["gpu_weight_bytes"] / 1024**3, 3)
    stats["ple_weight_gib"] = round(stats["ple_weight_bytes"] / 1024**3, 3)
    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "l4_quant_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] Qwen4-35B-A3B ({profile}) ready at {out_dir}\n"
        f"  GPU weights: {stats['gpu_weight_gib']:.2f} GiB | FP8-PLE (offloaded): {stats['ple_weight_gib']:.2f} GiB | "
        f"lm_head_bits={quantize_lm_head_bits} | embed_bits={quantize_embed_bits} | "
        f"reused_v1_shards={stats['reused_v1_shards']} | Total disk: {stats['total_disk_gib']:.2f} GiB | Elapsed: {stats['elapsed_seconds']}s",
        flush=True,
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for quantized checkpoint.")
    parser.add_argument("--temp", type=Path, default=Path("/tmp/qwen4_fp8_shards"), help="Temporary shard staging dir.")
    parser.add_argument("--profile", choices=("l4_v1", "l4_v2"), default="l4_v2")
    parser.add_argument("--lm-head-bits", type=int, choices=(4, 8), default=None, help="Force lm_head bits (default: auto-probe W8).")
    parser.add_argument("--embed-bits", type=int, choices=(4, 8), default=None, help="Force embed_tokens bits (default: auto-probe W4/W8).")
    parser.add_argument("--no-auto-probe", action="store_true", help="Skip live vLLM quant_config probing.")
    parser.add_argument("--reuse-v1-dir", type=Path, default=None, help="Optional cached v1 checkpoint dir to hardlink/copy unchanged shards from.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--keep-visual", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--skip-sha", action="store_true")
    args = parser.parse_args()
    stream_quantize_qwen4_for_l4(
        out_dir=args.out,
        temp_dir=args.temp,
        device_str=args.device,
        profile=args.profile,
        quantize_lm_head_bits=args.lm_head_bits,
        quantize_embed_bits=args.embed_bits,
        auto_probe_vllm=not args.no_auto_probe,
        reuse_v1_dir=args.reuse_v1_dir,
        keep_visual=args.keep_visual,
        delete_temp_shards=not args.keep_temp,
        verify_source_sha=not args.skip_sha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
