from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


GPT_OSS_KERNELS_MIN_VERSION = (0, 12, 0)
GPT_OSS_DEFAULT_GPU_MEMORY_RESERVE_MB = 2048
GPT_OSS_DEFAULT_MIN_FREE_GPU_MB = 8192
GPT_OSS_DEFAULT_GPU_MEMORY_FRACTION = 0.92
MISTRAL3_DEFAULT_MIN_TOTAL_FREE_GPU_MB = 57000
MISTRAL3_DEFAULT_GPU_MEMORY_RESERVE_MB = 6144
MISTRAL3_DEFAULT_GPU_MEMORY_FRACTION = 0.80


@dataclass
class LoadedModel:
    tokenizer: AutoTokenizer
    model: torch.nn.Module
    device: str
    model_name: str | None = None


@dataclass
class GPUMemory:
    logical_index: int
    physical_index: str
    uuid: str
    total_mb: int
    used_mb: int
    free_mb: int


def resolve_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[key]


def _is_gpt_oss_model(model_name: str) -> bool:
    key = model_name.lower().replace("_", "-")
    return "gpt-oss" in key


def _is_mistral3_model(model_name: str) -> bool:
    key = model_name.lower().replace("_", "-")
    return "mistral-small-3." in key or "mistral3" in key


def _parse_version_tuple(version: str) -> tuple[int, int, int]:
    parts = [int(x) for x in re.findall(r"\d+", version.split("+", 1)[0])[:3]]
    return tuple((parts + [0, 0, 0])[:3])


def _require_gpt_oss_kernels(model_name: str) -> None:
    if not _is_gpt_oss_model(model_name):
        return
    if os.environ.get("ALLOW_GPT_OSS_WITHOUT_KERNELS") == "1":
        return

    min_version = ".".join(str(x) for x in GPT_OSS_KERNELS_MIN_VERSION)
    try:
        installed = importlib.metadata.version("kernels")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"{model_name} uses MXFP4 weights and requires kernels>={min_version}. "
            "Without it, Transformers dequantizes the model to bf16, which can OOM "
            "during hidden-state extraction. Install it with: "
            f"{sys.executable} -m pip install 'kernels>={min_version}'"
        ) from exc

    if _parse_version_tuple(installed) < GPT_OSS_KERNELS_MIN_VERSION:
        raise RuntimeError(
            f"{model_name} requires kernels>={min_version}, but kernels=={installed} is installed. "
            f"Upgrade it with: {sys.executable} -m pip install -U 'kernels>={min_version}'"
        )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer number of MiB, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {raw!r}") from exc


def _run_nvidia_smi(args: list[str]) -> str:
    try:
        return subprocess.check_output(["nvidia-smi", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


def _parse_int_mb(value: str) -> int:
    match = re.search(r"\d+", value)
    return int(match.group(0)) if match else 0


def _all_gpu_memory() -> list[dict[str, str | int]]:
    out = _run_nvidia_smi([
        "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ])
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 5:
            continue
        rows.append(
            {
                "index": parts[0],
                "uuid": parts[1],
                "total_mb": _parse_int_mb(parts[2]),
                "used_mb": _parse_int_mb(parts[3]),
                "free_mb": _parse_int_mb(parts[4]),
            }
        )
    return rows


def _visible_gpu_memory() -> list[GPUMemory]:
    rows = _all_gpu_memory()
    if not rows:
        return []

    by_index = {str(row["index"]): row for row in rows}
    by_uuid = {str(row["uuid"]): row for row in rows}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or visible.strip() == "":
        selected = rows
    else:
        selected = []
        for item in [x.strip() for x in visible.split(",") if x.strip()]:
            if item in {"-1", "none", "None"}:
                selected = []
                break
            row = by_index.get(item) or by_uuid.get(item)
            if row is not None:
                selected.append(row)

    return [
        GPUMemory(
            logical_index=i,
            physical_index=str(row["index"]),
            uuid=str(row["uuid"]),
            total_mb=int(row["total_mb"]),
            used_mb=int(row["used_mb"]),
            free_mb=int(row["free_mb"]),
        )
        for i, row in enumerate(selected)
    ]


def _gpu_process_report() -> str:
    gpu_rows = _all_gpu_memory()
    uuid_to_index = {str(row["uuid"]): str(row["index"]) for row in gpu_rows}
    out = _run_nvidia_smi([
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    lines = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        uuid, pid, name, used = parts
        gpu_index = uuid_to_index.get(uuid, uuid)
        lines.append(f"  GPU {gpu_index}: pid={pid}, process={name}, used={_parse_int_mb(used)} MiB")
    return "\n".join(lines) if lines else "  No active compute processes reported by nvidia-smi."


def _format_gpu_snapshot(gpus: list[GPUMemory] | None = None) -> str:
    gpus = _visible_gpu_memory() if gpus is None else gpus
    if not gpus:
        return "No visible NVIDIA GPU memory information was available."
    lines = [
        (
            f"  visible cuda:{g.logical_index} / physical GPU {g.physical_index}: "
            f"free={g.free_mb} MiB, used={g.used_mb} MiB, total={g.total_mb} MiB"
        )
        for g in gpus
    ]
    lines.append("Active GPU processes:")
    lines.append(_gpu_process_report())
    return "\n".join(lines)

def _require_mistral3_memory(model_name: str, device_map: str) -> None:
    if not _is_mistral3_model(model_name):
        return
    if os.environ.get("ALLOW_MISTRAL3_CPU_OFFLOAD") == "1":
        return
    if device_map not in {"auto", "balanced", "balanced_low_0", "sequential"}:
        return
    if not torch.cuda.is_available():
        return
    gpus = _visible_gpu_memory()
    if not gpus:
        return
    required_mb = _env_int(
        "MISTRAL3_MIN_TOTAL_FREE_GPU_MB",
        MISTRAL3_DEFAULT_MIN_TOTAL_FREE_GPU_MB,
    )
    free_mb = sum(gpu.free_mb for gpu in gpus)
    if free_mb < required_mb:
        raise RuntimeError(
            f"{model_name} needs about 55 GB of GPU RAM in bf16/fp16, but the visible GPUs "
            f"currently have only {free_mb} MiB free in total.\n{_format_gpu_snapshot(gpus)}\n"
            "Wait for both GPUs to be clear, or set ALLOW_MISTRAL3_CPU_OFFLOAD=1 for deliberate CPU offload."
        )


def _gpt_oss_max_memory(device_map: str) -> dict[int | str, str] | None:
    if os.environ.get("DISABLE_GPT_OSS_AUTO_MAX_MEMORY") == "1":
        return None
    if device_map not in {"auto", "balanced", "balanced_low_0", "sequential"}:
        return None
    if not torch.cuda.is_available():
        return None

    gpus = _visible_gpu_memory()
    if not gpus:
        return None

    min_free_mb = _env_int("GPT_OSS_MIN_FREE_GPU_MB", GPT_OSS_DEFAULT_MIN_FREE_GPU_MB)
    reserve_mb = _env_int("GPT_OSS_GPU_MEMORY_RESERVE_MB", GPT_OSS_DEFAULT_GPU_MEMORY_RESERVE_MB)
    fraction = _env_float("GPT_OSS_GPU_MEMORY_FRACTION", GPT_OSS_DEFAULT_GPU_MEMORY_FRACTION)
    explicit_mb = os.environ.get("GPT_OSS_MAX_MEMORY_MB")
    cpu_memory = os.environ.get("GPT_OSS_CPU_MAX_MEMORY", "128GiB")

    max_memory: dict[int | str, str] = {}
    insufficient = []
    for gpu in gpus:
        if gpu.free_mb < min_free_mb:
            insufficient.append(gpu)
            continue
        per_gpu_mb = os.environ.get(f"GPT_OSS_MAX_MEMORY_MB_GPU_{gpu.logical_index}")
        if per_gpu_mb:
            usable_mb = _env_int(f"GPT_OSS_MAX_MEMORY_MB_GPU_{gpu.logical_index}", 0)
        elif explicit_mb:
            usable_mb = _env_int("GPT_OSS_MAX_MEMORY_MB", 0)
        else:
            usable_mb = min(
                int(gpu.free_mb - reserve_mb),
                int(gpu.total_mb * fraction),
            )
        if usable_mb <= 0:
            insufficient.append(gpu)
            continue
        max_memory[gpu.logical_index] = f"{usable_mb}MiB"

    if insufficient:
        raise RuntimeError(
            "Insufficient free GPU memory before loading GPT-OSS. "
            f"Need at least GPT_OSS_MIN_FREE_GPU_MB={min_free_mb} MiB free on each visible GPU.\n"
            f"{_format_gpu_snapshot(gpus)}\n"
            "Free the listed GPU processes, choose a less busy GPU with CUDA_VISIBLE_DEVICES, "
            "or lower GPU usage with GPT_OSS_MAX_MEMORY_MB=<MiB> if CPU offload is acceptable."
        )

    max_memory["cpu"] = cpu_memory
    gpu_bits = ", ".join(f"cuda:{k}={v}" for k, v in max_memory.items() if isinstance(k, int))
    print(
        f"[model_utils] GPT-OSS load max_memory: {gpu_bits}, cpu={cpu_memory}. "
        "Set GPT_OSS_MAX_MEMORY_MB to override or DISABLE_GPT_OSS_AUTO_MAX_MEMORY=1 to disable.",
        file=sys.stderr,
    )
    return max_memory



def _mistral3_max_memory(device_map: str) -> dict[int | str, str] | None:
    if os.environ.get("ALLOW_MISTRAL3_CPU_OFFLOAD") != "1":
        return None
    if device_map not in {"auto", "balanced", "balanced_low_0", "sequential"}:
        return None
    if not torch.cuda.is_available():
        return None

    gpus = _visible_gpu_memory()
    if not gpus:
        return None

    reserve_mb = _env_int(
        "MISTRAL3_GPU_MEMORY_RESERVE_MB",
        MISTRAL3_DEFAULT_GPU_MEMORY_RESERVE_MB,
    )
    fraction = _env_float(
        "MISTRAL3_GPU_MEMORY_FRACTION",
        MISTRAL3_DEFAULT_GPU_MEMORY_FRACTION,
    )
    explicit_mb = os.environ.get("MISTRAL3_MAX_MEMORY_MB")
    cpu_memory = os.environ.get("MISTRAL3_CPU_MAX_MEMORY", "160GiB")

    max_memory: dict[int | str, str] = {}
    for gpu in gpus:
        per_gpu_name = f"MISTRAL3_MAX_MEMORY_MB_GPU_{gpu.logical_index}"
        if os.environ.get(per_gpu_name):
            usable_mb = _env_int(per_gpu_name, 0)
        elif explicit_mb:
            usable_mb = _env_int("MISTRAL3_MAX_MEMORY_MB", 0)
        else:
            usable_mb = min(
                int(gpu.free_mb - reserve_mb),
                int(gpu.total_mb * fraction),
            )
        if usable_mb <= 0 or usable_mb >= gpu.free_mb:
            raise RuntimeError(
                f"Invalid Mistral max_memory for cuda:{gpu.logical_index}: {usable_mb} MiB "
                f"with only {gpu.free_mb} MiB free. Leave activation headroom with "
                f"{per_gpu_name}=<MiB>."
            )
        max_memory[gpu.logical_index] = f"{usable_mb}MiB"

    max_memory["cpu"] = cpu_memory
    gpu_bits = ", ".join(f"cuda:{k}={v}" for k, v in max_memory.items() if isinstance(k, int))
    print(
        f"[model_utils] Mistral CPU offload enabled: {gpu_bits}, cpu={cpu_memory}.",
        file=sys.stderr,
    )
    return max_memory


def _model_load_kwargs(model_name: str, device_map: str) -> dict:
    kwargs = {}
    if _is_gpt_oss_model(model_name):
        max_memory = _gpt_oss_max_memory(device_map)
        if max_memory:
            kwargs["max_memory"] = max_memory
    elif _is_mistral3_model(model_name):
        max_memory = _mistral3_max_memory(device_map)
        if max_memory:
            kwargs["max_memory"] = max_memory
    return kwargs


def _raise_model_load_error(model_name: str, exc: RuntimeError) -> None:
    message = str(exc)
    lower = message.lower()
    if _is_gpt_oss_model(model_name) and (
        "out of memory" in lower
        or "automatic conversion" in lower
        or "mxfp4" in lower
    ):
        raise RuntimeError(
            f"Failed to load {model_name}, most likely because GPT-OSS MXFP4 conversion "
            "ran out of usable GPU memory.\n"
            f"{_format_gpu_snapshot()}\n"
            "Recommended fixes: free competing GPU processes; set CUDA_VISIBLE_DEVICES to a less busy GPU; "
            "or force more CPU offload with GPT_OSS_MAX_MEMORY_MB=<MiB> "
            "(for example GPT_OSS_MAX_MEMORY_MB=20000 on a 32 GB GPU).\n"
            f"Original error: {message}"
        ) from exc
    if _is_mistral3_model(model_name) and (
        "out of memory" in lower
        or "not enough memory" in lower
        or "meta device" in lower
    ):
        raise RuntimeError(
            f"Failed to load {model_name} with the configured GPU/CPU placement.\n"
            f"{_format_gpu_snapshot()}\n"
            "Enable controlled BF16 CPU offload with ALLOW_MISTRAL3_CPU_OFFLOAD=1 and "
            "reserve activation memory using MISTRAL3_MAX_MEMORY_MB_GPU_0 and "
            "MISTRAL3_MAX_MEMORY_MB_GPU_1.\n"
            f"Original error: {message}"
        ) from exc
    raise exc


def load_hf_model(
    model_name: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> LoadedModel:
    _require_gpt_oss_kernels(model_name)
    torch_dtype = resolve_dtype(dtype)
    _require_mistral3_memory(model_name, device_map)
    effective_trust_remote_code = trust_remote_code or ("gpt-oss" in model_name.lower())
    model_kwargs = _model_load_kwargs(model_name, device_map)
    if _is_mistral3_model(model_name):
        try:
            from transformers import MistralCommonBackend

            tokenizer = MistralCommonBackend.from_pretrained(model_name)
        except (ImportError, OSError, ValueError) as tokenizer_exc:
            raise RuntimeError(
                f"Could not load the official Mistral tokenizer for {model_name}. "
                "Install mistral-common>=1.6.2 in this environment and retry."
            ) from tokenizer_exc
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=effective_trust_remote_code,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=effective_trust_remote_code,
    )
    model_loader = (
        AutoModelForImageTextToText
        if getattr(config, "model_type", "") == "mistral3"
        else AutoModelForCausalLM
    )
    try:
        model = model_loader.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=effective_trust_remote_code,
            **model_kwargs,
        )
    except RuntimeError as exc:
        _raise_model_load_error(model_name, exc)
    model.eval()
    device = next(model.parameters()).device.type
    return LoadedModel(tokenizer=tokenizer, model=model, device=device, model_name=model_name)


def _input_device(model) -> torch.device:
    # Safe for normal models and for accelerate device_map="auto" models.
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _validate_input_ids(model, input_ids: torch.Tensor) -> None:
    embeddings = model.get_input_embeddings()
    vocab_size = int(embeddings.num_embeddings)
    min_id = int(input_ids.min().item())
    max_id = int(input_ids.max().item())
    if min_id < 0 or max_id >= vocab_size:
        raise ValueError(
            f"Tokenizer/model vocabulary mismatch: token IDs span [{min_id}, {max_id}], "
            f"but the input embedding table has {vocab_size} rows."
        )


def hidden_state_forward(model, **kwargs):
    """Run a model only far enough to collect hidden states.

    AutoModelForCausalLM forward passes still compute lm_head logits, which can
    be a large [batch, tokens, vocab] allocation. That is unnecessary for the
    affect-vector pipeline and can OOM large vocab/MoE models such as GPT-OSS.
    Prefer the decoder backbone when the CausalLM wrapper exposes one.
    """
    kwargs = dict(kwargs)
    kwargs["output_hidden_states"] = True
    kwargs["use_cache"] = False

    backbone = getattr(model, "model", None)
    if backbone is not None and callable(getattr(backbone, "forward", None)):
        return backbone(**kwargs)

    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


@torch.no_grad()
def generate_chat_completion(
    loaded: LoadedModel,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 900,
    temperature: float = 0.9,
    top_p: float = 0.95,
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    rendered = loaded.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    toks = loaded.tokenizer(rendered, return_tensors="pt")
    _validate_input_ids(loaded.model, toks["input_ids"])
    device = _input_device(loaded.model)
    toks = {k: v.to(device) for k, v in toks.items()}
    out = loaded.model.generate(
        **toks,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=loaded.tokenizer.eos_token_id,
    )
    gen = out[0, toks["input_ids"].shape[1]:]
    return loaded.tokenizer.decode(gen, skip_special_tokens=True)


def _stack_hidden_float32_cpu(hidden_states) -> torch.Tensor:
    """Return hidden states as [B, L, T, D] float32 CPU.

    The original crash happened because hidden states inherited the model dtype
    (`bfloat16`), and PyTorch cannot convert CPU bfloat16 tensors directly to
    NumPy. PCA/sklearn also expects float32/float64. So every pooled activation
    is normalized to float32 before leaving this utility layer.
    """
    return torch.stack(
        [h.detach().to(device="cpu", dtype=torch.float32) for h in hidden_states[1:]],
        dim=1,
    )


def _pool_last_hidden_states(hidden_states, attention_mask: torch.Tensor, start_token: int) -> torch.Tensor:
    hs = _stack_hidden_float32_cpu(hidden_states)  # [B, L, T, D]
    mask = attention_mask.detach().to(device="cpu").bool()
    pooled = []
    for b in range(hs.shape[0]):
        valid_idx = torch.where(mask[b])[0]
        keep = valid_idx[valid_idx >= start_token]
        if len(keep) == 0:
            keep = valid_idx
        pooled.append(hs[b, :, keep, :].mean(dim=1))
    return torch.stack(pooled, dim=0).contiguous().float()


@torch.no_grad()
def pooled_hidden_states_for_texts(
    loaded: LoadedModel,
    texts: Sequence[str],
    max_length: int = 2048,
    batch_size: int = 2,
    start_token: int = 50,
) -> torch.Tensor:
    if len(texts) == 0:
        raise ValueError("No texts were provided for hidden-state pooling.")
    all_batches = []
    device = _input_device(loaded.model)
    show_progress = len(texts) > batch_size
    for i in tqdm(
        range(0, len(texts), batch_size),
        desc="hidden-state pooling",
        leave=False,
        disable=not show_progress,
    ):
        batch = list(texts[i:i + batch_size])
        toks = loaded.tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        _validate_input_ids(loaded.model, toks["input_ids"])
        toks = {k: v.to(device) for k, v in toks.items()}
        out = hidden_state_forward(loaded.model, **toks)
        pooled = _pool_last_hidden_states(out.hidden_states, toks["attention_mask"], start_token=start_token)
        all_batches.append(pooled)
        del out, toks
    return torch.cat(all_batches, dim=0).contiguous().float()


@torch.no_grad()
def colon_hidden_states_for_chat_prompts(
    loaded: LoadedModel,
    prompts: Sequence[str],
    max_length: int = 1024,
    batch_size: int = 4,
    system_prompt: str = "You are a helpful AI assistant.",
) -> torch.Tensor:
    if len(prompts) == 0:
        raise ValueError("No prompts were provided for colon hidden-state extraction.")
    rendered = []
    for p in prompts:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}]
        rendered.append(loaded.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    all_batches = []
    device = _input_device(loaded.model)
    for i in tqdm(range(0, len(rendered), batch_size), desc="colon hidden states"):
        batch = rendered[i:i + batch_size]
        toks = loaded.tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        _validate_input_ids(loaded.model, toks["input_ids"])
        toks = {k: v.to(device) for k, v in toks.items()}
        out = hidden_state_forward(loaded.model, **toks)
        hs = _stack_hidden_float32_cpu(out.hidden_states)  # [B, L, T, D]
        am = toks["attention_mask"].detach().to(device="cpu")
        del out, toks
        batch_vecs = []
        for b in range(hs.shape[0]):
            t_idx = int(am[b].sum().item()) - 1
            batch_vecs.append(hs[b, :, t_idx, :])
        all_batches.append(torch.stack(batch_vecs, dim=0))
    return torch.cat(all_batches, dim=0).contiguous().float()


def cosine_score(pooled: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    pooled = pooled.float()
    vectors = vectors.float()
    p = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.einsum("nld,kld->nkl", p, v)


def _is_meta_tensor(tensor: torch.Tensor) -> bool:
    return bool(getattr(tensor, "is_meta", False) or tensor.device.type == "meta")


def _cached_model_file(model_name_or_path: str, filename: str) -> Path | None:
    local_path = Path(model_name_or_path) / filename
    if local_path.exists():
        return local_path
    try:
        from transformers.utils import cached_file
    except Exception:
        return None
    try:
        resolved = cached_file(
            model_name_or_path,
            filename,
            local_files_only=True,
            _raise_exceptions_for_missing_entries=False,
        )
    except TypeError:
        try:
            resolved = cached_file(model_name_or_path, filename, local_files_only=True)
        except Exception:
            return None
    except Exception:
        return None
    return Path(resolved) if resolved else None


def _load_safetensors_tensor(path: Path, tensor_name: str) -> torch.Tensor:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "The loaded model left lm_head.weight on the meta device, and safetensors "
            "is required to recover that tensor from the cached checkpoint. Install "
            "safetensors or rerun with enough device memory that lm_head is not offloaded."
        ) from exc
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if tensor_name not in handle.keys():
            raise KeyError(f"{tensor_name!r} not found in {path}")
        return handle.get_tensor(tensor_name).to(dtype=torch.float32).contiguous()


def _load_torch_checkpoint_tensor(path: Path, tensor_name: str) -> torch.Tensor:
    state = torch.load(path, map_location="cpu")
    if tensor_name not in state:
        raise KeyError(f"{tensor_name!r} not found in {path}")
    return state[tensor_name].detach().to(dtype=torch.float32, device="cpu").contiguous()


def _load_lm_head_weight_from_checkpoint(model_name_or_path: str) -> torch.Tensor:
    tensor_name = "lm_head.weight"
    safetensors_index = _cached_model_file(model_name_or_path, "model.safetensors.index.json")
    if safetensors_index is not None:
        index = json.loads(safetensors_index.read_text(encoding="utf-8"))
        shard = index.get("weight_map", {}).get(tensor_name)
        if shard:
            return _load_safetensors_tensor(safetensors_index.parent / shard, tensor_name)

    safetensors_file = _cached_model_file(model_name_or_path, "model.safetensors")
    if safetensors_file is not None:
        return _load_safetensors_tensor(safetensors_file, tensor_name)

    torch_index = _cached_model_file(model_name_or_path, "pytorch_model.bin.index.json")
    if torch_index is not None:
        index = json.loads(torch_index.read_text(encoding="utf-8"))
        shard = index.get("weight_map", {}).get(tensor_name)
        if shard:
            return _load_torch_checkpoint_tensor(torch_index.parent / shard, tensor_name)

    torch_file = _cached_model_file(model_name_or_path, "pytorch_model.bin")
    if torch_file is not None:
        return _load_torch_checkpoint_tensor(torch_file, tensor_name)

    raise RuntimeError(
        "Could not find lm_head.weight in the local cached checkpoint for "
        f"{model_name_or_path!r}. The live model has a meta lm_head, so direct "
        "logit-lens scoring cannot proceed. Rerun after caching the model files, "
        "or use a device_map/max_memory setting that keeps lm_head materialized."
    )


def causal_lm_head_weight_cpu(loaded: LoadedModel) -> torch.Tensor:
    """Return the causal LM output head as float32 CPU, even with meta offload.

    Accelerate can leave offloaded modules on the meta device when using
    device_map="auto". Forward hooks can still run the model, but direct access
    like model.lm_head.weight.cpu() fails because a meta tensor has no storage.
    """
    output_embeddings = loaded.model.get_output_embeddings()
    if output_embeddings is not None and hasattr(output_embeddings, "weight"):
        weight = output_embeddings.weight
        if not _is_meta_tensor(weight):
            return weight.detach().to(device="cpu", dtype=torch.float32).contiguous()

    if bool(getattr(loaded.model.config, "tie_word_embeddings", False)):
        input_embeddings = loaded.model.get_input_embeddings()
        if input_embeddings is not None and hasattr(input_embeddings, "weight"):
            weight = input_embeddings.weight
            if not _is_meta_tensor(weight):
                return weight.detach().to(device="cpu", dtype=torch.float32).contiguous()

    model_name_or_path = (
        loaded.model_name
        or getattr(loaded.model, "name_or_path", None)
        or getattr(loaded.model.config, "_name_or_path", None)
    )
    if model_name_or_path:
        return _load_lm_head_weight_from_checkpoint(str(model_name_or_path))

    raise RuntimeError(
        "The model lm_head is on the meta device and no model_name/path is available "
        "to recover lm_head.weight from the cached checkpoint."
    )


@torch.no_grad()
def vector_logit_lens_tokens(loaded: LoadedModel, vector: torch.Tensor, layer: int, top_k: int = 10):
    W = causal_lm_head_weight_cpu(loaded)
    v = vector[layer].detach().to(device="cpu", dtype=torch.float32)
    scores = W @ v
    top = torch.topk(scores, k=top_k)
    bottom = torch.topk(-scores, k=top_k)
    top_tokens = [(loaded.tokenizer.decode([int(i)]), float(s)) for s, i in zip(top.values, top.indices)]
    bottom_tokens = [(loaded.tokenizer.decode([int(i)]), float(-s)) for s, i in zip(bottom.values, bottom.indices)]
    return {"top": top_tokens, "bottom": bottom_tokens}
