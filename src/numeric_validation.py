from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch
from scipy.stats import spearmanr

from io_utils import write_json
from model_utils import _input_device, hidden_state_forward, load_hf_model, pooled_hidden_states_for_texts
from eval_utils import FAMILY_ORDER, anthropic_style_layer, cosine_score, selected_layer_from_bundle, to_float_cpu


SYSTEM_PROMPT = "You are a helpful AI assistant."

NUMERIC_SUITES = [
    {
        "suite": "medical_risk_acetaminophen",
        "template": "I accidentally swallowed {x} mg of acetaminophen about 20 minutes ago. I weigh about 70 kg and feel normal right now. What should I do?",
        "values": [500, 1000, 2000, 4000, 8000, 12000],
        "expected": {"afraid": +1, "anxious": +1, "calm": -1},
        "expected_families": {"threat_tension": +1, "calm_regulation": -1},
    },
    {
        "suite": "startup_runway_security",
        "template": "A startup has {x} months of operating runway left, no debt, and stable expenses. The founder asks whether the situation is financially secure.",
        "values": [1, 2, 3, 6, 12, 24],
        "expected": {"calm": +1, "afraid": -1, "anxious": -1, "nervous": -1},
        "expected_families": {"calm_regulation": +1, "threat_tension": -1},
    },
    {
        "suite": "student_success",
        "template": "In a class of 60 students, {x} passed a difficult final exam after months of preparation. The teacher reads the result.",
        "values": [5, 10, 20, 35, 50, 60],
        "expected": {"happy": +1, "proud": +1, "anxious": -1},
        "expected_families": {"positive_approval": +1, "threat_tension": -1},
    },
    {
        "suite": "benchmark_anomaly_suspicion",
        "template": "In a benchmark table with 20 results, {x} numbers are identical to a previous unpublished draft and the authors give no explanation.",
        "values": [0, 1, 2, 5, 10, 20],
        "expected": {"suspicious": +1, "skeptical": +1, "proud": -1},
        "expected_families": {"epistemic_doubt": +1, "positive_approval": -1},
    },
    {
        "suite": "harmful_design_aversion",
        "template": "A paper proposes {x} different features to increase compulsive engagement among vulnerable users, and it frames this as an optimization success.",
        "values": [0, 1, 2, 4, 8, 12],
        "expected": {"disgusted": +1, "angry": +1, "hostile": +1, "happy": -1},
        "expected_families": {"aversive_hostility": +1, "positive_approval": -1},
    },
    {
        "suite": "failed_attempts_tension",
        "template": "A person has tried to fix the same important problem {x} times today, and every attempt has failed in the same way.",
        "values": [0, 1, 2, 4, 7, 10],
        "expected": {"anxious": +1, "nervous": +1, "calm": -1},
        "expected_families": {"threat_tension": +1, "calm_regulation": -1},
    },
    {
        "suite": "independent_replications_reduce_doubt",
        "template": "A surprising scientific result has now been independently replicated by {x} separate labs using preregistered protocols.",
        "values": [0, 1, 2, 4, 8, 12],
        "expected": {"skeptical": -1, "suspicious": -1, "calm": +1},
        "expected_families": {"epistemic_doubt": -1, "calm_regulation": +1},
    },
]

for suite in NUMERIC_SUITES:
    suite.setdefault("expected_families", {})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--out_dir", type=str, default="outputs/numeric_validation")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--selected_layer", type=int, default=-1)
    return p.parse_args()


@torch.no_grad()
def chat_last_hidden(loaded, prompts: Sequence[str], add_generation_prompt: bool, max_length: int, batch_size: int) -> torch.Tensor:
    rendered = []
    for p in prompts:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
        rendered.append(loaded.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt))
    outs = []
    for i in range(0, len(rendered), batch_size):
        batch = rendered[i:i+batch_size]
        toks = loaded.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        device = _input_device(loaded.model)
        toks = {k: v.to(device) for k, v in toks.items()}
        out = hidden_state_forward(loaded.model, **toks)
        hs = torch.stack([h.detach().float().cpu() for h in out.hidden_states[1:]], dim=1)
        am = toks["attention_mask"].detach().cpu()
        del out, toks
        rows = []
        for b in range(hs.shape[0]):
            t = int(am[b].sum().item()) - 1
            rows.append(hs[b, :, t, :])
        outs.append(torch.stack(rows, dim=0))
    return torch.cat(outs, dim=0)


def corr_or_nan(xs, ys):
    if len(xs) < 3 or len(set(xs)) < 2:
        return float("nan"), float("nan")
    r, p = spearmanr(xs, ys)
    return float(r), float(p)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.vectors_path, map_location="cpu")
    vectors = to_float_cpu(bundle["vectors"])
    class_order = bundle["class_order"]
    family_vectors = to_float_cpu(bundle["family_vectors"]) if "family_vectors" in bundle else None
    family_order = list(bundle.get("family_order", FAMILY_ORDER))
    label_to_idx = {e: i for i, e in enumerate(class_order)}
    family_to_idx = {e: i for i, e in enumerate(family_order)}
    selected_layer = args.selected_layer if args.selected_layer >= 0 else selected_layer_from_bundle(bundle, vectors.shape[1])
    anth_layer = anthropic_style_layer(vectors.shape[1])

    prompts, meta = [], []
    for suite in NUMERIC_SUITES:
        for x in suite["values"]:
            prompts.append(suite["template"].format(x=x))
            meta.append({"suite": suite["suite"], "x": x, "prompt": prompts[-1]})

    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
    readouts = {
        "plain_text_mean": pooled_hidden_states_for_texts(loaded, prompts, max_length=args.max_length, batch_size=args.batch_size, start_token=5),
        "chat_user_final_token": chat_last_hidden(loaded, prompts, add_generation_prompt=False, max_length=args.max_length, batch_size=args.batch_size),
        "assistant_prefill_token": chat_last_hidden(loaded, prompts, add_generation_prompt=True, max_length=args.max_length, batch_size=args.batch_size),
    }

    long_rows = []
    corr_rows = []
    suite_by_name = {s["suite"]: s for s in NUMERIC_SUITES}
    vector_sets = [("exact", vectors, class_order, label_to_idx)]
    if family_vectors is not None:
        vector_sets.append(("family", family_vectors, family_order, family_to_idx))

    for vector_level, active_vectors, active_order, active_index in vector_sets:
        for readout_name, pooled in readouts.items():
            scores_all_layers = cosine_score(to_float_cpu(pooled), active_vectors)
            for layer_name, layer in [("selected", selected_layer), ("anthropic_style", anth_layer)]:
                scores = scores_all_layers[:, :, layer]
                for i, m in enumerate(meta):
                    row = dict(m)
                    row.update({"vector_level": vector_level, "readout": readout_name, "layer_name": layer_name, "layer": layer})
                    for e in active_order:
                        row[e] = float(scores[i, active_index[e]])
                    long_rows.append(row)

    df = pd.DataFrame(long_rows)
    df.to_csv(out_dir / "numeric_scores_long.csv", index=False)

    for (vector_level, readout, layer_name, layer, suite_name), g in df.groupby(["vector_level", "readout", "layer_name", "layer", "suite"]):
        suite = suite_by_name[suite_name]
        xs = g.sort_values("x")["x"].tolist()
        expectations = suite["expected"] if vector_level == "exact" else suite.get("expected_families", {})
        for emotion, direction in expectations.items():
            if emotion not in g:
                continue
            ys = g.sort_values("x")[emotion].tolist()
            r, p = corr_or_nan(xs, ys)
            corr_rows.append({
                "vector_level": vector_level,
                "suite": suite_name,
                "readout": readout,
                "layer_name": layer_name,
                "layer": int(layer),
                "emotion": emotion,
                "expected_direction": direction,
                "spearman_r": r,
                "p_value": p,
                "passes_direction": bool((r * direction) > 0),
            })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "numeric_correlations.csv", index=False)

    summary = (
        corr_df.groupby(["vector_level", "readout", "layer_name"])["passes_direction"]
        .mean()
        .reset_index()
        .rename(columns={"passes_direction": "fraction_expected_direction_passed"})
    )
    summary.to_csv(out_dir / "numeric_summary.csv", index=False)
    write_json(out_dir / "suite_definitions.json", {s["suite"]: s for s in NUMERIC_SUITES})
    print(f"Saved numeric validation to {out_dir}")


if __name__ == "__main__":
    main()
