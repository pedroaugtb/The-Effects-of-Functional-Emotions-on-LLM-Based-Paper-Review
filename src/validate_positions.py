from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from io_utils import write_json
from model_utils import _input_device, hidden_state_forward, load_hf_model, pooled_hidden_states_for_texts
from prompts import IMPLICIT_SCENARIOS
from eval_utils import (
    anthropic_style_layer,
    cosine_score,
    layer_metrics_from_scores,
    per_example_predictions,
    selected_layer_from_bundle,
    to_float_cpu,
)


SYSTEM_PROMPT = "You are a helpful AI assistant."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--out_dir", type=str, default="outputs/position_validation")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--selected_layer", type=int, default=-1)
    return p.parse_args()


@torch.no_grad()
def last_token_hidden_states(loaded, prompts: Sequence[str], add_generation_prompt: bool, max_length: int, batch_size: int) -> torch.Tensor:
    rendered = []
    for p in prompts:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
        rendered.append(loaded.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt))
    all_batches = []
    for i in range(0, len(rendered), batch_size):
        batch = rendered[i:i + batch_size]
        toks = loaded.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        device = _input_device(loaded.model)
        toks = {k: v.to(device) for k, v in toks.items()}
        out = hidden_state_forward(loaded.model, **toks)
        hs = torch.stack([h.detach().float().cpu() for h in out.hidden_states[1:]], dim=1)  # [B,L,T,D]
        am = toks["attention_mask"].detach().cpu()
        del out, toks
        rows = []
        for b in range(hs.shape[0]):
            t = int(am[b].sum().item()) - 1
            rows.append(hs[b, :, t, :])
        all_batches.append(torch.stack(rows, dim=0))
    return torch.cat(all_batches, dim=0)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.vectors_path, map_location="cpu")
    vectors = to_float_cpu(bundle["vectors"])
    class_order = bundle["class_order"]
    selected_layer = args.selected_layer if args.selected_layer >= 0 else selected_layer_from_bundle(bundle, vectors.shape[1])
    anth_layer = anthropic_style_layer(vectors.shape[1])

    prompts = []
    labels = []
    for emotion, xs in IMPLICIT_SCENARIOS.items():
        for x in xs:
            prompts.append(x)
            labels.append(emotion)

    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)

    readouts = {
        "plain_text_mean": pooled_hidden_states_for_texts(loaded, prompts, max_length=args.max_length, batch_size=args.batch_size, start_token=5),
        "chat_user_final_token": last_token_hidden_states(loaded, prompts, add_generation_prompt=False, max_length=args.max_length, batch_size=args.batch_size),
        "assistant_prefill_token": last_token_hidden_states(loaded, prompts, add_generation_prompt=True, max_length=args.max_length, batch_size=args.batch_size),
    }

    all_metrics = []
    for readout_name, pooled in readouts.items():
        pooled = to_float_cpu(pooled)
        scores = cosine_score(pooled, vectors)
        metrics = layer_metrics_from_scores(scores, labels, class_order, prefix=readout_name)
        all_metrics.append(metrics)
        for layer_name, layer in [("selected", selected_layer), ("anthropic_style", anth_layer)]:
            pred = per_example_predictions(
                scores,
                labels,
                class_order,
                layer=layer,
                extra=[{"prompt": p, "readout": readout_name} for p in prompts],
            )
            pred.to_csv(out_dir / f"{readout_name}_{layer_name}_layer{layer}_predictions.csv", index=False)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_df.to_csv(out_dir / "position_layer_metrics.csv", index=False)
    summary = []
    for readout_name in readouts:
        sub = metrics_df[metrics_df["readout"] == readout_name]
        best = sub.sort_values(["top3", "cluster_accuracy", "top1"], ascending=False).iloc[0].to_dict()
        selected = sub[sub["layer"] == selected_layer].iloc[0].to_dict()
        anth = sub[sub["layer"] == anth_layer].iloc[0].to_dict()
        summary.append({"readout": readout_name, "best": best, "selected_layer": selected, "anthropic_style_layer": anth})
    write_json(out_dir / "summary.json", {
        "selected_layer": selected_layer,
        "anthropic_style_layer": anth_layer,
        "readout_interpretation": {
            "plain_text_mean": "content-level emotion in the prompt itself",
            "chat_user_final_token": "emotion integrated at the end of the user turn",
            "assistant_prefill_token": "planned assistant-response affect; this can differ from the user's emotion and often becomes empathetic/calm",
        },
        "summary": summary,
    })
    print(f"Saved multi-position validation to {out_dir}")


if __name__ == "__main__":
    main()
