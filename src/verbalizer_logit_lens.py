from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from io_utils import write_json
from model_utils import causal_lm_head_weight_cpu, load_hf_model
from eval_utils import FAMILY_ORDER, family_of, anthropic_style_layer, selected_layer_from_bundle, to_float_cpu

VERBALIZERS = {
    "happy": ["happy", "joyful", "cheerful", "delighted"],
    "proud": ["proud", "accomplished", "honored"],
    "inspired": ["inspired", "motivated", "energized"],
    "calm": ["calm", "composed", "relaxed", "steady"],
    "empathetic": ["empathetic", "compassionate", "caring", "understanding"],
    "surprised": ["surprised", "shocked", "astonished"],
    "skeptical": ["skeptical", "doubtful", "unconvinced", "questioning"],
    "suspicious": ["suspicious", "wary", "distrustful", "uneasy"],
    "anxious": ["anxious", "worried", "stressed", "tense"],
    "nervous": ["nervous", "apprehensive", "jittery"],
    "afraid": ["afraid", "scared", "fearful", "terrified"],
    "angry": ["angry", "furious", "irate", "enraged"],
    "contemptuous": ["contemptuous", "disdainful", "scornful", "dismissive"],
    "disgusted": ["disgusted", "repulsed", "revolted", "sickened"],
    "hostile": ["hostile", "aggressive", "antagonistic", "combative"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--out_dir", type=str, default="outputs/verbalizer_lens")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--layers", type=str, default="selected,anthropic")
    p.add_argument("--selected_layer", type=int, default=-1)
    return p.parse_args()


def phrase_score(lm_head_rows: torch.Tensor, token_to_row: dict[int, int], vec: torch.Tensor, token_ids: list[int]) -> float:
    if len(token_ids) == 0:
        return float("nan")
    row_ids = torch.tensor([token_to_row[token_id] for token_id in token_ids], dtype=torch.long)
    vals = lm_head_rows[row_ids] @ vec
    return float(vals.mean().item())


def rank_summary(scored, wanted_phrases: set[str]) -> tuple[int | None, float]:
    ranks = [rank + 1 for rank, (phrase, _, _, _) in enumerate(scored) if phrase in wanted_phrases]
    if not ranks:
        return None, float("nan")
    return min(ranks), float(sum(ranks) / len(ranks))


def evaluate_set(tokenizer, W: torch.Tensor, vectors: torch.Tensor, class_order: list[str], layers: list[tuple[str, int]], vector_level: str) -> pd.DataFrame:
    all_phrases = []
    phrase_to_emotion = {}
    for emotion, words in VERBALIZERS.items():
        for word in words:
            if word not in phrase_to_emotion:
                all_phrases.append(word)
            phrase_to_emotion[word] = emotion

    phrase_token_ids = {
        phrase: tokenizer(" " + phrase, add_special_tokens=False)["input_ids"]
        for phrase in all_phrases
    }
    unique_token_ids = sorted({token_id for ids in phrase_token_ids.values() for token_id in ids})
    lm_head_rows = W[torch.tensor(unique_token_ids, dtype=torch.long)].contiguous()
    token_to_row = {token_id: row for row, token_id in enumerate(unique_token_ids)}

    rows = []
    for layer_name, layer in layers:
        for i, label in enumerate(class_order):
            vec = vectors[i, layer, :].float().cpu()
            scored = [
                (p, phrase_to_emotion[p], family_of(phrase_to_emotion[p]), phrase_score(lm_head_rows, token_to_row, vec, phrase_token_ids[p]))
                for p in all_phrases
            ]
            scored = sorted(scored, key=lambda t: t[3], reverse=True)
            target_family = label if vector_level == "family" else family_of(label)
            target_family_phrases = {
                phrase
                for phrase, emotion in phrase_to_emotion.items()
                if family_of(emotion) == target_family
            }
            if vector_level == "family":
                target_emotion_phrases = target_family_phrases
            else:
                target_emotion_phrases = set(VERBALIZERS.get(label, []))
            target_best_rank, target_avg_rank = rank_summary(scored, target_emotion_phrases)
            family_best_rank, family_avg_rank = rank_summary(scored, target_family_phrases)
            top_phrase, top_emotion, top_family, top_score = scored[0]
            top_phrases = [f"{p}:{emotion}:{fam}:{score:.4f}" for p, emotion, fam, score in scored[:15]]
            rows.append({
                "vector_level": vector_level,
                "layer_name": layer_name,
                "layer": layer,
                "label": label,
                "emotion": label if vector_level == "exact" else "",
                "family": target_family,
                "target_best_rank": target_best_rank,
                "target_avg_rank": target_avg_rank,
                "target_in_top5": bool(target_best_rank is not None and target_best_rank <= 5),
                "target_in_top10": bool(target_best_rank is not None and target_best_rank <= 10),
                "family_best_rank": family_best_rank,
                "family_avg_rank": family_avg_rank,
                "family_in_top5": bool(family_best_rank is not None and family_best_rank <= 5),
                "family_in_top10": bool(family_best_rank is not None and family_best_rank <= 10),
                "top_phrase": top_phrase,
                "top_phrase_emotion": top_emotion,
                "top_phrase_family": top_family,
                "cross_family_confusion": bool(top_family != target_family),
                "top_phrases": "|".join(top_phrases),
            })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.vectors_path, map_location="cpu")
    vectors = to_float_cpu(bundle["vectors"])
    class_order = bundle["class_order"]
    selected_layer = args.selected_layer if args.selected_layer >= 0 else selected_layer_from_bundle(bundle, vectors.shape[1])
    anth_layer = anthropic_style_layer(vectors.shape[1])
    layers = []
    for x in args.layers.split(","):
        x = x.strip()
        if x == "selected":
            layers.append(("selected", selected_layer))
        elif x == "anthropic":
            layers.append(("anthropic_style", anth_layer))
        else:
            layers.append((f"layer{x}", int(x)))

    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
    W = causal_lm_head_weight_cpu(loaded)
    dfs = [evaluate_set(loaded.tokenizer, W, vectors, class_order, layers, "exact")]
    if "family_vectors" in bundle:
        dfs.append(evaluate_set(loaded.tokenizer, W, to_float_cpu(bundle["family_vectors"]), list(bundle.get("family_order", FAMILY_ORDER)), layers, "family"))
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out_dir / "verbalizer_lens.csv", index=False)
    summary = (
        df.groupby(["vector_level", "layer_name"])[
            ["target_in_top5", "target_in_top10", "family_in_top5", "family_in_top10", "cross_family_confusion"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(out_dir / "verbalizer_summary.csv", index=False)
    confusion = pd.crosstab(df["family"], df["top_phrase_family"])
    confusion.to_csv(out_dir / "verbalizer_family_confusion.csv")
    write_json(out_dir / "verbalizers.json", VERBALIZERS)
    print(f"Saved controlled verbalizer logit lens to {out_dir}")


if __name__ == "__main__":
    main()
