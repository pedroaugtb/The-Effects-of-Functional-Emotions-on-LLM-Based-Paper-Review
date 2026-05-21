import argparse
from pathlib import Path
import torch
from io_utils import write_jsonl
from model_utils import cosine_score, load_hf_model, pooled_hidden_states_for_texts
from eval_utils import selected_layer_from_bundle

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', type=str, default='meta-llama/Llama-3.1-8B-Instruct')
    p.add_argument('--vectors_path', type=str, default='outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt')
    p.add_argument('--input_path', type=str, required=True)
    p.add_argument('--out_path', type=str, default='outputs/custom_scores.jsonl')
    p.add_argument('--dtype', type=str, default='bfloat16')
    p.add_argument('--device_map', type=str, default='auto')
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--max_length', type=int, default=2048)
    p.add_argument('--layer', type=int, default=-1)
    return p.parse_args()

def main():
    args = parse_args()
    obj = torch.load(args.vectors_path, map_location='cpu')
    vectors, class_order = obj['vectors'], obj['class_order']
    layer = args.layer if args.layer >= 0 else selected_layer_from_bundle(obj, vectors.shape[1])
    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
    texts = [x.strip() for x in Path(args.input_path).read_text(encoding='utf-8').splitlines() if x.strip()]
    pooled = pooled_hidden_states_for_texts(loaded, texts, max_length=args.max_length, batch_size=args.batch_size, start_token=int(obj['start_token']))
    scores = cosine_score(pooled, vectors)[:, :, layer]
    rows = []
    for text, s in zip(texts, scores.tolist()):
        order = sorted(zip(class_order, s), key=lambda x: x[1], reverse=True)
        rows.append({'text': text, 'layer': int(layer), 'top_emotion': order[0][0], 'scores': {k: float(v) for k, v in order}})
    write_jsonl(args.out_path, rows)
    print(f'Saved scores to {args.out_path}')

if __name__ == '__main__':
    main()
