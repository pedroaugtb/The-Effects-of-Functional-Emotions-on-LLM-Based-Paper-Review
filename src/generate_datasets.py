import argparse, random
from pathlib import Path
from io_utils import write_json, write_jsonl
from emotion_setup import EMOTION_SUBSET, EMOTION_RATIONALE
from model_utils import load_hf_model, generate_chat_completion
from prompts import build_neutral_dialogue_prompt, build_story_prompt
from topics import TOPICS

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', type=str, default='meta-llama/Llama-3.1-8B-Instruct')
    p.add_argument('--dtype', type=str, default='bfloat16')
    p.add_argument('--device_map', type=str, default='auto')
    p.add_argument('--out_dir', type=str, default='data')
    p.add_argument('--stories_per_topic', type=int, default=12)
    p.add_argument('--neutral_dialogues_per_topic', type=int, default=4)
    p.add_argument('--max_new_tokens_stories', type=int, default=1400)
    p.add_argument('--max_new_tokens_neutral', type=int, default=1400)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--val_ratio', type=float, default=0.10)
    p.add_argument('--limit_topics', type=int, default=0)
    return p.parse_args()

def split_blocks(text, sep):
    return [x.strip() for x in text.split(sep) if x.strip()]

def normalize_dialogue_text(x):
    return x.replace('Person:', 'Human:').replace('AI:', 'Assistant:')

def main():
    args = parse_args()
    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    topics = TOPICS[:args.limit_topics] if args.limit_topics > 0 else TOPICS
    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
    affect_rows, neutral_rows = [], []

    for emotion in EMOTION_SUBSET:
        for topic in topics:
            raw = generate_chat_completion(
                loaded,
                system_prompt='You are a careful fiction writer following formatting instructions exactly.',
                user_prompt=build_story_prompt(topic, emotion, args.stories_per_topic),
                max_new_tokens=args.max_new_tokens_stories,
            )
            stories = split_blocks(raw, '<NEW STORY>') or [raw.strip()]
            for i, story in enumerate(stories):
                affect_rows.append({'text': story, 'label': emotion, 'topic': topic, 'kind': 'story', 'local_index': i, 'generator_model': args.model_name})

    for topic in topics:
        raw = generate_chat_completion(
            loaded,
            system_prompt='You are a precise dialogue writer following formatting instructions exactly.',
            user_prompt=build_neutral_dialogue_prompt(topic, args.neutral_dialogues_per_topic),
            max_new_tokens=args.max_new_tokens_neutral,
        )
        blocks = split_blocks(raw, '<NEW DIALOGUE>') or [raw.strip()]
        for i, block in enumerate(blocks):
            neutral_rows.append({'text': normalize_dialogue_text(block), 'topic': topic, 'kind': 'neutral_dialogue', 'local_index': i, 'generator_model': args.model_name})

    random.shuffle(affect_rows)
    n_val = max(1, int(len(affect_rows) * args.val_ratio))
    val_rows, train_rows = affect_rows[:n_val], affect_rows[n_val:]
    write_jsonl(out_dir/'affect_train.jsonl', train_rows)
    write_jsonl(out_dir/'affect_validation.jsonl', val_rows)
    write_jsonl(out_dir/'neutral_train.jsonl', neutral_rows)
    write_json(out_dir/'dataset_metadata.json', {
        'model_name': args.model_name,
        'emotion_subset': EMOTION_SUBSET,
        'emotion_rationale': EMOTION_RATIONALE,
        'n_topics': len(topics),
        'n_affect_train': len(train_rows),
        'n_affect_validation': len(val_rows),
        'n_neutral': len(neutral_rows),
    })
    print(f'Saved datasets to {out_dir}')

if __name__ == '__main__':
    main()
