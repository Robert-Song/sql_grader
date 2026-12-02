"""Frozen local UniXcoder with the official encoder-only input and pooling."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from sql_features import query

MODEL = "microsoft/unixcoder-base"
REVISION = "5604afdc964f6c53782a6813140ade5216b99006"
FILES = ("config.json", "merges.txt", "vocab.json", "tokenizer_config.json",
         "special_tokens_map.json", "pytorch_model.bin")
DEFAULT_MODEL = Path(".models/unixcoder-base")
MAX_LENGTH = 512


def download(directory):
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=directory, allow_patterns=list(FILES))


def encode(codes, directory=DEFAULT_MODEL, max_length=MAX_LENGTH, threads=4):
    import torch
    from transformers import RobertaModel, RobertaTokenizer

    torch.set_num_threads(threads)
    tokenizer = RobertaTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.add_tokens(["<mask0>"], special_tokens=True)
    # Encoder configuration gives all non-padding tokens bidirectional attention.
    model = RobertaModel.from_pretrained(directory, local_files_only=True, add_pooling_layer=False)
    model.eval()
    inputs, lengths = [], []
    for code in codes:
        pieces = tokenizer.tokenize(code)
        lengths.append(len(pieces))
        sequence = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token,
                    *pieces[:max_length - 4], tokenizer.sep_token]
        inputs.append(tokenizer.convert_tokens_to_ids(sequence))
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    vectors = np.empty((len(inputs), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 4):
            ids = order[start:start + 4]
            width = max(len(inputs[i]) for i in ids)
            batch = torch.tensor([inputs[i] + [tokenizer.pad_token_id] * (width - len(inputs[i])) for i in ids])
            mask = batch.ne(tokenizer.pad_token_id)
            hidden = model(batch, attention_mask=mask).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors[ids] = torch.nn.functional.normalize(pooled, dim=1).numpy()
    return vectors, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=Path("assignment/training_data_Part2.csv"))
    parser.add_argument("--max-length", type=int, choices=[256, 512], default=MAX_LENGTH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f".cache/unixcoder_{args.max_length}.npz")
    if args.download:
        download(args.model_dir)
    with args.data.open(encoding="utf-8-sig", newline="") as f:
        codes = sorted({query(row[key]).code for row in csv.DictReader(f) for key in ("q", "r")} - {""})
    start = time.perf_counter()
    vectors, lengths = encode(codes, args.model_dir, args.max_length)
    seconds = time.perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, codes=codes, vectors=vectors, lengths=lengths, seconds=seconds,
                        revision=REVISION, max_length=args.max_length)
    print(f"Encoded {len(codes)} queries in {seconds:.1f}s; {sum(n > args.max_length-4 for n in lengths)} truncated.", flush=True)


if __name__ == "__main__":
    main()
