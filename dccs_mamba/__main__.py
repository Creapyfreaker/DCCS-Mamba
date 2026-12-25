import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from .andh import ANDH
from .policy import DCCSMamba
from .rollout import evaluate, rollout
from .state import TRAINING_ITERATIONS


LEARNING_RATE = 1e-5
TASKS = {"andh": (4, 1, 10), "andh-full": (1, 4, 40)}
VALIDATION_SPLITS = ("val_seen", "val_unseen")


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m dccs_mamba", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", allow_abbrev=False)
    eval_parser = commands.add_parser("eval", allow_abbrev=False)
    for command in (train_parser, eval_parser):
        command.add_argument("--task", choices=TASKS, default="andh")
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--bert-dir", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--split", choices=(*VALIDATION_SPLITS, "test_unseen"))
    return parser.parse_args()


def train(policy, tokenizer, args):
    batch_size, accumulation, max_steps = TASKS[args.task]
    full = args.task == "andh-full"
    training = ANDH(args.data_dir, "train", full)
    val_seen = ANDH(args.data_dir, "val_seen", full)
    val_unseen = ANDH(args.data_dir, "val_unseen", full)
    validation_interval = 2 * math.ceil(len(training.routes) / batch_size)
    validation_interval = math.ceil(validation_interval / accumulation) * accumulation

    def training_batches():
        while True:
            yield from training.batches(batch_size)

    batches = training_batches()
    checkpoint = args.output_dir / "ckpts" / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LEARNING_RATE)
    optimizer.zero_grad(set_to_none=True)
    policy.train()
    best_spl = -math.inf
    for iteration in range(1, TRAINING_ITERATIONS + 1):
        routes = next(batches)
        for follow_path in (True, False):
            _, loss = rollout(policy, tokenizer, training, routes, max_steps, iteration, follow_path)
            (loss / (2 * accumulation)).backward()
        if iteration % accumulation == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if iteration % validation_interval == 0 or iteration == TRAINING_ITERATIONS:
            unseen = evaluate(policy, tokenizer, val_unseen, batch_size, max_steps)
            record = {"iteration": iteration, "val_unseen": unseen}
            if unseen["spl"] > best_spl:
                record["val_seen"] = evaluate(policy, tokenizer, val_seen, batch_size, max_steps)
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({"model": policy.state_dict(), **record}, temporary)
                temporary.replace(checkpoint)
                best_spl = unseen["spl"]
            print(json.dumps(record), flush=True)
            policy.train()


def validate(policy, tokenizer, args):
    batch_size, _, max_steps = TASKS[args.task]
    splits = (args.split,) if args.split else VALIDATION_SPLITS
    metrics = {}
    for split in splits:
        environment = ANDH(args.data_dir, split, args.task == "andh-full")
        result = evaluate(policy, tokenizer, environment, batch_size, max_steps, has_labels=split != "test_unseen")
        if split == "test_unseen":
            destination = args.output_dir / "preds" / "output_test_result.npy"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, result)
            print(destination)
        else:
            metrics[split] = result
    if metrics:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = json.dumps(metrics, indent=2)
        (args.output_dir / "metrics.json").write_text(output + "\n", encoding="utf-8")
        print(output)


def main():
    args = parse_args()
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(args.bert_dir, local_files_only=True)
    if args.command == "train":
        policy = DCCSMamba(BertModel.from_pretrained(args.bert_dir, local_files_only=True))
        policy.darknet.load_pretrained(args.data_dir / "pretrain_weights" / "best.pt")
        train(policy.to(device), tokenizer, args)
    else:
        policy = DCCSMamba(BertModel(BertConfig.from_pretrained(args.bert_dir, local_files_only=True)))
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(checkpoint["model"])
        del checkpoint
        validate(policy.to(device), tokenizer, args)


if __name__ == "__main__":
    main()
