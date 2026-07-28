import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_args = {
        key: value for key, value in checkpoint['model_args'].items()
        if key in GPTConfig.__dataclass_fields__
    }
    model = GPT(GPTConfig(**model_args))
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for key in list(state_dict):
        if key.startswith(unwanted_prefix):
            state_dict[key[len(unwanted_prefix):]] = state_dict.pop(key)
    model.load_state_dict(state_dict)
    del checkpoint, state_dict
    return model.to(device).eval()


def summed_loss(model, x, y, ctx):
    with torch.no_grad(), ctx:
        logits, _ = model(x, y)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction='sum',
        ).double().item()


def evaluate_random_train(model, data, batches, batch_size, block_size, device, ctx, seed):
    generator = np.random.default_rng(seed)
    loss_sum = 0.0
    token_count = 0
    for step in range(batches):
        starts = generator.integers(0, len(data) - block_size - 1, size=batch_size)
        x_np = np.stack([data[i:i + block_size] for i in starts]).astype(np.int64)
        y_np = np.stack([data[i + 1:i + block_size + 1] for i in starts]).astype(np.int64)
        x = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)
        y = torch.from_numpy(y_np).pin_memory().to(device, non_blocking=True)
        loss_sum += summed_loss(model, x, y, ctx)
        token_count += y.numel()
        if (step + 1) % 50 == 0 or step + 1 == batches:
            print(f'train batches {step + 1}/{batches}: loss {loss_sum / token_count:.6f}', flush=True)
    return loss_sum / token_count, token_count


def evaluate_full_grouped_val(model, data, batch_size, group_size, device, ctx):
    group_count = len(data) // group_size
    loss_sum = 0.0
    token_count = 0
    for first_group in range(0, group_count, batch_size):
        groups = min(batch_size, group_count - first_group)
        start = first_group * group_size
        end = start + groups * group_size
        tokens_np = np.asarray(data[start:end]).reshape(groups, group_size).astype(np.int64)
        x = torch.from_numpy(tokens_np[:, :-1].copy()).pin_memory().to(device, non_blocking=True)
        y = torch.from_numpy(tokens_np[:, 1:].copy()).pin_memory().to(device, non_blocking=True)
        loss_sum += summed_loss(model, x, y, ctx)
        token_count += y.numel()
        done = first_group + groups
        if done % (batch_size * 10) == 0 or done == group_count:
            print(f'val groups {done}/{group_count}: loss {loss_sum / token_count:.6f}', flush=True)
    return loss_sum / token_count, token_count, group_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-dir', default='data/openwebtext')
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--train-batches', type=int, default=200)
    parser.add_argument('--group-size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--compile', action='store_true')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device == 'cuda':
        dtype = torch.float16
    else:
        dtype = torch.float32
    ctx = torch.amp.autocast(device_type=device, dtype=dtype) if device == 'cuda' else torch.no_grad()

    model = load_model(args.checkpoint, device)
    if args.compile:
        model = torch.compile(model, dynamic=False)

    train_data = np.memmap(os.path.join(args.data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    val_data = np.memmap(os.path.join(args.data_dir, 'val.bin'), dtype=np.uint16, mode='r')

    train_loss, train_tokens = evaluate_random_train(
        model, train_data, args.train_batches, args.batch_size,
        args.group_size, device, ctx, args.seed,
    )
    val_loss, val_tokens, val_groups = evaluate_full_grouped_val(
        model, val_data, args.batch_size, args.group_size, device, ctx,
    )

    print(f'FINAL train_loss={train_loss:.6f} train_tokens={train_tokens:,}')
    print(f'FINAL val_loss={val_loss:.6f} val_tokens={val_tokens:,} val_groups={val_groups:,}')
    print(f'FINAL val_perplexity={math.exp(val_loss):.6f}')


if __name__ == '__main__':
    main()
