# Muon experiment: micro batch size 6, equal 2.46B-token budget

out_dir = 'out-muon-fixed-bs6'
wandb_log = True
wandb_project = 'owt'
wandb_run_name = 'gpt2-n12-muon-fixed-bs6'

# 6 * 1024 * 40 = 245,760 tokens per optimizer step
batch_size = 6
block_size = 1024
gradient_accumulation_steps = 5 * 8

# 245,760 tokens/iter * 10,000 iters = 2.46B training tokens
max_iters = 10000
lr_decay_iters = 10000
warmup_iters = 200

# Keep evaluation and checkpoint spacing constant in token units
eval_interval = 200
eval_iters = 20
log_interval = 1
save_interval = 2000
always_save_checkpoint = True

# optimizer
learning_rate = 6e-4
min_lr = 6e-5
weight_decay = 1e-1
beta1 = 0.8
beta2 = 0.95

# Muon hidden matrices + auxiliary AdamW for remaining parameters
use_muon = True
muon_lr = 0.02
muon_momentum = 0.95
muon_weight_decay = 0.0
muon_momentum_start = 0.85
muon_momentum_warmup_iters = 600
adam_lr_head = 6e-4
adam_lr_embed = 6e-4
adam_lr_scalar = 6e-4
