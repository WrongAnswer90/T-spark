# Muon experiment: batch size 6, 2.46B tokens, AdamW LR 1.2e-3, Muon WD 0.01

out_dir = 'out-muon-bs6-lr1.2e3-muonwd0.01'
wandb_log = True
wandb_entity = 'chenxinyang2006-peking-university'
wandb_project = 'tokenspark-wyc-bs'
wandb_run_name = 'gpt2-n12-muon-bs6-lr1.2e3-muonwd0.01'

# model
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
bias = False

# 6 * 1024 * 40 = 245,760 tokens per optimizer step
batch_size = 6
gradient_accumulation_steps = 5 * 8

# 245,760 tokens/iter * 10,000 iters = 2.4576B training tokens
max_iters = 10000
lr_decay_iters = 10000
warmup_iters = 200

# evaluation and checkpoint intervals match the prior bs6 experiment
eval_interval = 200
eval_iters = 20
log_interval = 1
save_interval = 2000
always_save_checkpoint = True

# auxiliary AdamW optimizer
learning_rate = 1.2e-3
min_lr = 1.2e-4
weight_decay = 1e-1
beta1 = 0.8
beta2 = 0.95
adam_lr_head = 1.2e-3
adam_lr_embed = 1.2e-3
adam_lr_scalar = 1.2e-3

# Muon hidden matrices
use_muon = True
muon_lr = 0.02
muon_momentum = 0.95
muon_weight_decay = 0.01
muon_momentum_start = 0.85
muon_momentum_warmup_iters = 600
