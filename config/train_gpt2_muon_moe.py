# GPT-2 with alternating sparse MoE layers and Muon expert optimization

out_dir = 'out-muon-moe-bs6-lr1.2e3'
wandb_log = True
wandb_entity = 'chenxinyang2006-peking-university'
wandb_project = 'tokenspark-wyc-bs'
wandb_run_name = 'gpt2-n12-muon-moe4top2-bs6-lr1.2e3'

# model
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
bias = False

# Replace every second MLP with 4 experts, activating 2 per token.
moe_num_experts = 4
moe_top_k = 2
moe_every_n_layers = 2
moe_aux_loss_coef = 0.01
moe_stats_interval = 10 # upload expert usage and gradient diagnostics every 10 steps

# 6 * 1024 * 40 = 245,760 tokens per optimizer step
batch_size = 6
gradient_accumulation_steps = 5 * 8

# 245,760 tokens/iter * 10,000 iters = 2.4576B training tokens
max_iters = 10000
lr_decay_iters = 10000
warmup_iters = 200

# evaluation and checkpointing
eval_interval = 200
eval_iters = 20
log_interval = 1
save_interval = 2000
always_save_checkpoint = True

# Dynamic token dispatch currently runs more reliably without torch.compile.
compile = False

# auxiliary AdamW: tied head, position embeddings, scalars, and routers
learning_rate = 1.2e-3
min_lr = 1.2e-4
weight_decay = 1e-1
beta1 = 0.8
beta2 = 0.95
adam_lr_head = 1.2e-3
adam_lr_embed = 1.2e-3
adam_lr_scalar = 1.2e-3

# Muon: attention, dense MLP, and expert matrices
use_muon = True
muon_lr = 0.02
muon_momentum = 0.95
muon_weight_decay = 0.01
muon_momentum_start = 0.85
muon_momentum_warmup_iters = 600
