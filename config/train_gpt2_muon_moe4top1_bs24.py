# GPT-2 with a 4-expert top-1 sparse MoE in every layer, batch size 24

out_dir = 'out-muon-moe4top1-grouped-bs24-step2500-lr1.2e3-wd0'
wandb_log = True
wandb_entity = 'chenxinyang2006-peking-university'
wandb_project = 'tokenspark-wyc-bs'
wandb_run_name = 'gpt2-n12-muon-moe4top1-grouped-bs24-step2500-lr1.2e3-wd0'

# model
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
bias = False

# Every layer uses 4 experts; each token activates exactly 1 expert.
moe_num_experts = 4
moe_top_k = 1
moe_every_n_layers = 1
moe_aux_loss_coef = 0.01
moe_stats_interval = 50

# 24 * 1024 * 40 = 983,040 tokens per optimizer step
batch_size = 24
gradient_accumulation_steps = 5 * 8

# 983,040 tokens/iter * 2,500 iters = 2.4576B training tokens
max_iters = 2500
lr_decay_iters = 2500
warmup_iters = 50

# Intervals are scaled to preserve the prior token spacing.
eval_interval = 50
eval_iters = 20
log_interval = 1
save_interval = 500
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

# Muon: attention and expert matrices
use_muon = True
muon_lr = 0.02
muon_momentum = 0.95
muon_weight_decay = 0.0
muon_momentum_start = 0.85
muon_momentum_warmup_iters = 150
