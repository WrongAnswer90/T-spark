# config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB
# launch as the following (e.g. in a screen session) and wait ~5 days:
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

out_dir = 'out-muon-qkv-fixed'
wandb_log = True
wandb_entity = 'chenxinyang2006-peking-university'
wandb_project = 'tokenspark-wyc-bs'
wandb_run_name = 'gpt2-n12-muon-qkv-fixed'

# these make the total batch size be ~0.5M
# 12 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 491,520
batch_size = 12
block_size = 1024
gradient_accumulation_steps = 5 * 8

# 491,520 tokens/iter * 5,000 iters = 2.46B training tokens
max_iters = 5000
lr_decay_iters = 5000
warmup_iters = 100

# eval stuff
eval_interval = 100
eval_iters = 20
log_interval = 1

# checkpoint: save every save_interval iters only
save_interval = 1000
always_save_checkpoint = True

# optimizer
learning_rate = 6e-4  # scheduler reference LR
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
muon_momentum_warmup_iters = 300
adam_lr_head = 6e-4    # tied token embedding + output head
adam_lr_embed = 6e-4   # learned position embedding
adam_lr_scalar = 6e-4  # LayerNorm and other scalar parameters