# Reproducible single-GPU training config for the latest 124M model.
# Run from the repository root:
#   python3 train.py config/train_gpt2_124m_swiglu_zero_init_softcap_wsd.py
# The batch settings target an NVIDIA A100 40GB. For less VRAM, reduce
# batch_size and increase gradient_accumulation_steps so their product stays 240.

# I/O and data
out_dir = 'out-gpt2-124m-swiglu-zero-init-softcap-wsd'
init_from = 'scratch'
dataset = 'openwebtext'
wandb_log = False
wandb_entity = ''
wandb_project = 'tokenspark-wyc-bs'
wandb_run_name = 'gpt2-124m-swiglu-zero-init-softcap-wsd'

# model: 124,373,760 parameters including position embeddings
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
dropout = 0.0
bias = False
qk_norm = True
qk_norm_eps = 1e-6
mlp_type = 'swiglu'
zero_init_residual = True
logit_softcap = 30.0

# 48 * 5 * 1024 = 245,760 tokens per optimizer step
batch_size = 48
gradient_accumulation_steps = 5

# 2.4576B training tokens
max_iters = 10000
decay_lr = True
lr_schedule = 'wsd'
warmup_iters = 0
lr_decay_iters = 10000
wsd_decay_iters = 3000

# evaluation and checkpointing
eval_interval = 200
eval_iters = 20
log_interval = 1
save_interval = 2000
always_save_checkpoint = True
eval_only = False

# auxiliary AdamW for tied embedding/head, position embedding, and scalars
learning_rate = 1.2e-3
min_lr = 1.2e-4
weight_decay = 1e-1
beta1 = 0.8
beta2 = 0.95
adam_lr_head = 1.2e-3
adam_lr_embed = 1.2e-3
adam_lr_scalar = 1.2e-3

# Muon for hidden matrices
use_muon = True
muon_lr = 0.02
muon_momentum_start = 0.85
muon_momentum = 0.95
muon_momentum_warmup_iters = 600
muon_weight_decay = 0.0
grad_clip = 1.0

# runtime
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True
seed = 1337
