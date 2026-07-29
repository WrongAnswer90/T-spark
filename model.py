"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.qk_norm = config.qk_norm
        self.qk_norm_eps = config.qk_norm_eps
        self.use_value_residual = config.value_residual
        if self.use_value_residual:
            self.value_residual_mix = nn.Parameter(torch.tensor(0.5))
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, value_residual=None, collect_head_stats=False):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        if self.use_value_residual:
            if value_residual is None:
                value_residual = v
            v = torch.lerp(v, value_residual, self.value_residual_mix)
        if self.qk_norm:
            # Parameter-free per-head RMSNorm, matching modded-nanogpt.
            head_dim = q.size(-1)
            q = F.rms_norm(q, (head_dim,), eps=self.qk_norm_eps)
            k = F.rms_norm(k, (head_dim,), eps=self.qk_norm_eps)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        head_stats = None
        if collect_head_stats:
            y_float = y.detach().float()
            token_rms = y_float.square().mean(dim=-1).sqrt()
            head_stats = torch.stack([
                token_rms.mean(dim=(0, 2)),
                token_rms.amax(dim=(0, 2)),
                y_float.abs().amax(dim=(0, 2, 3)),
            ], dim=-1)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        if collect_head_stats:
            return y, value_residual, head_stats
        return y, value_residual

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.mlp_type = config.mlp_type
        if self.mlp_type == 'gelu':
            hidden_dim = 4 * config.n_embd
            self.c_fc = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        elif self.mlp_type == 'swiglu':
            hidden_dim = 8 * config.n_embd // 3
            assert 3 * hidden_dim == 8 * config.n_embd
            self.c_fc = nn.Linear(config.n_embd, 2 * hidden_dim, bias=config.bias)
            self.c_fc.weight.muon_split_count = 2
        else:
            raise ValueError(f"Unknown mlp_type: {self.mlp_type!r}")
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        if self.mlp_type == 'swiglu':
            gate, value = x.chunk(2, dim=-1)
            x = F.silu(gate) * value
        else:
            x = F.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)
        self.use_embedding_shortcut = config.embedding_shortcut
        if self.use_embedding_shortcut:
            self.embedding_mix = nn.Parameter(torch.tensor([1.0, 0.0]))

    def forward(self, x, x0=None, value_residual=None, collect_head_stats=False):
        if self.use_embedding_shortcut:
            assert x0 is not None
            x = self.embedding_mix[0] * x + self.embedding_mix[1] * x0
        if collect_head_stats:
            attn_out, value_residual, head_stats = self.attn(
                self.ln_1(x), value_residual, collect_head_stats=True
            )
        else:
            attn_out, value_residual = self.attn(self.ln_1(x), value_residual)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        if collect_head_stats:
            return x, value_residual, head_stats
        return x, value_residual

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    qk_norm: bool = False # parameter-free per-head RMSNorm on queries and keys
    qk_norm_eps: float = 1e-6
    mlp_type: str = 'gelu' # 'gelu' or equal-parameter-count 'swiglu'
    zero_init_residual: bool = False # zero-init attention and MLP output projections
    tie_word_embeddings: bool = True # share token embedding and LM head weights
    value_residual: bool = False # mix each layer's V with the first layer's V
    embedding_shortcut: bool = False # mix each block input with the initial embedding

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.transformer.wte.weight = self.lm_head.weight

        # init all weights
        self.apply(self._init_weights)
        # Initialize both residual branches at zero, or use GPT-2 scaled init.
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                if config.zero_init_residual:
                    torch.nn.init.zeros_(p)
                else:
                    torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report both physical storage and the non-embedding count used for MFU
        print("total parameters: %.2fM" % (self.get_num_params(non_embedding=False)/1e6,))
        print("non-embedding parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """Return the physical or non-embedding parameter count."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
            if self.transformer.wte.weight is not self.lm_head.weight:
                n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, collect_head_stats=False):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        x0 = x
        value_residual = None
        all_head_stats = []
        for block in self.transformer.h:
            if collect_head_stats:
                x, value_residual, head_stats = block(
                    x, x0, value_residual, collect_head_stats=True
                )
                all_head_stats.append(head_stats)
            else:
                x, value_residual = block(x, x0, value_residual)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        if collect_head_stats:
            return logits, loss, torch.stack(all_head_stats)
        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type,
                             use_muon=False, muon_lr=0.02,
                             muon_momentum=0.95, muon_weight_decay=0.0,
                             adam_lr_head=None, adam_lr_embed=None,
                             adam_lr_scalar=None):
        if not use_muon:
            param_dict = {
                name: parameter for name, parameter in self.named_parameters()
                if parameter.requires_grad
            }
            decay_params = [
                parameter for parameter in param_dict.values()
                if parameter.dim() >= 2
            ]
            nodecay_params = [
                parameter for parameter in param_dict.values()
                if parameter.dim() < 2
            ]
            optim_groups = [
                {'params': decay_params, 'weight_decay': weight_decay},
                {'params': nodecay_params, 'weight_decay': 0.0},
            ]
            num_decay_params = sum(p.numel() for p in decay_params)
            num_nodecay_params = sum(p.numel() for p in nodecay_params)
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
            fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
            use_fused = fused_available and device_type == 'cuda'
            extra_args = dict(fused=True) if use_fused else dict()
            optimizer = torch.optim.AdamW(
                optim_groups, lr=learning_rate, betas=betas, **extra_args
            )
            print(f"using fused AdamW: {use_fused}")
            return optimizer

        from muon import SingleDeviceMuonWithAuxAdam

        adam_lr_head = learning_rate if adam_lr_head is None else adam_lr_head
        adam_lr_embed = learning_rate if adam_lr_embed is None else adam_lr_embed
        adam_lr_scalar = learning_rate if adam_lr_scalar is None else adam_lr_scalar

        # Assign output head and input embeddings by identity so tied and untied
        # configurations both place every parameter in exactly one AdamW group.
        wte = self.transformer['wte']
        wpe = self.transformer['wpe']
        assert isinstance(wte, nn.Embedding)
        assert isinstance(wpe, nn.Embedding)
        head_params = [self.lm_head.weight]
        embed_params = [wpe.weight]
        if wte.weight is not self.lm_head.weight:
            embed_params.append(wte.weight)

        assigned_ids = {id(p) for p in head_params + embed_params}
        hidden_matrix_params = []
        scalar_params = []
        qkv_count = 0
        swiglu_count = 0
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad or id(parameter) in assigned_ids:
                continue
            if parameter.ndim >= 2:
                if name.endswith('attn.c_attn.weight'):
                    assert parameter.size(0) == 3 * parameter.size(1)
                    parameter.muon_split_count = 3
                    qkv_count += 1
                elif getattr(parameter, 'muon_split_count', 1) == 2:
                    swiglu_count += 1
                hidden_matrix_params.append(parameter)
            else:
                scalar_params.append(parameter)

        grouped_params = (
            head_params + embed_params + scalar_params + hidden_matrix_params
        )
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        assert len(grouped_params) == len(trainable_params)
        assert len({id(p) for p in grouped_params}) == len(grouped_params)

        param_groups = [
            dict(params=head_params, lr=adam_lr_head, betas=betas, eps=1e-10,
                 weight_decay=weight_decay, use_muon=False),
            dict(params=embed_params, lr=adam_lr_embed, betas=betas, eps=1e-10,
                 weight_decay=weight_decay, use_muon=False),
            dict(params=scalar_params, lr=adam_lr_scalar, betas=betas, eps=1e-10,
                 weight_decay=0.0, use_muon=False),
            dict(params=hidden_matrix_params, lr=muon_lr,
                 momentum=muon_momentum, weight_decay=muon_weight_decay,
                 nesterov=True, ns_steps=5, use_muon=True),
        ]
        optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
        optimizer.group_base_lrs = [group['lr'] for group in param_groups]

        print(f"Muon params: {len(hidden_matrix_params)} tensors, "
              f"{sum(p.numel() for p in hidden_matrix_params):,} parameters, "
              f"lr={muon_lr}, split QKV={qkv_count}, "
              f"split SwiGLU={swiglu_count}")
        print(f"Output head params: {len(head_params)} tensors, "
              f"{sum(p.numel() for p in head_params):,} parameters, lr={adam_lr_head}")
        print(f"Input/position embed params: {len(embed_params)} tensors, "
              f"{sum(p.numel() for p in embed_params):,} parameters, lr={adam_lr_embed}")
        print(f"Scalar params: {len(scalar_params)} tensors, "
              f"{sum(p.numel() for p in scalar_params):,} parameters, lr={adam_lr_scalar}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
