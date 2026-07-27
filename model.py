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
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, collect_head_stats=False):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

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
            return y, head_stats
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class SparseMoE(nn.Module):
    """Token-choice top-k MoE with sorted, grouped expert GEMMs on CUDA."""

    def __init__(self, config):
        super().__init__()
        assert config.moe_num_experts >= 2
        assert 1 <= config.moe_top_k <= config.moe_num_experts
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.router = nn.Linear(config.n_embd, self.num_experts, bias=False)
        # Batched expert parameters: each active expert has exactly the same
        # 4*n_embd hidden width as the original dense GPT MLP.
        hidden_dim = 4 * config.n_embd
        self.c_fc_weight = nn.Parameter(torch.empty(
            self.num_experts, hidden_dim, config.n_embd
        ))
        self.c_proj_weight = nn.Parameter(torch.empty(
            self.num_experts, config.n_embd, hidden_dim
        ))
        if config.bias:
            self.c_fc_bias = nn.Parameter(torch.zeros(self.num_experts, hidden_dim))
            self.c_proj_bias = nn.Parameter(torch.zeros(self.num_experts, config.n_embd))
        else:
            self.register_parameter('c_fc_bias', None)
            self.register_parameter('c_proj_bias', None)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.c_fc_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.c_proj_weight, mean=0.0, std=0.02)
        self.register_buffer(
            '_route_counts', torch.zeros(self.num_experts, dtype=torch.long),
            persistent=False,
        )

    def _grouped_expert_forward(self, sorted_x, offsets, sorted_expert_indices):
        if torch.is_autocast_enabled('cuda'):
            compute_dtype = torch.get_autocast_dtype('cuda')
            sorted_x = sorted_x.to(compute_dtype)
            fc_weights = self.c_fc_weight.transpose(-1, -2).to(compute_dtype)
            proj_weights = self.c_proj_weight.transpose(-1, -2).to(compute_dtype)
        else:
            fc_weights = self.c_fc_weight.transpose(-1, -2)
            proj_weights = self.c_proj_weight.transpose(-1, -2)
        hidden = torch._grouped_mm(sorted_x, fc_weights, offsets)
        if self.c_fc_bias is not None:
            hidden = hidden + self.c_fc_bias[sorted_expert_indices].to(hidden.dtype)
        hidden = F.gelu(hidden)
        output = torch._grouped_mm(hidden, proj_weights, offsets)
        if self.c_proj_bias is not None:
            output = output + self.c_proj_bias[sorted_expert_indices].to(output.dtype)
        return self.dropout(output)

    def _fallback_expert_forward(self, flat_x, topk_indices, topk_probs):
        flat_output = torch.zeros_like(flat_x)
        for expert_idx in range(self.num_experts):
            token_indices, route_slots = torch.where(topk_indices == expert_idx)
            if token_indices.numel() == 0:
                continue
            hidden = F.linear(
                flat_x[token_indices], self.c_fc_weight[expert_idx],
                None if self.c_fc_bias is None else self.c_fc_bias[expert_idx],
            )
            expert_output = F.linear(
                F.gelu(hidden), self.c_proj_weight[expert_idx],
                None if self.c_proj_bias is None else self.c_proj_bias[expert_idx],
            )
            route_weights = topk_probs[token_indices, route_slots].to(expert_output.dtype)
            flat_output.index_add_(
                0, token_indices,
                (self.dropout(expert_output) * route_weights.unsqueeze(-1)).to(
                    flat_output.dtype
                ),
            )
        return flat_output

    def forward(self, x):
        input_shape = x.shape
        flat_x = x.reshape(-1, input_shape[-1])

        # Router math stays in fp32 for stable probabilities under autocast.
        router_logits = self.router(flat_x).float()
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        flat_expert_indices = topk_indices.reshape(-1)
        if self.training:
            with torch.no_grad():
                route_counts = torch.zeros_like(self._route_counts)
                route_counts.scatter_add_(
                    0, flat_expert_indices,
                    torch.ones_like(flat_expert_indices, dtype=route_counts.dtype),
                )
                self._route_counts.add_(route_counts)

        if flat_x.is_cuda and hasattr(torch, '_grouped_mm'):
            token_indices = torch.arange(
                flat_x.size(0), device=flat_x.device
            ).repeat_interleave(self.top_k)
            sort_order = torch.argsort(flat_expert_indices, stable=True)
            sorted_expert_indices = flat_expert_indices[sort_order]
            sorted_token_indices = token_indices[sort_order]
            sorted_x = flat_x[sorted_token_indices]
            counts = torch.zeros(
                self.num_experts, device=flat_x.device, dtype=torch.int32
            )
            counts.scatter_add_(
                0, sorted_expert_indices,
                torch.ones_like(sorted_expert_indices, dtype=torch.int32),
            )
            offsets = counts.cumsum(0, dtype=torch.int32)
            sorted_output = self._grouped_expert_forward(
                sorted_x, offsets, sorted_expert_indices
            )
            sorted_weights = topk_probs.reshape(-1)[sort_order].to(sorted_output.dtype)
            sorted_output = sorted_output * sorted_weights.unsqueeze(-1)
            flat_output = torch.zeros_like(flat_x)
            if self.top_k == 1:
                flat_output.index_copy_(
                    0, sorted_token_indices, sorted_output.to(flat_output.dtype)
                )
            else:
                flat_output.index_add_(
                    0, sorted_token_indices, sorted_output.to(flat_output.dtype)
                )
        else:
            flat_output = self._fallback_expert_forward(
                flat_x, topk_indices, topk_probs
            )

        # Switch-style load balancing: the uniform optimum has aux_loss == 1.
        importance = router_probs.mean(dim=0)
        load = F.one_hot(topk_indices, self.num_experts).float().mean(dim=(0, 1))
        aux_loss = self.num_experts * torch.sum(importance * load)
        return flat_output.view(input_shape), aux_loss

    @torch.no_grad()
    def get_route_counts(self):
        return self._route_counts.clone()

class Block(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        use_moe = (
            config.moe_num_experts > 0
            and (layer_idx + 1) % config.moe_every_n_layers == 0
        )
        self.mlp = SparseMoE(config) if use_moe else MLP(config)

    def forward(self, x, collect_head_stats=False):
        if collect_head_stats:
            attn_out, head_stats = self.attn(self.ln_1(x), collect_head_stats=True)
        else:
            attn_out = self.attn(self.ln_1(x))
        x = x + attn_out
        if isinstance(self.mlp, SparseMoE):
            mlp_out, moe_aux_loss = self.mlp(self.ln_2(x))
        else:
            mlp_out = self.mlp(self.ln_2(x))
            moe_aux_loss = x.new_zeros((), dtype=torch.float32)
        x = x + mlp_out
        if collect_head_stats:
            return x, moe_aux_loss, head_stats
        return x, moe_aux_loss

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    moe_num_experts: int = 0 # 0 keeps the original dense MLP architecture
    moe_top_k: int = 2
    moe_every_n_layers: int = 1
    moe_aux_loss_coef: float = 0.01

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        assert config.moe_num_experts == 0 or config.moe_num_experts >= 2
        assert config.moe_every_n_layers >= 1
        if config.moe_num_experts > 0:
            assert 1 <= config.moe_top_k <= config.moe_num_experts
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([
                Block(config, layer_idx) for layer_idx in range(config.n_layer)
            ]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight') or pn.endswith('c_proj_weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, collect_head_stats=False,
                return_moe_loss=False):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        all_head_stats = []
        moe_aux_losses = []
        for block in self.transformer.h:
            if collect_head_stats:
                x, moe_aux_loss, head_stats = block(x, collect_head_stats=True)
                all_head_stats.append(head_stats)
            else:
                x, moe_aux_loss = block(x)
            if isinstance(block.mlp, SparseMoE):
                moe_aux_losses.append(moe_aux_loss)
        x = self.transformer.ln_f(x)

        if moe_aux_losses:
            moe_aux_loss = torch.stack(moe_aux_losses).mean()
        else:
            moe_aux_loss = x.new_zeros((), dtype=torch.float32)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        outputs = [logits, loss]
        if return_moe_loss:
            outputs.append(moe_aux_loss)
        if collect_head_stats:
            outputs.append(torch.stack(all_head_stats))
        return tuple(outputs)

    def get_moe_route_counts(self):
        return {
            layer_idx: block.mlp.get_route_counts()
            for layer_idx, block in enumerate(self.transformer.h)
            if isinstance(block.mlp, SparseMoE)
        }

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
                              use_muon=False, muon_lr=None, muon_momentum=0.95,
                              muon_weight_decay=0.0, adam_lr_head=None,
                              adam_lr_embed=None, adam_lr_scalar=None):
        if not use_muon:
            # --- Original AdamW (backward compatible) ---
            param_dict = {pn: p for pn, p in self.named_parameters()}
            param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
            decay_params = [
                p for n, p in param_dict.items()
                if p.dim() >= 2 and '.router.' not in n
            ]
            nodecay_params = [
                p for n, p in param_dict.items()
                if p.dim() < 2 or '.router.' in n
            ]
            optim_groups = [
                {'params': decay_params, 'weight_decay': weight_decay},
                {'params': nodecay_params, 'weight_decay': 0.0}
            ]
            num_decay_params = sum(p.numel() for p in decay_params)
            num_nodecay_params = sum(p.numel() for p in nodecay_params)
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
            fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
            use_fused = fused_available and device_type == 'cuda'
            extra_args = dict(fused=True) if use_fused else dict()
            optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
            print(f"using fused AdamW: {use_fused}")
            return optimizer

        # --- Muon + Auxiliary AdamW ---
        from muon import SingleDeviceMuonWithAuxAdam

        # Muon and auxiliary AdamW use independent learning-rate scales.
        if muon_lr is None:
            muon_lr = 0.02
        if adam_lr_head is None:
            adam_lr_head = learning_rate
        if adam_lr_embed is None:
            adam_lr_embed = learning_rate
        if adam_lr_scalar is None:
            adam_lr_scalar = learning_rate

        # Assign parameters by identity so tied wte/lm_head weights are not
        # silently classified as embeddings by named_parameters() de-duplication.
        wte = self.transformer['wte']
        wpe = self.transformer['wpe']
        assert isinstance(wte, nn.Embedding)
        assert isinstance(wpe, nn.Embedding)
        head_params = [self.lm_head.weight]
        embed_params = [wpe.weight]
        if wte.weight is not self.lm_head.weight:
            embed_params.append(wte.weight)

        router_params = [
            parameter
            for module in self.modules()
            if isinstance(module, SparseMoE)
            for parameter in module.router.parameters()
        ]
        assigned_ids = {id(p) for p in head_params + embed_params + router_params}
        hidden_matrix_params = []
        scalar_params = list(router_params)
        for _, p in self.named_parameters():
            if not p.requires_grad or id(p) in assigned_ids:
                continue
            if p.ndim >= 2:
                hidden_matrix_params.append(p)
            else:
                scalar_params.append(p)

        grouped_params = head_params + embed_params + scalar_params + hidden_matrix_params
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        assert len(grouped_params) == len(trainable_params)
        assert len({id(p) for p in grouped_params}) == len(grouped_params)

        param_groups = [
            dict(params=head_params,   lr=adam_lr_head,   betas=betas, eps=1e-10,
                 weight_decay=weight_decay, use_muon=False),
            dict(params=embed_params,  lr=adam_lr_embed,  betas=betas, eps=1e-10,
                 weight_decay=weight_decay, use_muon=False),
            dict(params=scalar_params, lr=adam_lr_scalar, betas=betas, eps=1e-10,
                 weight_decay=0.0, use_muon=False),
            dict(params=hidden_matrix_params, lr=muon_lr, momentum=muon_momentum,
                 weight_decay=muon_weight_decay, use_muon=True),
        ]

        optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
        # Store base LRs for proportional scheduling in train.py
        setattr(optimizer, 'group_base_lrs', [g['lr'] for g in param_groups])

        print(f"Muon params: {len(hidden_matrix_params)} tensors, "
              f"{sum(p.numel() for p in hidden_matrix_params):,} parameters, lr={muon_lr}")
        print(f"Head/shared params: {len(head_params)} tensors, "
              f"{sum(p.numel() for p in head_params):,} parameters, lr={adam_lr_head}")
        print(f"Position embed params: {len(embed_params)} tensors, "
              f"{sum(p.numel() for p in embed_params):,} parameters, lr={adam_lr_embed}")
        print(f"Scalar/router params: {len(scalar_params)} tensors, "
              f"{sum(p.numel() for p in scalar_params):,} parameters, lr={adam_lr_scalar}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        # Only top-k experts are active per token; inactive expert parameters do
        # not contribute matrix-multiply FLOPs even though they count as capacity.
        for module in self.modules():
            if isinstance(module, SparseMoE):
                expert_params = (
                    module.c_fc_weight.numel() + module.c_proj_weight.numel()
                )
                if module.c_fc_bias is not None:
                    expert_params += module.c_fc_bias.numel()
                if module.c_proj_bias is not None:
                    expert_params += module.c_proj_bias.numel()
                active_fraction = module.top_k / module.num_experts
                N -= expert_params * (1.0 - active_fraction)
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
