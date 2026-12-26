# -*- coding: utf-8 -*-
"""ColdstartCPI with trainable LoRA adapters in the last six ProtBert blocks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_features import FROZEN_LAYERS, PROTEIN_MAX


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=0.05):
        super(LoRALinear, self).__init__()
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scale


class ColdstartCPI(nn.Module):
    """BindingDB_AIBind branch from Train/ColdstartCPI/model.py."""
    def __init__(self, unify_num=512, head_num=4):
        super(ColdstartCPI, self).__init__()

        def decouple(dim):
            return nn.Sequential(nn.Linear(dim, dim), nn.PReLU(),
                                 nn.Linear(dim, unify_num), nn.PReLU())

        self.c_g_unit = decouple(300)
        self.c_m_unit = decouple(300)
        self.p_g_unit = decouple(1024)
        self.p_m_unit = decouple(1024)
        self.Interacting_Layer = nn.TransformerEncoderLayer(
            unify_num, head_num, dropout=0.1, batch_first=True)
        self.predict_layer = nn.Sequential(
            nn.Linear(unify_num * 2, unify_num * 2),
            nn.PReLU(),
            nn.Dropout(0.1),
            nn.Linear(unify_num * 2, 2),
        )

    def forward(self, input_tensors):
        c_g_f, c_m, p_g_f, p_m = input_tensors
        c_g_f = self.c_g_unit(c_g_f)
        c_m = self.c_m_unit(c_m)
        p_g_f = self.p_g_unit(p_g_f)
        p_m = self.p_m_unit(p_m)
        unite_m = torch.cat([c_g_f.unsqueeze(1), c_m, p_g_f.unsqueeze(1), p_m], dim=1)
        # Preserve the original CPI layer's handling of zero-padded positions.
        inter_m = self.Interacting_Layer(unite_m)
        inter_f = torch.cat([inter_m[:, 0], inter_m[:, c_m.size(1) + 1]], dim=1)
        return self.predict_layer(inter_f)


def protein_pool(hidden, lengths):
    """Exclude CLS, SEP and padding from both the global and residue features."""
    residues = hidden[:, 1:-1]
    valid = torch.arange(residues.size(1), device=hidden.device)[None] < lengths[:, None]
    residues = residues.masked_fill(~valid.unsqueeze(-1), 0)
    vector = residues.sum(1, dtype=torch.float32) / lengths[:, None]
    # Truncate only the local branch after full-sequence mean pooling.
    local = residues[:, :PROTEIN_MAX]
    matrix = F.pad(local, (0, 0, 0, PROTEIN_MAX - local.size(1)))
    return vector, matrix


class ProtTransTurning(nn.Module):
    def __init__(self, bert):
        super(ProtTransTurning, self).__init__()
        self.layers = bert.encoder.layer[FROZEN_LAYERS:]
        if len(self.layers) != 6 or bert.config.hidden_size != 1024 or bert.config.num_attention_heads != 16:
            raise ValueError('Expected the 30-layer ProtBert-BFD backbone')
        self.layers.requires_grad_(False)
        for layer in self.layers:
            att = layer.attention.self
            if att.dropout.p != 0 or att.position_embedding_type != 'absolute':
                raise ValueError('Unexpected attention configuration')
            att.query = LoRALinear(att.query)
            att.value = LoRALinear(att.value)
        self.cpi = ColdstartCPI(unify_num=512, head_num=4)

    def protein_features(self, hidden, lengths):
        """Run the original BERT projections with memory-efficient self-attention."""
        b, n, _ = hidden.size()
        valid = torch.arange(n, device=hidden.device)[None] < lengths[:, None] + 2
        for layer in self.layers:
            att = layer.attention.self
            q, k, v = (proj(hidden).view(b, n, 16, 64).transpose(1, 2)
                       for proj in (att.query, att.key, att.value))
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            context = context.transpose(1, 2).reshape(b, n, 1024)
            out = layer.attention.output(context, hidden)
            hidden = layer.output(layer.intermediate(out), out)
        return protein_pool(hidden, lengths)

    def forward(self, input_tensors):
        c_g, c_m, hidden, lengths = input_tensors
        p_g, p_m = self.protein_features(hidden, lengths)
        return self.cpi([c_g, c_m, p_g, p_m])

    def trainable_state(self):
        return {name: p.detach() for name, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self, state):
        # The immutable base comes from its verified checkpoint, never from another run.
        current = self.trainable_state()
        if current.keys() != state.keys():
            raise ValueError('Incomplete or incompatible LoRA/CPI checkpoint')
        for name, param in current.items():
            if param.shape != state[name].shape or param.dtype != state[name].dtype:
                raise ValueError('Incompatible parameter: ' + name)
            param.copy_(state[name])
