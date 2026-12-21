"""Three-stream FLUX inference adapted from OminiControl (Apache-2.0).

Text and image use the base projections. Only the prior uses the adapter.
All streams participate in the same bidirectional attention.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from peft.tuners.tuners_utils import BaseTunerLayer


@contextmanager
def route_adapter(enabled, *layers):
    """Temporarily select the prior adapter on the given projections."""
    saved = []
    try:
        for layer in layers:
            if isinstance(layer, BaseTunerLayer):
                saved.append((layer, layer.scaling["default"]))
                layer.scaling["default"] = float(enabled)
        yield
    finally:
        for layer, scale in saved:
            layer.scaling["default"] = scale


def joint_attention(attn, states, positions, *, dual):
    def heads(tensor):
        batch, length, width = tensor.shape
        return tensor.view(batch, length, attn.heads, width // attn.heads).transpose(1, 2)

    queries, keys, values = [], [], []
    for i, (state, position) in enumerate(zip(states, positions)):
        if dual and i == 0:
            q = attn.norm_added_q(heads(attn.add_q_proj(state)))
            k = attn.norm_added_k(heads(attn.add_k_proj(state)))
            v = heads(attn.add_v_proj(state))
        else:
            with route_adapter(i == 2, attn.to_q, attn.to_k, attn.to_v):
                q = attn.norm_q(heads(attn.to_q(state)))
                k = attn.norm_k(heads(attn.to_k(state)))
                v = heads(attn.to_v(state))
        queries.append(apply_rotary_emb(q, position))
        keys.append(apply_rotary_emb(k, position))
        values.append(v)

    key, value = torch.cat(keys, dim=2), torch.cat(values, dim=2)
    outputs = []
    for i, query in enumerate(queries):
        result = F.scaled_dot_product_attention(query, key, value)
        result = result.transpose(1, 2).reshape_as(states[i])
        if dual and i == 0:
            result = attn.to_add_out(result)
        elif getattr(attn, "to_out", None) is not None:
            with route_adapter(i == 2, attn.to_out[0]):
                result = attn.to_out[0](result)
        outputs.append(result)
    return outputs


def dual_block(block, states, embeddings, positions):
    variables = [block.norm1_context(states[0], emb=embeddings[0])]
    for i in (1, 2):
        with route_adapter(i == 2, block.norm1.linear):
            variables.append(block.norm1(states[i], emb=embeddings[i]))
    attention = joint_attention(block.attn, [v[0] for v in variables], positions, dual=True)

    outputs = []
    for i, (state, attended, params) in enumerate(zip(states, attention, variables)):
        _, gate, shift, scale, mlp_gate = params
        state = state + attended * gate[:, None]
        norm = block.norm2_context if i == 0 else block.norm2
        features = norm(state) * (1 + scale[:, None]) + shift[:, None]
        if i == 0:
            update = block.ff_context(features)
        else:
            with route_adapter(i == 2, block.ff.net[2]):
                update = block.ff(features)
        outputs.append(state + update * mlp_gate[:, None])
    return outputs


def single_block(block, states, embeddings, positions):
    normalized, gates, mlps = [], [], []
    for i, (state, embedding) in enumerate(zip(states, embeddings)):
        with route_adapter(i == 2, block.norm.linear, block.proj_mlp):
            features, gate = block.norm(state, emb=embedding)
            mlps.append(block.act_mlp(block.proj_mlp(features)))
        normalized.append(features)
        gates.append(gate)
    attention = joint_attention(block.attn, normalized, positions, dual=False)
    outputs = []
    for i, state in enumerate(states):
        with route_adapter(i == 2, block.proj_out):
            update = block.proj_out(torch.cat([attention[i], mlps[i]], dim=2))
        outputs.append(gates[i][:, None] * update + state)
    return outputs


def predict(model, image, prior, text, pooled, positions, timestep, decode_prior):
    """Return image velocity and optionally the final normalized prior features."""
    with route_adapter(False, model.x_embedder):
        image_hidden = model.x_embedder(image)
    with route_adapter(True, model.x_embedder):
        prior_hidden = model.x_embedder(prior)
    states = [model.context_embedder(text), image_hidden, prior_hidden]

    # The prior stays at time zero. Both guidance scales are one.
    time = (timestep.expand(image.shape[0]).to(image.dtype) / 1000) * 1000
    guidance = torch.ones_like(time) * 1000
    image_emb = model.time_text_embed(time, guidance, pooled)
    prior_emb = model.time_text_embed(torch.zeros_like(time), guidance, pooled)
    embeddings = (image_emb, image_emb, prior_emb)

    for block in model.transformer_blocks:
        states = dual_block(block, states, embeddings, positions)
    for block in model.single_transformer_blocks:
        states = single_block(block, states, embeddings, positions)

    velocity = model.proj_out(model.norm_out(states[1], image_emb))
    hidden = model.norm_out(states[2], prior_emb) if decode_prior else None
    return velocity, hidden
