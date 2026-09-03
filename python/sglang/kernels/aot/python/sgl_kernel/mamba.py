from typing import Optional

import torch


# mamba
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    conv_states: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    silu_activation: bool,
    pad_slot_id: int,
):
    torch.ops.sgl_kernel.causal_conv1d_fwd(
        x,
        weight,
        bias_,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        silu_activation,
        pad_slot_id,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor],
    silu_activation: bool,
    cache_seqlens: Optional[torch.Tensor],
    conv_state_indices: Optional[torch.Tensor],
    pad_slot_id: int,
):
    torch.ops.sgl_kernel.causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias_,
        silu_activation,
        cache_seqlens,
        conv_state_indices,
        pad_slot_id,
    )


def causal_conv1d_fn_cpu(
    mixed_qkv_transposed,
    conv_weights,
    bias,
    activation,
    conv_states,
    has_initial_state,
    cache_indices,
    query_start_loc,
    seq_lens_cpu,
):
    return torch.ops.sgl_kernel.causal_conv1d_fwd_cpu(
        mixed_qkv_transposed,
        conv_weights,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation == "silu",
        -1,
        True,
    )


def _causal_conv1d_update_cpu_verify(
    mixed_qkv,
    conv_states,
    conv_weights,
    bias,
    activation,
    conv_state_indices,
    intermediate_conv_window,
    intermediate_state_indices,
    retrieve_parent_token,
):
    """Target-verify conv over a linear draft chain.

    Mirrors the Triton `_causal_conv1d_update_kernel`: with DFlash's chain
    metadata (``retrieve_next_token[t] == t + 1``, no siblings) the kernel's
    parent walk degenerates to a rolling window, so the whole draft block is a
    single grouped convolution over ``[history, x]``.
    """
    width = conv_weights.size(-1)
    hist_len = width - 1
    seq_len = mixed_qkv.size(-1)
    cache_idx = conv_state_indices.to(torch.int64)

    history = conv_states[cache_idx][:, :, :hist_len]
    xs = torch.cat([history, mixed_qkv], dim=-1)

    out = torch.nn.functional.conv1d(
        xs.float(),
        conv_weights.float().unsqueeze(1),
        None if bias is None else bias.float(),
        groups=conv_weights.size(0),
    )
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    out = out.to(mixed_qkv.dtype)

    # Window after consuming step t is xs[..., t + 1 : t + width], laid out as
    # [cache line, step, dim, width - 1].
    windows = xs.unfold(-1, hist_len, 1)[:, :, 1 : seq_len + 1, :]
    intermediate_conv_window[intermediate_state_indices.to(torch.int64)] = (
        windows.permute(0, 2, 1, 3)
    )

    conv_states[cache_idx, :, :hist_len] = xs[:, :, seq_len:]

    if retrieve_parent_token is not None:
        # The Triton kernel fuses this; downstream GDN verify reads it.
        retrieve_parent_token[:, 0] = 0
        retrieve_parent_token[:, 1:seq_len] = torch.arange(
            seq_len - 1,
            device=retrieve_parent_token.device,
            dtype=retrieve_parent_token.dtype,
        )

    return out


def causal_conv1d_update_cpu(
    mixed_qkv,
    conv_states,
    conv_weights,
    bias,
    activation,
    conv_state_indices,
    intermediate_conv_window=None,
    intermediate_state_indices=None,
    retrieve_next_token=None,
    retrieve_next_sibling=None,
    retrieve_parent_token=None,
):
    if intermediate_conv_window is not None:
        if retrieve_next_sibling is not None and bool(
            (retrieve_next_sibling != -1).any()
        ):
            raise NotImplementedError(
                "causal_conv1d_update_cpu target-verify supports a linear draft "
                "chain only (topk <= 1); EAGLE tree verify has siblings."
            )
        return _causal_conv1d_update_cpu_verify(
            mixed_qkv,
            conv_states,
            conv_weights,
            bias,
            activation,
            conv_state_indices,
            intermediate_conv_window,
            intermediate_state_indices,
            retrieve_parent_token,
        )
    return torch.ops.sgl_kernel.causal_conv1d_update_cpu(
        mixed_qkv,
        conv_states,
        conv_weights,
        bias,
        activation == "silu",
        None,
        conv_state_indices,
        -1,
        True,
    )


def chunk_gated_delta_rule_cpu(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    head_first,
    use_qk_l2norm_in_kernel,
    initial_state_indices,
):
    core_attn_out, last_recurrent_state = (
        torch.ops.sgl_kernel.chunk_gated_delta_rule_cpu(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            True,  # output_final_state
            cu_seqlens,
            head_first,
            use_qk_l2norm_in_kernel,
            initial_state_indices,
        )
    )
    h = None  # Todo: add return h support
    return core_attn_out, last_recurrent_state, h
