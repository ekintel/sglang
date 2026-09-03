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
    # The Triton kernel returns torch.empty_like(x), preserving the caller's
    # transposed layout; it then does .transpose(1, 2).view(...).
    result = torch.empty_like(mixed_qkv)
    result.copy_(out)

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

    return result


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


def _assert_linear_chain(retrieve_parent_token, steps):
    if retrieve_parent_token is None:
        return
    expected = torch.arange(
        -1,
        steps - 1,
        device=retrieve_parent_token.device,
        dtype=retrieve_parent_token.dtype,
    )
    expected[0] = 0
    if not torch.equal(
        retrieve_parent_token, expected.expand_as(retrieve_parent_token)
    ):
        raise NotImplementedError(
            "fused_sigmoid_gating_delta_rule_update_cpu target-verify supports a "
            "linear draft chain only (topk <= 1); got a branching EAGLE tree."
        )


def fused_sigmoid_gating_delta_rule_update_cpu(
    *,
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    is_kda=False,
    disable_state_update=False,
    intermediate_states_buffer=None,
    intermediate_state_indices=None,
    cache_steps=None,
    retrieve_parent_token=None,
):
    if intermediate_states_buffer is None:
        return torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            initial_state_source,
            initial_state_indices,
            cu_seqlens,
            use_qk_l2norm_in_kernel,
            softplus_beta,
            softplus_threshold,
        )

    # Target verify. The C++ op consumes one token per sequence and rolls the
    # state in place, so replaying the draft chain step by step against a
    # scratch copy reproduces the fused kernel's snapshots while leaving the
    # real ssm_states untouched (disable_state_update).
    assert not is_kda, "KDA target_verify is not supported on CPU"
    assert a.dim() == 2, f"expected per-token gating [tokens, heads], got {a.shape}"

    batch = cu_seqlens.numel() - 1
    steps = q.shape[1] // batch
    _assert_linear_chain(retrieve_parent_token, steps)

    state_idx = initial_state_indices.to(torch.int64)
    scratch = initial_state_source[state_idx].contiguous()
    step_state_indices = torch.arange(batch, dtype=torch.int32, device=q.device)
    step_cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
    # The caller hands over the whole pool-sized table; the kernel reads it
    # positionally per request, so only the first `batch` rows are ours.
    window_idx = intermediate_state_indices[:batch].to(torch.int64)

    core_attn_out = q.new_empty((1, q.shape[1], v.shape[2], v.shape[3]))
    for t in range(steps):
        # Token `t` of sequence `n` sits at n * steps + t in the packed axis.
        out_t = torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu(
            A_log,
            dt_bias,
            q[:, t::steps].contiguous(),
            k[:, t::steps].contiguous(),
            v[:, t::steps].contiguous(),
            a[t::steps].contiguous(),
            b[t::steps].contiguous(),
            scratch,
            step_state_indices,
            step_cu_seqlens,
            use_qk_l2norm_in_kernel,
            softplus_beta,
            softplus_threshold,
        )
        core_attn_out[:, t::steps] = out_t[:, 0]
        intermediate_states_buffer[window_idx, t] = scratch

    if not disable_state_update:
        initial_state_source[state_idx] = scratch
    return core_attn_out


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
