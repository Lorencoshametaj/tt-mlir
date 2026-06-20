# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Builder test for the fused MoE decode block as a single stablehlo composite.

``builder.moe_decode`` emits ``stablehlo.custom_call @tt.moe_decode``, which
StableHLOToTTIR converts to ``ttcore.composite "moe_decode"`` and
TTNNResolveComposites resolves to all_to_all_dispatch_metadata + weight-prep +
moe_compute. This exercises the whole composite path end-to-end on a galaxy
submesh, checking the combine output against ``moe_decode_golden`` (dispatch +
combine reference) at the relaxed bf4 PCC floor.

Configs mirror the TTIR e2e test (test_moe_compute_full.py), except moe_decode
consumes RAW (un-dispatched) per-device tokens since the composite performs the
all_to_all dispatch internally. Galaxy-only; each config self-skips unless its
mesh-graph descriptor is active. Set ``TTMLIR_PRINT_IR=1`` to dump per-pass IR.
"""

import os
import pytest
import torch
from collections import OrderedDict, namedtuple

import _ttmlir_runtime as tt_runtime
from builder.base.builder_utils import DeferredDevice
from builder.stablehlo.stablehlo_builder import StableHLOBuilder
from builder.base.builder_apis import compile_and_execute_shlo
from conftest import get_request_kwargs

pytestmark = pytest.mark.frontend("shlo")

_RING = tt_runtime.runtime.FabricConfig.FABRIC_1D_RING
_LINEAR = tt_runtime.runtime.FabricConfig.FABRIC_1D

_DESC_1x8 = "single_galaxy_1x8_torus_graph_descriptor.textproto"
_DESC_1x8_LINEAR = "single_galaxy_1x8_linear_graph_descriptor.textproto"
_DESC_DEFAULT = None  # default 32-chip mesh (TT_MESH_GRAPH_DESC_PATH unset)

_Cfg = namedtuple(
    "_Cfg", "id desc cluster_axis hidden inter act has_bias tpd epd k_sel"
)

# (mesh_shape, fabric_config, cfg). mesh_shape/fabric_config are top-level params:
# the conftest device fixture reads them by name from request.node.callspec.params
# to size the mesh and set the runtime fabric (ring vs linear). Mirrors the TTIR
# e2e test_moe_compute_full configs.
_CONFIGS = [
    ((1, 8), _RING, _Cfg("silu_1x8", _DESC_1x8, 1, 1280, 896, "silu", False, 32, 2, 6)),
    (
        (1, 8),
        _RING,
        _Cfg("swiglu_bias_1x8", _DESC_1x8, 1, 2880, 2880, "swiglu", True, 32, 4, 4),
    ),
    (
        (1, 8),
        _LINEAR,
        _Cfg(
            "silu_1x8_linear", _DESC_1x8_LINEAR, 1, 1280, 896, "silu", False, 32, 2, 6
        ),
    ),
    (
        (4, 8),
        _RING,
        _Cfg("silu_4x8", _DESC_DEFAULT, 0, 7168, 2048, "silu", False, 16, 2, 8),
    ),
]
_IDS = [c[2].id for c in _CONFIGS]


def _rand(*shape):
    return torch.rand(*shape, dtype=torch.bfloat16) - 0.5


def _require_mesh_descriptor(basename):
    desc = os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")
    if basename is _DESC_DEFAULT:
        if desc:
            pytest.skip(f"requires the default mesh (MGD unset); {desc} is active")
        return
    if not desc.endswith(basename):
        pytest.skip(f"requires TT_MESH_GRAPH_DESC_PATH ending in {basename}")


def _expert_owner(e, epd, num_dispatch, num_replicated, cluster_axis):
    """Mesh device id (row-major) owning global expert e; mirrors deepseek-v3
    gen_expert_mapping. Collapses to e // epd for a 1D mesh."""
    if cluster_axis == 0 and num_replicated > 1:
        experts_per_cluster = epd * num_dispatch
        return (
            e % experts_per_cluster
        ) // epd * num_replicated + e // experts_per_cluster
    return e // epd


def _gen_raw_tokens(num_dispatch, tpd, hidden, experts, k_sel, seed):
    """Raw (un-dispatched) per-device tokens + routing. The composite's a2a step
    dispatches them; the golden composes dispatch + combine."""
    torch.manual_seed(seed)
    original = _rand(num_dispatch, tpd, hidden)
    indices = torch.zeros(num_dispatch, tpd, k_sel, dtype=torch.uint16)
    for d in range(num_dispatch):
        for t in range(tpd):
            indices[d, t, :] = torch.randperm(experts)[:k_sel].to(torch.uint16)
    scores = torch.rand(num_dispatch, tpd, k_sel, dtype=torch.float32) + 1e-5
    scores = (scores / scores.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    return original, indices, scores


@pytest.mark.parametrize("mesh_shape, fabric_config, cfg", _CONFIGS, ids=_IDS)
def test_moe_decode(mesh_shape, fabric_config, cfg, request):
    _require_mesh_descriptor(cfg.desc)
    from golden.mapping import GoldenMapTensor, apply_sharding

    H, N, L = cfg.hidden, cfg.inter, 1
    num_devices = mesh_shape[0] * mesh_shape[1]
    num_dispatch = mesh_shape[cfg.cluster_axis]  # ring devices along cluster_axis
    num_replicated = num_devices // num_dispatch
    experts = cfg.epd * num_devices
    total_tokens = cfg.tpd * num_dispatch

    original, indices, scores = _gen_raw_tokens(
        num_dispatch, cfg.tpd, H, experts, cfg.k_sel, seed=7
    )
    owner_of = [
        _expert_owner(e, cfg.epd, num_dispatch, num_replicated, cfg.cluster_axis)
        for e in range(experts)
    ]
    # expert_mapping[d, e] = owning device, replicated to every row; must be
    # [num_devices, experts] or the tilize writer deadlocks.
    mapping = torch.tensor(owner_of, dtype=torch.uint16).repeat(num_devices, 1)

    # GLOBAL a2a inputs; raw tokens are token-major (device d holds rows
    # [d*tpd : (d+1)*tpd]) -> a data-parallel shard of the token dim.
    input_full = original.reshape(1, 1, total_tokens, H)
    indices_full = indices.reshape(1, 1, total_tokens, cfg.k_sel)
    scores_full = scores.reshape(1, 1, total_tokens, cfg.k_sel)

    # tokens/indices/scores: cluster-axis mesh dim shards the token dim (dim 2).
    # mapping + weights replicated; combine output shards the token dim (dim 1).
    sd_tokens = [-1, -1]
    sd_tokens[cfg.cluster_axis] = 2
    rep = [-1, -1]
    sd_combine = [-1, -1]
    sd_combine[cfg.cluster_axis] = 1

    # (shape, dtype, golden, shard_dims) per operand, in moe_decode argument order.
    ops = [
        ((1, 1, total_tokens, H), torch.bfloat16, input_full, sd_tokens),
        ((1, 1, total_tokens, cfg.k_sel), torch.uint16, indices_full, sd_tokens),
        ((1, 1, total_tokens, cfg.k_sel), torch.bfloat16, scores_full, sd_tokens),
        ((num_devices, experts), torch.uint16, mapping, rep),
        ((L, cfg.epd, H, N), torch.bfloat16, _rand(L, cfg.epd, H, N), rep),  # w0
        ((L, cfg.epd, H, N), torch.bfloat16, _rand(L, cfg.epd, H, N), rep),  # w1
        ((L, cfg.epd, N, H), torch.bfloat16, _rand(L, cfg.epd, N, H), rep),  # w2
    ]
    if cfg.has_bias:
        ops += [
            ((L, cfg.epd, N), torch.bfloat16, _rand(L, cfg.epd, N), rep),  # bias_0
            ((L, cfg.epd, N), torch.bfloat16, _rand(L, cfg.epd, N), rep),  # bias_1
            ((L, cfg.epd, H), torch.bfloat16, _rand(L, cfg.epd, H), rep),  # bias_2
        ]
    in_shapes, in_types, in_goldens, arg_sd = (list(x) for x in zip(*ops))

    def module(builder: StableHLOBuilder):
        @builder.func(
            in_shapes,
            in_types,
            presharded_args={i: tuple(sd) for i, sd in enumerate(arg_sd)},
            presharded_results={0: tuple(sd_combine)},
        )
        def moe_decode_fn(*args):
            *operands, builder = args
            ms = builder._mesh_shape
            for operand, golden, sd in zip(operands, in_goldens, arg_sd):
                builder._set_golden_tensor(
                    operand,
                    apply_sharding(
                        GoldenMapTensor({0: golden}, mesh_shape=ms), ms, tuple(sd)
                    ),
                )
            b0, b1, b2 = operands[7:10] if cfg.has_bias else (None, None, None)
            return builder.moe_decode(
                *operands[:7],
                num_devices=num_dispatch,
                cluster_axis=cfg.cluster_axis,
                layer_id=0,
                output_height_shard_dim=4,
                intermediate_size=N,
                output_shape=(cfg.k_sel, total_tokens // num_dispatch, H),
                output_type=torch.bfloat16,
                bias_0=b0,
                bias_1=b1,
                bias_2=b2,
                activation_function=cfg.act,
            )

    # NOTE: argument_types_string (tagging weights "parameter" for const-eval
    # weight-prep hoisting) is omitted: after SHLO->TTIR the func is nested under
    # ttcore.device_module, where the argument-types pass can't find it by name.
    # Not needed without trace; revisit when adding an enable_trace variant.
    print_ir = os.environ.get("TTMLIR_PRINT_IR", "") == "1"

    compile_and_execute_shlo(
        module,
        target="ttnn",
        mesh_name="mesh",
        device=DeferredDevice(request),
        mesh_dict=OrderedDict([("x", mesh_shape[0]), ("y", mesh_shape[1])]),
        ttir_pipeline_options=["optimization-level=1"],
        print_ir=print_ir,
        pcc=0.98,
        **get_request_kwargs(request),
    )
