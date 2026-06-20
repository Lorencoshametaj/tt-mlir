// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Test that a ttcore.composite "moe_decode" is promoted to the fused
// all_to_all_dispatch_metadata -> weight-prep -> moe_compute op set, with
// moe_compute reading a2a's dispatched/indices/scores results directly. The
// device-derived tilize-drain core is finalized later (TTNNDeduceMoEComputeLayouts);
// this checks the structural build only, so force-promote (no device validation).

// RUN: ttmlir-opt --ttcore-register-device --ttnn-resolve-composites="composite-resolution=force-promote" %s | FileCheck %s

#dram = #ttnn.buffer_type<dram>
#tokens   = #ttnn.ttnn_layout<(d0, d1, d2, d3) -> (d0 * 32 + d1 * 32 + d2, d3), <1x1>, memref<32x512xbf16, #dram>, <interleaved>>
#idx      = #ttnn.ttnn_layout<(d0, d1, d2, d3) -> (d0 * 32 + d1 * 32 + d2, d3), <1x1>, memref<32x4xui16, #dram>, <interleaved>>
#scr      = #ttnn.ttnn_layout<(d0, d1, d2, d3) -> (d0 * 32 + d1 * 32 + d2, d3), <1x1>, memref<32x4xbf16, #dram>, <interleaved>>
#map      = #ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<8x64xui16, #dram>, <interleaved>>
#w        = #ttnn.ttnn_layout<(d0, d1, d2, d3) -> (d0 * 4096 + d1 * 512 + d2, d3), <1x1>, memref<4096x512xbf16, #dram>, <interleaved>>
#combine  = #ttnn.ttnn_layout<(d0, d1, d2) -> (d0 * 32 + d1, d2), <1x1>, memref<128x512xbf16, #dram>, <interleaved>>

// CHECK-LABEL: func.func @moe_decode_resolve
// CHECK: "ttnn.all_to_all_dispatch_metadata"
// CHECK: "ttnn.prepare_moe_compute_w0_w1_weights"
// CHECK: "ttnn.prepare_moe_compute_w2_weights"
// CHECK: "ttnn.moe_compute"
// CHECK-SAME: cluster_axis = 1 : ui32
// CHECK-SAME: intermediate_size = 512 : ui32
// CHECK-NOT: "ttcore.composite"
// CHECK-NOT: @moe_decode_decomp
module attributes {} {
  func.func @moe_decode_resolve(
      %tokens: tensor<1x1x32x512xbf16, #tokens>,
      %indices: tensor<1x1x32x4xui16, #idx>,
      %scores: tensor<1x1x32x4xbf16, #scr>,
      %mapping: tensor<8x64xui16, #map>,
      %w0: tensor<1x8x512x512xbf16, #w>,
      %w1: tensor<1x8x512x512xbf16, #w>,
      %w2: tensor<1x8x512x512xbf16, #w>
  ) -> tensor<4x32x512xbf16, #combine> {
    %0 = "ttcore.composite"(%tokens, %indices, %scores, %mapping, %w0, %w1, %w2)
        <{composite_name = "moe_decode",
          decomposition = @moe_decode_decomp,
          composite_attributes = {
            num_devices = 8 : i64,
            cluster_axis = 1 : i64,
            layer_id = 0 : i64,
            output_height_shard_dim = 4 : i64,
            intermediate_size = 512 : i64,
            activation_function = "silu"}}>
        : (tensor<1x1x32x512xbf16, #tokens>, tensor<1x1x32x4xui16, #idx>,
           tensor<1x1x32x4xbf16, #scr>, tensor<8x64xui16, #map>,
           tensor<1x8x512x512xbf16, #w>, tensor<1x8x512x512xbf16, #w>,
           tensor<1x8x512x512xbf16, #w>)
          -> tensor<4x32x512xbf16, #combine>
    return %0 : tensor<4x32x512xbf16, #combine>
  }

  func.func private @moe_decode_decomp(
      tensor<1x1x32x512xbf16, #tokens>, tensor<1x1x32x4xui16, #idx>,
      tensor<1x1x32x4xbf16, #scr>, tensor<8x64xui16, #map>,
      tensor<1x8x512x512xbf16, #w>, tensor<1x8x512x512xbf16, #w>,
      tensor<1x8x512x512xbf16, #w>) -> tensor<4x32x512xbf16, #combine>
}
