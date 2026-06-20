// REQUIRES: stablehlo
// RUN: ttmlir-opt --stablehlo-to-ttir-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

// stablehlo.custom_call @tt.moe_decode -> ttcore.composite "moe_decode", with
// the string frontend attributes parsed into typed composite_attributes and a
// synthesized all_to_all_dispatch_metadata -> moe_compute decomposition. The
// composite is mesh-agnostic: it carries no expert_mapping operand and no
// num_devices attribute. num_devices is derived from the module mesh
// (mesh[cluster_axis] = mesh[1] = 8) and the expert_mapping is synthesized as a
// replicated [D, E] uint16 constant, both in StableHLOToTTIR.

module @moe_decode attributes {ttcore.meshes = #ttcore.meshes<[<"mesh" = 1x8>]>} {
  func.func public @moe_decode(
      %tokens: tensor<1x1x32x512xbf16>,
      %indices: tensor<1x1x32x4xui16>,
      %scores: tensor<1x1x32x4xbf16>,
      %w0: tensor<1x8x512x512xbf16>,
      %w1: tensor<1x8x512x512xbf16>,
      %w2: tensor<1x8x512x512xbf16>
  ) -> tensor<4x32x512xbf16> {
    // CHECK-LABEL: @moe_decode
    // The expert_mapping is synthesized as a constant and re-inserted as
    // composite operand 3, so the composite has 7 operands again.
    // CHECK: "ttir.constant"
    // CHECK: "ttcore.composite"
    // CHECK-SAME: activation_function = "silu"
    // CHECK-SAME: cluster_axis = 1 : i64
    // CHECK-SAME: intermediate_size = 512 : i64
    // CHECK-SAME: layer_id = 0 : i64
    // CHECK-SAME: num_devices = 8 : i64
    // CHECK-SAME: output_height_shard_dim = 4 : i64
    // CHECK-SAME: composite_name = "moe_decode"
    // CHECK-SAME: decomposition = @moe_decode_decomp
    // The decomposition is the a2a -> moe_compute reference chain.
    // CHECK: func.func private @moe_decode_decomp
    // CHECK: "ttir.all_to_all_dispatch_metadata"
    // CHECK: "ttir.moe_compute"
    %0 = stablehlo.custom_call @tt.moe_decode(%tokens, %indices, %scores, %w0, %w1, %w2)
        {api_version = 0 : i32,
         mhlo.frontend_attributes = {
           cluster_axis = "1", layer_id = "0",
           output_height_shard_dim = "4", intermediate_size = "512",
           activation_function = "silu"}}
        : (tensor<1x1x32x512xbf16>, tensor<1x1x32x4xui16>, tensor<1x1x32x4xbf16>,
           tensor<1x8x512x512xbf16>, tensor<1x8x512x512xbf16>,
           tensor<1x8x512x512xbf16>) -> tensor<4x32x512xbf16>
    return %0 : tensor<4x32x512xbf16>
  }
}
