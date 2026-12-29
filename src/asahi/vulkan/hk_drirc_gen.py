#!/usr/bin/env python3
# Copyright 2024 Valve Corporation
# Copyright 2024 Alyssa Rosenzweig
# SPDX-License-Identifier: MIT

import argparse
import sys

VALID_COMMON_VK_OPTIONS = {
    "force_vk_devicename",
    "force_vk_vendor",
    "heap_memory_percent",
}

def declare_options():
    import drirc_gen

    B = drirc_gen.DrircBool
    I = drirc_gen.DrircInt

    misc_options = [
        I("hk_geometry_heap_size_mb", 128, 16, 1024,
          "Size in MiB of the tessellation/geometry-shader scratch heap",
          c_name="geometry_heap_size_mb"),
        B("hk_disable_border_emulation", False,
          "Disable custom border colour emulation",
          c_name="disable_border_emulation"),
        B("hk_fake_minmax", False,
          "Fake support for min/max filtering",
          c_name="fake_minmax"),
        B("hk_image_view_min_lod", False,
          "Emulate VK_EXT_image_view_min_lod (conformant but slower)",
          c_name="image_view_min_lod"),
        B("hk_enable_vertex_pipeline_stores_atomics", False,
          "Enable vertexPipelineStoresAndAtomics",
          c_name="enable_vertex_pipeline_stores_atomics"),
        B("hk_d3d_nearest_mip", False,
          "Direct3D's mip rounding: the upper level at an explicit LOD of exactly x.5 with a point mip filter",
          c_name="d3d_nearest_mip"),
        B("hk_disable_aniso_single_level", False,
          "G15: no anisotropic filtering of a view with one mip level, as Direct3D's drivers",
          c_name="disable_aniso_single_level"),
        B("hk_pixel_interlock", False,
          "Expose fragmentShaderPixelInterlock (unordered between a pixel's samples at MSAA)",
          c_name="pixel_interlock"),
        B("hk_sampled_views_as_arrays", False,
          "G15: sampled 1D and 2D views as arrays of one, for Direct3D 12's reinterpretation",
          c_name="sampled_views_as_arrays"),
        B("hk_tri_merge_derivatives", False,
          "G15: Metal's triangle merging, kept for fragment shaders with derivatives (a merged quad's derivatives read the other triangle's plane)",
          c_name="tri_merge_derivatives"),
        B("hk_fake_fp32_denorm_preserve", False,
          "Fake support for preserving fp32 denormals (they are flushed)",
          c_name="fake_fp32_denorm_preserve"),
        B("hk_compress_storage_targets", False,
          "G15: a large colour target that shaders write too compresses, by its layouts: no VK_KHR_unified_image_layouts",
          c_name="compress_storage_targets"),
        B("hk_blend_in_main", False,
          "G15: a fragment shader that blends gets a second program with its pipeline's blending in it, as Metal's",
          c_name="blend_in_main"),
        B("hk_skip_buffer_markers", False,
          "Skip VK_AMD_buffer_marker writes: Direct3D 12's WriteBufferImmediate markers, which D3DMetal drops for nearly every game",
          c_name="skip_buffer_markers"),
    ]

    debug_options = []
    features_options = []
    performance_options = []

    drirc_gen.add_common_vk_options(debug_options, features_options, misc_options,
                                    valid_options=VALID_COMMON_VK_OPTIONS,
                                    # Use 1/2 of total size to avoid swapping
                                    defaults={"heap_memory_percent": 0.5})
    drirc_gen.add_common_vk_wsi_options(debug_options, performance_options)

    return [
        drirc_gen.DrircSection("Debugging", debug_options, c_name="debug"),
        drirc_gen.DrircSection("Performance", performance_options, c_name="performance"),
        drirc_gen.DrircSection("Miscellaneous", misc_options, c_name="misc"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--import-path', required=True)
    parser.add_argument('--drirc-src', required=True)
    parser.add_argument('--drirc-hdr', required=True)
    parser.add_argument('--validate', required=True)
    args = parser.parse_args()

    sys.path.insert(0, args.import_path)
    import drirc_gen

    options = declare_options()

    drirc_gen.drirc_validate([args.validate], options)

    drirc_gen.drirc_generate(args.drirc_src, args.drirc_hdr, "hk", options)


if __name__ == '__main__':
    main()
