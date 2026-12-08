# SPDX-License-Identifier: GPL-2.0-only

hk_bvh_include_dir = dir_source_root + '/src/asahi/vulkan/bvh'

hk_bvh_spv = []
# [name, source, defines]: encode_g15_group is encode_g15.comp encoding a
# build in one workgroup, the _chain ones its reads issued together
# (HK_PERFTEST=bvhchain), the _task ones a task carrying its node's children
# and the leaves written in the last pass (bvhtask), refit_g15_fast the refit
# with its reads together (bvhrefit), refit_init refit.comp's preparation
# (refit_g15's too)
foreach s : [['copy', 'copy', []], ['copy_g15', 'copy_g15', []],
             ['encode', 'encode', []], ['encode_g15', 'encode_g15', []],
             ['refit', 'refit', []],
             ['refit_init', 'refit', ['-DHK_REFIT_INIT=1']],
             ['refit_g15', 'refit_g15', []],
             ['refit_g15_fast', 'refit_g15', ['-DHK_REFIT_FAST=1']],
             ['encode_g15_group', 'encode_g15', ['-DHK_G15_ONE_GROUP=1']],
             ['encode_g15_chain', 'encode_g15', ['-DHK_G15_CHAIN=1']],
             ['encode_g15_group_chain', 'encode_g15',
              ['-DHK_G15_ONE_GROUP=1', '-DHK_G15_CHAIN=1']],
             ['encode_g15_task', 'encode_g15',
              ['-DHK_G15_CHAIN=1', '-DHK_G15_TASK=1']],
             ['encode_g15_group_task', 'encode_g15',
              ['-DHK_G15_ONE_GROUP=1', '-DHK_G15_CHAIN=1', '-DHK_G15_TASK=1']]]
  hk_bvh_spv += custom_target(
    s[0] + '.spv.h',
    input : s[1] + '.comp',
    output : s[0] + '.spv.h',
    command : [
      prog_glslang, '-V', '-I' + vk_bvh_include_dir, '-I' + hk_bvh_include_dir,
      '--target-env', 'spirv1.5', '-x', '-o', '@OUTPUT@', '@INPUT@',
      glslang_quiet, vk_glsl_shader_preamble, s[2],
    ],
    depend_files : [vk_bvh_includes, files('hk_bvh_defines.h', 'hk_bvh_g15.h', 'hk_bvh_g15_quant.h')],
  )
endforeach
