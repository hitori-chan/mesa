# Copyright 2018 Rob Clark
# Copyright 2019 Collabora, Ltd.
# SPDX-License-Identifier: MIT

libasahi_agx_files = files(
  'agx_compile.c',
  'agx_dce.c',
  'agx_liveness.c',
  'agx_insert_waits.c',
  'agx_nir_branch_selects.c',
  'agx_nir_hoist_join_reads.c',
  'agx_nir_join_compares.c',
  'agx_nir_lower_address.c',
  'agx_nir_lower_cull_distance.c',
  'agx_nir_lower_fminmax.c',
  'agx_nir_lower_frag_sidefx.c',
  'agx_nir_lower_sad.c',
  'agx_nir_split_shared_bytes.c',
  'agx_nir_lower_sample_mask.c',
  'agx_nir_lower_discard_zs_emit.c',
  'agx_nir_lower_dot8.c',
  'agx_nir_lower_interpolation.c',
  'agx_nir_lower_shared_bitsize.c',
  'agx_nir_lower_subgroups.c',
  'agx_nir_insert_yields.c',
  'agx_nir_lower_tile_raw.c',
  'agx_nir_lower_texture.c',
  'agx_nir_opt_one_trip_loops.c',
  'agx_nir_opt_phi_mods.c',
  'agx_nir_opt_position_derivs.c',
  'agx_nir_opt_unread_phis.c',
  'agx_nir_opt_preamble.c',
  'agx_nir_opt_records.c',
  'agx_nir_opt_turns.c',
  'agx_nir_scale_linear.c',
  'agx_nir_unroll_shared_loops.c',
  'agx_nir_read_texels.c',
  'agx_nir_remake_past_rays.c',
  'agx_nir_scale_in_loops.c',
  'agx_nir_share_differences.c',
  'agx_nir_unswitch_loops.c',
  'agx_lower_64bit.c',
  'agx_lower_divergent_shuffle.c',
  'agx_lower_parallel_copy.c',
  'agx_lower_pseudo.c',
  'agx_lower_spill.c',
  'agx_lower_uniform_sources.c',
  'agx_pack.c',
  'agx_pack3.c',
  'agx_performance.c',
  'agx_print.c',
  'agx_pressure_schedule.c',
  'agx_ir.c',
  'agx_opt_cse.c',
  'agx_opt_split_collect.c',
  'agx_opt_tail_ifs.c',
  'agx_opt_break_if.c',
  'agx_opt_empty_else.c',
  'agx_opt_jmp_none.c',
  'agx_opt_loop_motion.c',
  'agx_opt_compact_constants.c',
  'agx_opt_promote_constants.c',
  'agx_opt_register_cache.c',
  'agx_optimizer.c',
  'agx_repair_ssa.c',
  'agx_reindex_ssa.c',
  'agx_spill.c',
  'agx_register_allocate.c',
  'agx_validate.c',
  'agx_validate_ra.c',
)

agx_nir_algebraic_c = custom_target(
  input : 'agx_nir_algebraic.py',
  output : 'agx_nir_algebraic.c',
  command : [
    prog_python, '@INPUT@', '-p', dir_compiler_nir,
  ],
  capture : true,
  depend_files : nir_algebraic_depends,
)

agx_opcodes_h = custom_target(
  input : ['agx_opcodes.h.py'],
  output : 'agx_opcodes.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

idep_agx_opcodes_h = declare_dependency(
  sources : [agx_opcodes_h],
  include_directories : include_directories('.'),
)

agx_opcodes_c = custom_target(
  input : ['agx_opcodes.c.py'],
  output : 'agx_opcodes.c',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

agx_builder_h = custom_target(
  input : ['agx_builder.h.py'],
  output : 'agx_builder.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

idep_agx_builder_h = declare_dependency(
  sources : [agx_builder_h],
  include_directories : include_directories('.'),
)

libasahi_compiler = static_library(
  'asahi_compiler',
  [libasahi_agx_files, agx_opcodes_c, agx_nir_algebraic_c],
  dependencies: [idep_nir, idep_agx_opcodes_h, idep_agx_builder_h, idep_mesautil, idep_libagx, idep_agx3_pack_h],
  link_with : [libagx2_disasm, libagx3_disasm],
  c_args : [no_override_init_args, '-Wno-c2x-extensions'],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

if with_tests
  agx_tests = executable(
      'agx_tests',
      files(
         'test/test-break-copies.cpp',
         'test/test-branch-lod.cpp',
         'test/test-branch-selects.cpp',
         'test/test-compact-constants.cpp',
         'test/test-hoist-join-reads.cpp',
         'test/test-hoist-lane-reads.cpp',
         'test/test-join-compares.cpp',
         'test/test-lower-address.cpp',
         'test/test-lower-dot8.cpp',
         'test/test-lower-sad.cpp',
         'test/test-minifloat.cpp',
         'test/test-opt-preamble.cpp',
         'test/test-position-derivs.cpp',
         'test/test-optimizer.cpp',
         'test/test-lower-pseudo.cpp',
         'test/test-kill-cse.cpp',
         'test/test-lower-uniform-sources.cpp',
         'test/test-late-tests.cpp',
         'test/test-lower-parallel-copy.cpp',
         'test/test-lower-spill.cpp',
         'test/test-loop-motion.cpp',
         'test/test-register-cache.cpp',
         'test/test-scale-linear.cpp',
         'test/test-schedule-kill.cpp',
         'test/test-spill-edge.cpp',
         'test/test-switches.cpp',
         'test/test-tex-base.cpp',
         'test/test-tex-rows.cpp',
         'test/test-phi-mods.cpp',
         'test/test-records.cpp',
         'test/test-turns.cpp',
         'test/test-unread-phis.cpp',
         'test/test-unroll-shared.cpp',
         'test/test-early-room.cpp',
         'test/test-end-helpers.cpp',
         'test/test-folds-when-alone.cpp',
         'test/test-group-ids.cpp',
         'test/test-ray-order.cpp',
         'test/test-read-texels.cpp',
         'test/test-remake-past-rays.cpp',
         'test/test-scale-in-loops.cpp',
         'test/test-share-differences.cpp',
         'test/test-unswitch-loops.cpp',
         'test/test-repair-ssa.cpp',
         'test/test-register-allocate.cpp',
         'test/test-pack3.cpp',
         'test/test-table-entry.cpp',
         'test/test-tail-ifs.cpp',
      ),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies: [idep_gtest, idep_nir, idep_agx_opcodes_h, idep_agx_builder_h, idep_mesautil],
      link_with : [libasahi_compiler],
  )

  test('agx_tests', agx_tests, suite : ['asahi'], protocol : 'gtest')

  # An arm that is off by default
  test(
    'agx_tests_spill_edge',
    agx_tests,
    args : ['--gtest_filter=*SpillEdge*'],
    env : ['AGX_G15_SPILL=st,swap,phi,want,pack,immphi,far,top,join,split,war,nearphi,edge'],
    suite : ['asahi'],
    protocol : 'gtest',
  )

  # The ray unit's memory orders with a barrier whether or not the others do
  test(
    'agx_tests_ray_order',
    agx_tests,
    args : ['--gtest_filter=RayOrder*'],
    env : ['AGX_G15_LAT=-spaces'],
    suite : ['asahi'],
    protocol : 'gtest',
  )
endif
