/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* shaderFloat64: AGX has no 64-bit float arithmetic, so a shader's is Mesa's
 * soft-float library (src/compiler/glsl/float64.glsl, Berkeley SoftFloat's) in
 * 32-bit integers: IEEE's rounding to nearest even, denormals, signed zeros,
 * infinities and NaNs kept. The doubles are all gone here, before any pass of
 * ours sees them; what moves them only (loads, stores, varyings, shuffles)
 * takes them as 64-bit integers. A shader without doubles never comes here, and
 * the library is built for the first that has some.
 */

#include "hk_physical_device.h"
#include "hk_shader.h"

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "nir/nir.h"
#include "nir/nir_softfloat.h"
#include "spirv/nir_spirv.h"

#include "float64_spv.h"

static nir_shader *
build_library(void)
{
   static const struct spirv_capabilities caps = {
      .Float64 = true,
      .Int64 = true,
      .Shader = true,
   };
   const struct spirv_to_nir_options options = {
      .capabilities = &caps,
      .environment = NIR_SPIRV_VULKAN,
      .create_library = true,
   };

   nir_shader *lib =
      spirv_to_nir(float64_spv_source, ARRAY_SIZE(float64_spv_source), NULL,
                   MESA_SHADER_COMPUTE, "main", &options, &agx_nir_options);

   NIR_PASS(_, lib, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, lib, nir_lower_returns);
   NIR_PASS(_, lib, nir_inline_functions);

   /* Cleaned up once here, not at each of a shader's operations */
   NIR_PASS(_, lib, nir_opt_copy_prop);
   NIR_PASS(_, lib, nir_opt_deref);
   NIR_PASS(_, lib, nir_lower_vars_to_ssa);
   NIR_PASS(_, lib, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, lib, nir_opt_copy_prop);
   NIR_PASS(_, lib, nir_opt_cse);
   NIR_PASS(_, lib, nir_opt_dce);

   /* Its do { } while (false), six an addition: nir_opt_loop_unroll walks all of
    * a shader for each loop it takes. A loop runs once only when its condition
    * is folded away.
    */
   NIR_PASS(_, lib, nir_opt_constant_folding);
   NIR_PASS(_, lib, nir_opt_dead_cf);
   NIR_PASS(_, lib, agx_nir_opt_one_trip_loops, true, true, true);
   NIR_PASS(_, lib, nir_opt_copy_prop);
   NIR_PASS(_, lib, nir_opt_remove_phis);
   NIR_PASS(_, lib, nir_opt_dce);

   nir_sweep(lib);
   return lib;
}

static const nir_shader *
get_library(struct hk_physical_device *pdev)
{
   simple_mtx_lock(&pdev->fp64_lock);
   if (!pdev->fp64_library)
      pdev->fp64_library = build_library();
   simple_mtx_unlock(&pdev->fp64_lock);

   return pdev->fp64_library;
}

/* A subgroup's reduction, scan or vote of doubles, arithmetic that
 * shader_info::bit_sizes_float does not count
 */
static bool
is_double_subgroup_op(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return nir_src_bit_size(intr->src[0]) == 64;

   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan: {
      nir_op op = nir_intrinsic_reduction_op(intr);
      return intr->def.bit_size == 64 &&
             nir_alu_type_get_base_type(nir_op_infos[op].output_type) ==
                nir_type_float;
   }

   default:
      return false;
   }
}

/* After nir_shader_gather_info */
bool
hk_nir_uses_doubles(const nir_shader *nir)
{
   if (nir->info.bit_sizes_float & 64)
      return true;

   if (!nir->info.uses_wide_subgroup_intrinsics)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (is_double_subgroup_op(instr))
               return true;
         }
      }
   }

   return false;
}

/* The library converts to and from 32 and 64 bits: 8 and 16 bits go through 32,
 * nir_split_conversions rounding a half once
 */
static unsigned
split_conversion(const nir_instr *instr, UNUSED void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];
   unsigned from = nir_src_bit_size(alu->src[0].src);
   unsigned to = alu->def.bit_size;

   bool from_double = from == 64 && nir_alu_type_get_base_type(
                                       info->input_types[0]) == nir_type_float;
   bool to_double = to == 64 && nir_alu_type_get_base_type(info->output_type) ==
                                   nir_type_float;

   return (from_double && (to == 8 || to == 16)) ||
                (to_double && (from == 8 || from == 16))
             ? 32
             : 0;
}

/* A 32-bit float's bits with a denormal made a zero of its sign */
static nir_def *
flush_denormal(nir_builder *b, nir_def *x)
{
   return nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, x, 0x7f800000), 0),
                    nir_iand_imm(b, x, 0x80000000), x);
}

/* What the library's conversions leave out, before they are split: a shader's
 * DenormFlushToZero for its 32-bit floats, and a half rounded towards zero from
 * what 32 bits cannot hold, whose first step is an infinity
 */
static bool
lower_conversion(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   unsigned from = nir_src_bit_size(alu->src[0].src);
   bool flush = nir_is_denorm_flush_to_zero(
      b->shader->info.float_controls_execution_mode, 32);

   if (alu->op == nir_op_f2f32 && from == 64 && flush) {
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *flushed = flush_denormal(b, &alu->def);
      nir_def_rewrite_uses_after(&alu->def, flushed);
      return true;
   }

   if (alu->op == nir_op_f2f64 && from == 32 && flush) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *x = flush_denormal(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_src_rewrite(&alu->src[0].src, x);
      alu->src[0].swizzle[0] = 0;
      return true;
   }

   if (alu->op == nir_op_f2f16_rtz && from == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, x);
      nir_def *magnitude = nir_iand_imm(b, hi, 0x7fffffff);

      /* A finite 65536 or more is 65504, the largest half */
      nir_def *large = nir_iand(b, nir_uge_imm(b, magnitude, 0x40f00000),
                                nir_ult_imm(b, magnitude, 0x7ff00000));
      nir_def *largest = nir_pack_64_2x32_split(
         b, nir_imm_int(b, 0),
         nir_ior_imm(b, nir_iand_imm(b, hi, 0x80000000), 0x40effc00));

      nir_src_rewrite(&alu->src[0].src, nir_bcsel(b, large, largest, x));
      alu->src[0].swizzle[0] = 0;
      return true;
   }

   return false;
}

/* What is made of a division, a square root or a normal number */
static bool
lower_composite(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (nir_src_bit_size(alu->src[0].src) != 64)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;

   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *res;

   switch (alu->op) {
   case nir_op_frcp:
      res = nir_fdiv(b, nir_imm_double(b, 1.0), x);
      break;
   case nir_op_frsq:
      res = nir_fdiv(b, nir_imm_double(b, 1.0), nir_fsqrt(b, x));
      break;
   case nir_op_fmod:
   case nir_op_frem: {
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *q = nir_fdiv(b, x, y);
      q = alu->op == nir_op_fmod ? nir_ffloor(b, q) : nir_ftrunc(b, q);
      res = nir_fsub(b, x, nir_fmul(b, y, q));
      break;
   }
   case nir_op_frexp_sig:
   case nir_op_frexp_exp: {
      /* nir_lower_frexp reads a normal number's fields */
      nir_def *magnitude = nir_iand_imm(b, x, ~BITFIELD64_BIT(63));
      nir_def *denormal =
         nir_iand(b, nir_ine_imm(b, magnitude, 0),
                  nir_ult_imm(b, magnitude, BITFIELD64_BIT(52)));
      x = nir_bcsel(b, denormal, nir_ldexp(b, x, nir_imm_int(b, 54)), x);

      if (alu->op == nir_op_frexp_sig)
         res = nir_frexp_sig(b, x);
      else
         res = nir_isub(
            b, nir_frexp_exp(b, x),
            nir_bcsel(b, denormal, nir_imm_int(b, 54), nir_imm_int(b, 0)));
      break;
   }
   default:
      return false;
   }

   nir_def_replace(&alu->def, res);
   return true;
}

/* A subgroup's reduction or scan of doubles as one loop over its steps, with
 * the operation in it once. nir_lower_subgroups has each of the five steps
 * inline, once for a full subgroup and once for a partial one: ten additions of
 * some 540 instructions for a component, which made one of dEQP's ray tracing
 * pipelines minutes of compile. Its way for a partial subgroup (build_scan_
 * reduce) is right for a full one, and the steps are as many. A vector's
 * components take turns in a loop of their own.
 */
static nir_def *
op_by_component(nir_builder *b, nir_op op, nir_def *x, nir_def *y)
{
   const unsigned nr = x->num_components;
   if (nr == 1)
      return nir_build_alu2(b, op, x, y);

   const struct glsl_type *type = glsl_vector_type(GLSL_TYPE_DOUBLE, nr);
   nir_variable *lhs = nir_local_variable_create(b->impl, type, "scan_lhs");
   nir_variable *rhs = nir_local_variable_create(b->impl, type, "scan_rhs");
   nir_variable *comp =
      nir_local_variable_create(b->impl, glsl_uint_type(), "scan_comp");

   nir_store_var(b, lhs, x, nir_component_mask(nr));
   nir_store_var(b, rhs, y, nir_component_mask(nr));
   nir_store_var(b, comp, nir_imm_int(b, 0), 1);

   /* Each turn takes the first component and puts its result last: after as
    * many turns as components each is back in its place
    */
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *i = nir_load_var(b, comp);
      nir_break_if(b, nir_uge_imm(b, i, nr));

      nir_def *l = nir_load_var(b, lhs), *r = nir_load_var(b, rhs);
      nir_def *next[NIR_MAX_VEC_COMPONENTS], *other[NIR_MAX_VEC_COMPONENTS];

      for (unsigned c = 0; c < nr; ++c) {
         next[c] = nir_channel(b, l, (c + 1) % nr);
         other[c] = nir_channel(b, r, (c + 1) % nr);
      }

      next[nr - 1] =
         nir_build_alu2(b, op, nir_channel(b, l, 0), nir_channel(b, r, 0));

      nir_store_var(b, lhs, nir_vec(b, next, nr), nir_component_mask(nr));
      nir_store_var(b, rhs, nir_vec(b, other, nr), nir_component_mask(nr));
      nir_store_var(b, comp, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, lhs);
}

static bool
lower_subgroup_scan(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (!is_double_subgroup_op(&intr->instr) ||
       intr->intrinsic == nir_intrinsic_vote_feq)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   const nir_op op = nir_intrinsic_reduction_op(intr);
   const unsigned nr = intr->def.num_components;
   unsigned cluster = nir_intrinsic_has_cluster_size(intr)
                         ? nir_intrinsic_cluster_size(intr)
                         : 0;
   if (cluster == 0 || cluster > 32)
      cluster = 32;

   if (cluster == 1) {
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   }

   nir_def *idx = nir_load_subgroup_invocation(b);
   nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   if (cluster < 32) {
      mask = nir_iand(b, mask,
                      nir_ishl(b, nir_imm_int(b, BITFIELD_MASK(cluster)),
                               nir_iand_imm(b, idx, ~(cluster - 1))));
   }

   nir_def *lower = nir_iand(b, mask, nir_load_subgroup_lt_mask(b, 1, 32));

   nir_function_impl *impl = b->impl;
   nir_variable *value =
      nir_local_variable_create(impl, glsl_vector_type(GLSL_TYPE_DOUBLE, nr),
                                "scan_value");
   nir_variable *left =
      nir_local_variable_create(impl, glsl_uint_type(), "scan_left");
   nir_variable *step =
      nir_local_variable_create(impl, glsl_uint_type(), "scan_step");

   nir_store_var(b, value, intr->src[0].ssa, nir_component_mask(nr));
   nir_store_var(b, left, lower, 1);
   nir_store_var(b, step, nir_imm_int(b, 0), 1);

   /* Each lane takes every step: others read its value and what it has left */
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *i = nir_load_var(b, step);
      nir_break_if(b, nir_uge_imm(b, i, util_logbase2(cluster)));

      nir_def *own = nir_load_var(b, value);
      nir_def *remaining = nir_load_var(b, left);

      nir_def *has_buddy = nir_ine_imm(b, remaining, 0);
      nir_def *buddy = nir_ufind_msb(b, remaining);
      nir_def *sum = op_by_component(b, op, own, nir_shuffle(b, own, buddy));

      nir_store_var(b, value, nir_bcsel(b, has_buddy, sum, own),
                    nir_component_mask(nr));
      nir_store_var(b, left,
                    nir_bcsel(b, has_buddy, nir_shuffle(b, remaining, buddy),
                              nir_imm_int(b, 0)),
                    1);
      nir_store_var(b, step, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   nir_def *res = nir_load_var(b, value);

   if (intr->intrinsic == nir_intrinsic_reduce) {
      /* The cluster's last lane has it all */
      res = nir_shuffle(b, res, nir_ufind_msb(b, mask));
   } else if (intr->intrinsic == nir_intrinsic_exclusive_scan) {
      nir_const_value c = nir_alu_binop_identity(op, 64);
      nir_def *identity = nir_replicate(b, nir_build_imm(b, 1, 64, &c), nr);

      res = nir_bcsel(b, nir_ine_imm(b, lower, 0),
                      nir_shuffle(b, res, nir_ufind_msb(b, lower)),
                      identity);
   }

   nir_def_replace(&intr->def, res);
   return true;
}

static bool
is_library_op(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->def.bit_size == 64 &&
          (alu->op == nir_op_fdiv || alu->op == nir_op_fsqrt ||
           alu->op == nir_op_ldexp);
}

static nir_def *
lower_library_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const char *name = alu->op == nir_op_fdiv    ? "__fdiv64(u641;u641;"
                      : alu->op == nir_op_ldexp ? "__fldexp64(u641;i1;"
                                                : "__fsqrt64(u641;";

   nir_function *func = nir_shader_get_function_for_name(data, name);
   return nir_lower_softfloat_func(b, alu, func, glsl_uint64_t_type());
}

/* Exact, by the library, and before nir_opt_algebraic has a say: NIR's own are
 * Newton steps on the library's additions and multiplications, ten times the
 * instructions, a ULP away and without denormals, and an ldexp that rounds twice
 */
static bool
lower_library_ops(nir_shader *nir, const nir_shader *library)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      if (nir_function_impl_lower_instructions(
             impl, is_library_op, lower_library_op, (void *)library)) {
         /* As nir_lower_doubles does after the functions it inlines */
         nir_index_ssa_defs(impl);
         nir_progress(true, impl, nir_metadata_none);
         nir_opt_deref_impl(impl);
         progress = true;
      }
   }

   return progress;
}

void
hk_nir_lower_doubles(struct hk_physical_device *pdev, nir_shader *nir)
{
   /* What takes doubles as one operation and becomes several, first */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_subgroup_scan,
            nir_metadata_none, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, agx_nir_lower_subgroups, false);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_flrp, 64, false);

   /* It lowers a shader once: the 16- and 32-bit ones are agx_preprocess_nir's */
   nir->info.flrp_lowered = false;

   const nir_shader *library = get_library(pdev);

   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_composite,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, lower_library_ops, library);

   /* Each operation saved is a hundred instructions */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   /* Last: nir_opt_algebraic merges the two halves of a conversion again */
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_conversion,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_split_conversions,
            &(const nir_split_conversions_options){
               .callback = split_conversion,
            });
   NIR_PASS(_, nir, nir_lower_doubles, library,
            nir->options->lower_doubles_options);

   /* The library's variables: the casts its inlining leaves, dead, would keep
    * them from SSA
    */
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}
