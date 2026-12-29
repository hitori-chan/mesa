/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <functional>
#include <map>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_constant_expressions.h"

#include <gtest/gtest.h>

/* A shader run for one invocation: ALU, ifs, loops and phis, its inputs
 * unit_test_uniform_input (shared, shifted right by the base) and
 * unit_test_divergent_input (own), its results unit_test_output. What the
 * preamble keeps (load_preamble) is as a shared input, the invocation's place
 * some function of its own. The ray unit does nothing. A
 * load_constant_agx and a txf read, and a store_agx writes, eight words; a
 * load_global reads some function of its address, zero from 256 to 324 GiB. A
 * store_global and an atomic there are results, their address and value, but
 * for those from 448 GiB on, which go nowhere; no load sees them. A
 * texture's handle and a derivative are some function of what they read. Of
 * another invocation, each read in turn has this one's own value where the
 * next bit of turns is set, else a different one. More passes than most_passes,
 * all loops together, are endless; without a limit that fails the test. With
 * folds, a rounding that the backend leaves out where a value has one reader
 * (agx_folds_when_alone) gives other bits. An undefined value is all ones: any
 * value, and one that shows, a NaN of any size. */
class NirRun {
 public:
   typedef std::vector<nir_const_value> value;

   /* What a test runs itself, asked first: an intrinsic with its sources'
    * values, and its result's to fill; false for one it leaves to this */
   typedef std::function<bool(nir_intrinsic_instr *, const std::vector<value> &,
                              value &)>
      hook;

   struct result {
      std::vector<uint32_t> outputs;
      unsigned passes = 0, cold = 0, alu = 0, reads = 0;
      bool endless = false;
   };

   static result run(nir_function_impl *impl, uint32_t shared, uint32_t own,
                     uint32_t turns = ~0, unsigned most_passes = 0,
                     bool folds = false, hook other = nullptr)
   {
      run_state s;
      s.other = other;
      s.folds = folds;
      s.most_passes = most_passes;
      s.turns = turns;
      s.shared = shared;
      s.own = own;
      run_list(&impl->body, s);
      return s.r;
   }

 private:
   struct run_state {
      std::map<nir_def *, value> v;
      nir_block *prev = NULL;
      uint32_t shared, own, turns;
      unsigned nr_turns = 0, most_passes;
      uint32_t memory[8] = {3, 1, 4, 1, 5, 9, 2, 6};
      bool folds;
      hook other;
      result r;
   };

   static bool run_hook(nir_intrinsic_instr *intr, run_state &s)
   {
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      std::vector<value> src;
      value dst;

      if (!s.other)
         return false;

      for (unsigned i = 0; i < info->num_srcs; ++i)
         src.push_back(s.v.at(intr->src[i].ssa));

      if (!s.other(intr, src, dst))
         return false;

      if (info->has_dest)
         s.v[&intr->def] = dst;

      return true;
   }

   static bool run_list(struct exec_list *list, run_state &s)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_block) {
            if (!run_block(nir_cf_node_as_block(node), s))
               return false;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool c = s.v.at(nif->condition.ssa)[0].b;

            if (!run_list(c ? &nif->then_list : &nif->else_list, s))
               return false;
         } else {
            nir_loop *l = nir_cf_node_as_loop(node);

            do {
               s.r.endless =
                  ++s.r.passes > (s.most_passes ? s.most_passes : 20000);
               s.r.cold += l->cold;
            } while (!s.r.endless && run_list(&l->body, s));

            if (s.r.endless) {
               if (!s.most_passes)
                  ADD_FAILURE() << "the loop does not end";
               return false;
            }
         }
      }

      return true;
   }

   static bool run_block(nir_block *block, run_state &s)
   {
      std::map<nir_def *, value> phis;
      nir_foreach_phi(phi, block)
         phis[&phi->def] =
            s.v.at(nir_phi_get_src_from_block(phi, s.prev)->src.ssa);
      for (auto &p : phis)
         s.v[p.first] = p.second;

      s.prev = block;

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;

         case nir_instr_type_jump:
            EXPECT_EQ(nir_instr_as_jump(instr)->type, nir_jump_break);
            return false;

         case nir_instr_type_load_const: {
            nir_load_const_instr *c = nir_instr_as_load_const(instr);
            s.v[&c->def] = value(c->value, c->value + c->def.num_components);
            break;
         }

         case nir_instr_type_undef:
            s.v[nir_instr_def(instr)] =
               value(NIR_MAX_VEC_COMPONENTS, nir_const_value_for_int(-1, 64));
            break;

         case nir_instr_type_alu:
            ++s.r.alu;
            run_alu(nir_instr_as_alu(instr), s.v);
            if (s.folds && folded(nir_instr_as_alu(instr)))
               s.v[nir_instr_def(instr)][0].u16 ^= 1;
            break;

         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            nir_def *at = nir_get_tex_src(tex, nir_tex_src_coord);
            uint32_t x = s.v.at(at)[0].u32, y = s.v.at(at)[1].u32;
            nir_def *handle = nir_get_tex_src(tex, nir_tex_src_texture_handle);

            if (handle)
               y ^= s.v.at(handle)[0].u32;

            s.v[&tex->def].clear();
            for (unsigned c = 0; c < tex->def.num_components; ++c)
               s.v[&tex->def].push_back(nir_const_value_for_uint(
                  s.memory[(x + c) % 8] * 31 + y, 32));
            ++s.r.reads;
            break;
         }

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (run_hook(intr, s)) {
               /* The test's own */
            } else if (intr->intrinsic == nir_intrinsic_unit_test_output) {
               s.r.outputs.push_back(s.v.at(intr->src[0].ssa)[0].u32);
            } else if (intr->intrinsic ==
                          nir_intrinsic_unit_test_uniform_input ||
                       intr->intrinsic == nir_intrinsic_load_preamble) {
               s.v[&intr->def] =
                  value(1, nir_const_value_for_uint(
                              s.shared >> nir_intrinsic_base(intr), 32));
            } else if (intr->intrinsic ==
                       nir_intrinsic_unit_test_divergent_input) {
               s.v[&intr->def] = value(1, nir_const_value_for_uint(s.own, 32));
            } else if (intr->intrinsic == nir_intrinsic_load_global ||
                       intr->intrinsic == nir_intrinsic_load_global_constant) {
               uint64_t at = s.v.at(intr->src[0].ssa)[0].u64;
               bool hole = at >> 32 >= 0x40 && at >> 32 < 0x51;
               s.v[&intr->def].clear();
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  s.v[&intr->def].push_back(nir_const_value_for_uint(
                     hole ? 0 : (((at + 4 * c) * 0x9e3779b97f4a7c15ull) >> 32) | 1,
                     32));
               ++s.r.reads;
            } else if (intr->intrinsic == nir_intrinsic_store_global ||
                       intr->intrinsic == nir_intrinsic_global_atomic) {
               bool store = intr->intrinsic == nir_intrinsic_store_global;
               uint64_t at = s.v.at(intr->src[store].ssa)[0].u64;

               if (at >> 32 < 0x70) {
                  s.r.outputs.push_back(at);
                  s.r.outputs.push_back(at >> 32);
                  s.r.outputs.push_back(s.v.at(intr->src[!store].ssa)[0].u32);
               }

               if (!store)
                  s.v[&intr->def] = value(
                     1, nir_const_value_for_uint(
                           (at * 0x9e3779b97f4a7c15ull) >> 32, 32));
            } else if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               uint32_t x = s.v.at(intr->src[1].ssa)[0].u32;
               s.v[&intr->def] =
                  value(1, nir_const_value_for_uint(s.memory[x % 8], 32));
               ++s.r.reads;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_load) {
               nir_def *at = intr->src[1].ssa;
               uint32_t x = s.v.at(at)[0].u32, y = s.v.at(at)[1].u32;

               y ^= s.v.at(intr->src[0].ssa)[0].u32;
               s.v[&intr->def].clear();
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  s.v[&intr->def].push_back(nir_const_value_for_uint(
                     s.memory[(x + c) % 8] * 31 + y, 32));
               ++s.r.reads;
            } else if (intr->intrinsic ==
                       nir_intrinsic_bindless_image_base_agx) {
               uint64_t base = s.v.at(intr->src[1].ssa)[0].u64;
               s.v[&intr->def] = value(
                  1,
                  nir_const_value_for_uint(s.v.at(intr->src[0].ssa)[0].u32 * 5 +
                                              (uint32_t)(base ^ (base >> 32)),
                                           32));
            } else if (intr->intrinsic == nir_intrinsic_ddx_coarse ||
                       intr->intrinsic == nir_intrinsic_ddy_coarse) {
               bool y = intr->intrinsic == nir_intrinsic_ddy_coarse;
               s.v[&intr->def] = value(
                  1,
                  nir_const_value_for_uint(
                     (s.v.at(intr->src[0].ssa)[0].u32 >> y) * 0x9e3779b1, 32));
            } else if (intr->intrinsic == nir_intrinsic_store_agx) {
               uint32_t x = s.v.at(intr->src[2].ssa)[0].u32;
               s.memory[x % 8] = s.v.at(intr->src[0].ssa)[0].u32;
            } else if (intr->intrinsic == nir_intrinsic_read_invocation ||
                       intr->intrinsic ==
                          nir_intrinsic_read_first_invocation) {
               s.v[&intr->def] = s.v.at(intr->src[0].ssa);
               if (!(s.turns >> (s.nr_turns++ % 32) & 1))
                  s.v[&intr->def][0].u32 ^= 0x155;
            } else if (intr->intrinsic == nir_intrinsic_first_invocation) {
               s.v[&intr->def] = value(1, nir_const_value_for_uint(0, 32));
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_global_invocation_id) {
               s.v[&intr->def].clear();
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  s.v[&intr->def].push_back(
                     nir_const_value_for_uint(s.own * 3 + c, 32));
            } else if (intr->intrinsic != nir_intrinsic_barrier &&
                       intr->intrinsic != nir_intrinsic_intersect_ray_agx &&
                       intr->intrinsic != nir_intrinsic_continue_ray_agx) {
               ADD_FAILURE() << "an intrinsic the test does not run";
            }
            break;
         }

         default:
            ADD_FAILURE() << "an instruction the test does not run";
         }
      }

      return true;
   }

   /* What makes the value that alu alone reads, through others of one operation
    * that nothing else reads */
   static nir_instr *alone(nir_alu_instr *alu, unsigned s, nir_op through)
   {
      nir_def *def = alu->src[s].src.ssa;

      while (list_is_singular(&def->uses)) {
         nir_alu_instr *from = nir_def_as_alu_or_null(def);
         if (!from || from->op != through)
            return nir_def_instr(def);
         def = from->src[0].src.ssa;
      }

      return NULL;
   }

   static bool is_float(nir_instr *instr)
   {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         return op == nir_intrinsic_ddx_coarse ||
                op == nir_intrinsic_ddy_coarse;
      }

      return instr->type == nir_instr_type_alu &&
             nir_alu_type_get_base_type(
                nir_op_infos[nir_instr_as_alu(instr)->op].output_type) ==
                nir_type_float;
   }

   static bool folded(nir_alu_instr *alu)
   {
      if (alu->op == nir_op_f2f16) {
         nir_instr *from = alone(alu, 0, nir_op_fsat);
         return from && is_float(from);
      }

      for (unsigned s = 0; alu->op == nir_op_fadd && s < 2; ++s) {
         nir_instr *from = alone(alu, s, nir_op_fneg);
         if (from && from->type == nir_instr_type_alu &&
             nir_instr_as_alu(from)->op == nir_op_fsqrt)
            return true;
      }

      return false;
   }

   static void run_alu(nir_alu_instr *alu, std::map<nir_def *, value> &v)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bits =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

      for (unsigned s = 0; s < info->num_inputs; ++s) {
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, s); ++c)
            src[s][c] = v.at(alu->src[s].src.ssa)[alu->src[s].swizzle[c]];

         srcs[s] = src[s];
         if (!nir_alu_type_get_type_size(info->input_types[s]))
            bits = nir_src_bit_size(alu->src[s].src);
      }

      value dst(NIR_MAX_VEC_COMPONENTS);
      nir_eval_const_opcode(alu->op, dst.data(), NULL, alu->def.num_components,
                            bits, srcs, 0);
      v[&alu->def] = dst;
   }
};
