/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A motion search keeps its window in threadgroup memory and compares each word
 * of it at many places, and every time the word is split into its even and its
 * odd bytes (agx_nir_lower_sad): a shift, which G15 issues once a cycle a core,
 * and two masks. So they are kept split: an array of words all of whose reads
 * want nothing else becomes one of pairs, split as they are written.
 *
 * A read moves twice the bytes, which costs less than the split, and the
 * memory grows, which may cost threads: the caller says how much there is.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "agx_nir.h"

#define EVEN_BYTES 0x00ff00ff

/* A variable's reads and writes, each as often as its loops are known to turn,
 * and whether the variable may be and is split */
struct words {
   uint64_t reads, writes;
   bool known, split;
};

static struct words *
words_of(struct hash_table *vars, nir_deref_instr *deref)
{
   struct hash_entry *entry =
      _mesa_hash_table_search(vars, nir_deref_instr_get_variable(deref));

   return entry ? entry->data : NULL;
}

static bool
is_shared(nir_deref_instr *deref)
{
   return nir_deref_mode_may_be(deref, nir_var_mem_shared);
}

/* The operation with the constant that alone reads a 32-bit value here */
static nir_alu_instr *
reads_with(nir_src *use, nir_op op, uint32_t constant)
{
   if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
   if (alu->op != op || alu->def.num_components != 1)
      return NULL;

   for (unsigned i = 0; i < 2; ++i) {
      if (&alu->src[i].src == use) {
         nir_scalar other =
            nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1 - i);

         return (i == 0 || op == nir_op_iand) && nir_scalar_is_const(other) &&
                      nir_scalar_as_uint(other) == constant
                   ? alu
                   : NULL;
      }
   }

   return NULL;
}

/* Whether a word is read for its even bytes or for its odd ones, apart */
static bool
is_read_split(nir_def *word)
{
   nir_foreach_use_including_if(use, word) {
      if (reads_with(use, nir_op_iand, EVEN_BYTES))
         continue;

      nir_alu_instr *odd = reads_with(use, nir_op_ushr, 8);
      if (!odd)
         return false;

      nir_foreach_use_including_if(odd_use, &odd->def) {
         if (!reads_with(odd_use, nir_op_iand, EVEN_BYTES))
            return false;
      }
   }

   return true;
}

/* How often a block runs, as far as its loops' passes are known */
static uint64_t
passes_of(nir_block *block)
{
   uint64_t passes = 1;

   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         if (loop->info && loop->info->exact_trip_count_known)
            passes *= loop->info->max_trip_count + 1;
      }
   }

   return MIN2(passes, UINT16_MAX);
}

static void
look_at_deref(struct hash_table *vars, nir_deref_instr *deref)
{
   struct words *words = words_of(vars, deref);
   if (!words)
      return;

   if (deref->deref_type != nir_deref_type_var &&
       deref->deref_type != nir_deref_type_array)
      words->known = false;

   nir_foreach_use_including_if(use, &deref->def) {
      nir_instr *user = nir_src_is_if(use) ? NULL : nir_src_use_instr(use);

      if (user && user->type == nir_instr_type_deref &&
          &nir_instr_as_deref(user)->parent == use)
         continue;

      if (user && user->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
         bool load = intr->intrinsic == nir_intrinsic_load_deref;
         bool store = intr->intrinsic == nir_intrinsic_store_deref &&
                      use == &intr->src[0];

         if ((load || store) &&
             !(nir_intrinsic_access(intr) & ACCESS_VOLATILE) &&
             (store || is_read_split(&intr->def))) {
            *(load ? &words->reads : &words->writes) += passes_of(user->block);
            continue;
         }
      }

      words->known = false;
   }
}

static bool
is_words(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   return type == glsl_uint_type() || type == glsl_int_type();
}

static const struct glsl_type *
pairs_of(const struct glsl_type *type)
{
   if (glsl_type_is_array(type)) {
      return glsl_array_type(pairs_of(glsl_get_array_element(type)),
                             glsl_get_length(type), 0);
   }

   return glsl_vector_type(glsl_get_base_type(type), 2);
}

static nir_def *
split(nir_builder *b, nir_def *word)
{
   return nir_vec2(b, nir_iand_imm(b, word, EVEN_BYTES),
                   nir_iand_imm(b, nir_ushr_imm(b, word, 8), EVEN_BYTES));
}

/* The word as its pair. What read its bytes before is left to nir_opt_dce. */
static void
split_load(nir_builder *b, nir_intrinsic_instr *load)
{
   load->num_components = load->def.num_components = 2;
   nir_def *even = nir_channel(b, &load->def, 0);
   nir_def *odd = nir_channel(b, &load->def, 1);

   nir_foreach_use_safe(use, &load->def) {
      nir_alu_instr *mask = reads_with(use, nir_op_iand, EVEN_BYTES);
      if (mask) {
         nir_def_rewrite_uses(&mask->def, even);
         continue;
      }

      nir_alu_instr *shift = reads_with(use, nir_op_ushr, 8);
      if (shift) {
         nir_foreach_use_safe(odd_use, &shift->def) {
            mask = reads_with(odd_use, nir_op_iand, EVEN_BYTES);
            nir_def_rewrite_uses(&mask->def, odd);
         }
      }
   }
}

static bool
split_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct hash_table *vars = data;

   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      struct words *words = is_shared(deref) ? words_of(vars, deref) : NULL;

      if (!words || !words->split)
         return false;

      deref->type =
         deref->deref_type == nir_deref_type_var
            ? deref->var->type
            : glsl_get_array_element(nir_deref_instr_parent(deref)->type);
      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_deref &&
       intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   struct words *words = is_shared(deref) ? words_of(vars, deref) : NULL;
   if (!words || !words->split)
      return false;

   if (intr->intrinsic == nir_intrinsic_load_deref) {
      b->cursor = nir_after_instr(instr);
      split_load(b, intr);
   } else {
      b->cursor = nir_before_instr(instr);
      nir_store_deref(b, deref, split(b, intr->src[1].ssa), 0x3);
      nir_instr_remove(instr);
   }

   return true;
}

/* After agx_nir_lower_sad and nir_opt_dce. max_size: how much threadgroup
 * memory the shader may use, in bytes. */
bool
agx_nir_split_shared_bytes(nir_shader *s, unsigned max_size)
{
   struct hash_table *vars = _mesa_pointer_hash_table_create(NULL);
   unsigned size = 0;
   bool any = false, known = !s->info.shared_memory_explicit_layout;

   nir_foreach_variable_with_modes(var, s, nir_var_mem_shared) {
      size += glsl_count_dword_slots(var->type, true) * 4;

      if (is_words(var->type)) {
         struct words *words = rzalloc(vars, struct words);
         words->known = true;
         _mesa_hash_table_insert(vars, var, words);
      }
   }

   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_loop_analysis,
                           (nir_variable_mode)0, (int)false);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref ||
                !is_shared(nir_instr_as_deref(instr)))
               continue;

            /* What a pointer of no known variable reaches may be any */
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            known &= nir_deref_instr_get_variable(deref) != NULL;
            look_at_deref(vars, deref);
         }
      }
   }

   nir_foreach_variable_with_modes(var, s, nir_var_mem_shared) {
      struct hash_entry *entry = _mesa_hash_table_search(vars, var);
      struct words *words = entry ? entry->data : NULL;
      unsigned more = glsl_count_dword_slots(var->type, true) * 4;

      /* A write's split costs about what two reads save */
      if (known && words && words->known && words->reads &&
          words->reads >= 2 * words->writes && size + more <= max_size) {
         size += more;
         var->type = pairs_of(var->type);
         words->split = any = true;
      }
   }

   if (any) {
      nir_shader_instructions_pass(s, split_instr, nir_metadata_control_flow,
                                   vars);
   }

   ralloc_free(vars);
   return any;
}
