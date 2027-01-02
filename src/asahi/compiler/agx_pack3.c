/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * The G15 (AGX3) instruction packer: AGX IR after register allocation to
 * AGX3 machine code, through the encoder tables gen-pack.py generates from
 * AGX3.xml (agx3_pack.h).
 *
 * Each instruction starts from a template: an encoding Apple's compiler
 * emitted (the applegpu-checked corpus, or the lab's running shader). Its
 * unpacked operands carry every field the IR does not model (the q flags,
 * the "expect" bits, the t/v consistency bits) at the values Apple uses.
 * The packer then overwrites the operands the IR does model. An operand
 * value is built from its encoding's first case (the disassembler's order)
 * whose register class matches and which offers the flags to set.
 */

#include <setjmp.h>
#include "util/bitscan.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "c11/threads.h"
#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_debug.h"

/* agx3_kind_names' order */
enum a3_kind {
   A3_STACK,
   A3_CR,
   A3_UNIFORM,
   A3_REG,
   A3_IMM,
   A3_FIMM,
   A3_TS,
   A3_SS,
   A3_CF,
};

enum a3_mod {
   A3_BFLOAT,
   A3_CACHE,
   A3_SX,
   A3_ABS,
   A3_NEG,
   A3_SAT,
   A3_LU,
};

#define A3_MAX_OPS 32

/* What packing one IR instruction emitted: how many instructions, and where a
 * load or a texture read is among them (read_n before it, at the offset read)
 */
struct a3_emitted {
   unsigned n;
   unsigned read, read_n;
   bool reads;
};

struct a3 {
   const agx_instr *I;
   const struct agx3_pack_spec *spec;
   unsigned length;
   uint64_t ops[A3_MAX_OPS];
   uint64_t tmpl[A3_MAX_OPS];

   /* The values set, checked against the packed instruction */
   uint64_t want[A3_MAX_OPS];
   uint32_t set;

   /* The shader's scratch in bytes: the thread-private stack below it */
   unsigned scratch_B;

   /* The register-cache hints the operands may carry (A3_CACHE, A3_LU), and
    * what it emitted */
   uint32_t hints;
   struct a3_emitted *emitted;

   /* While a shorter form is tried, a3_fail returns here */
   jmp_buf *trial;
};

static unsigned
a3_hex(char c)
{
   return c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10;
}

/* The templates' operands, each unpacked once a process: a form tried began with
 * some hundreds of instructions of it. The templates are string constants, so
 * the address names one; an instruction has a few at most. */
struct a3_template {
   const char *tmpl;
   const struct a3_template *next;
   unsigned length;
   uint64_t ops[A3_MAX_OPS];
};

static const struct a3_template *a3_templates[AGX3_NUM_INSTRS];

static void
a3_unpack_template(struct a3_template *t, enum agx3_instr instr,
                   const char *tmpl)
{
   const struct agx3_pack_spec *spec = agx3_spec(instr);
   uint8_t in[AGX3_MAX_BYTES] = {0};
   unsigned n = strlen(tmpl) / 2;

   assert(n <= AGX3_MAX_BYTES);
   assert(spec->nops <= A3_MAX_OPS);
   for (unsigned i = 0; i < n; i++)
      in[i] = (a3_hex(tmpl[2 * i]) << 4) | a3_hex(tmpl[2 * i + 1]);

   t->tmpl = tmpl;
   t->length = n;
   memset(t->ops, 0, sizeof(t->ops));
   agx3_unpack(in, spec, n, t->ops);
}

static void
a3_begin(struct a3 *a, const agx_instr *I, enum agx3_instr instr,
         const char *tmpl)
{
   /* Not on the heap, which the driver's unload would lose, nor freed at its
    * end, when another thread may still compile. With none left a template is
    * unpacked at each use. */
   static struct a3_template pool[256];
   static unsigned pooled;

   const struct a3_template *first = p_atomic_read(&a3_templates[instr]);
   const struct a3_template *t = first;
   struct a3_template once;

   while (t && t->tmpl != tmpl)
      t = t->next;

   if (!t) {
      unsigned i = p_atomic_read(&pooled) < ARRAY_SIZE(pool)
                      ? p_atomic_fetch_add(&pooled, 1)
                      : ARRAY_SIZE(pool);
      struct a3_template *new = i < ARRAY_SIZE(pool) ? &pool[i] : &once;

      a3_unpack_template(new, instr, tmpl);
      t = new;

      /* Two threads may each add it: the same values, and one is found first */
      while (new != &once) {
         new->next = first;
         const struct a3_template *old =
            p_atomic_cmpxchg(&a3_templates[instr], first, new);
         if (old == first)
            break;
         first = old;
      }
   }

   a->I = I;
   a->spec = agx3_spec(instr);
   a->length = t->length;
   a->set = 0;
   memcpy(a->ops, t->ops, sizeof(a->ops));
   memcpy(a->tmpl, t->ops, sizeof(a->tmpl));
}

/* Set an operand, clearing the bits other operands (display modifiers that
 * alias it) hold in the same instruction bits, so a template's value
 * cannot leak through the OR in agx3_pack. */
#ifndef NDEBUG
/* The bit-by-bit forms of a3_set's clearing and a3_shared, which the runs must
 * match */
static void
a3_set_clear_bits(const struct agx3_pack_spec *s, uint64_t *ops, unsigned op)
{
   uint64_t own[3] = {0};

   for (unsigned f = s->op_start[op]; f < s->op_start[op + 1]; f++) {
      for (unsigned b = 0; b < s->fields[f].size; b++) {
         unsigned bit = s->fields[f].start + b;
         own[bit / 64] |= BITFIELD64_BIT(bit % 64);
      }
   }

   for (unsigned j = 0; j < s->nops; j++) {
      if (j == op)
         continue;

      for (unsigned f = s->op_start[j]; f < s->op_start[j + 1]; f++) {
         for (unsigned b = 0; b < s->fields[f].size; b++) {
            unsigned bit = s->fields[f].start + b;
            if (own[bit / 64] & BITFIELD64_BIT(bit % 64))
               ops[j] &= ~BITFIELD64_BIT(s->fields[f].vpos + b);
         }
      }
   }
}

static uint64_t
a3_shared_bits(const struct a3 *a, unsigned op, uint64_t *val)
{
   const struct agx3_pack_spec *s = a->spec;
   uint64_t mask = 0;

   *val = 0;
   for (unsigned f = s->op_start[op]; f < s->op_start[op + 1]; f++) {
      const struct agx3_field *fo = &s->fields[f];

      u_foreach_bit(j, a->set) {
         if (j == op)
            continue;

         for (unsigned g = s->op_start[j]; g < s->op_start[j + 1]; g++) {
            const struct agx3_field *fj = &s->fields[g];

            for (unsigned b = 0; b < fo->size; b++) {
               unsigned bit = fo->start + b;
               if (bit < fj->start || bit >= fj->start + fj->size)
                  continue;

               uint64_t vb = BITFIELD64_BIT(fo->vpos + b);
               mask |= vb;
               if ((a->ops[j] >> (fj->vpos + bit - fj->start)) & 1)
                  *val |= vb;
            }
         }
      }
   }

   return mask;
}
#endif

static void
a3_set(struct a3 *a, unsigned op, uint64_t v)
{
   const struct agx3_pack_spec *s = a->spec;

   assert(op < a->spec->nops);
#ifndef NDEBUG
   uint64_t check[A3_MAX_OPS];
   memcpy(check, a->ops, sizeof(check));
   a3_set_clear_bits(a->spec, check, op);
#endif

   for (unsigned i = s->shared_start[op]; i < s->shared_start[op + 1]; i++) {
      const struct agx3_shared *g = &s->shared[i];
      a->ops[g->j] &= ~(BITFIELD64_MASK(g->len) << g->j_vpos);
   }

#ifndef NDEBUG
   for (unsigned j = 0; j < a->spec->nops; j++)
      assert(j == op || check[j] == a->ops[j]);
#endif

   a->ops[op] = v;
   a->want[op] = v;
   a->set |= BITFIELD_BIT(op);
}

static uint32_t
a3_offered(const struct agx3_case *c)
{
   uint32_t m = 0;
   for (unsigned f = c->nkind; f < c->nfields; f++)
      m |= BITFIELD_BIT(c->mod[f]);
   return m;
}

/* The first case of an operand with the kind and size that offers mods;
 * among those, the first that also offers prefer (the integer cases offer
 * sx where the float cases offer neg). */
static const struct agx3_case *
a3_case(const struct a3 *a, unsigned op, enum a3_kind kind, unsigned size,
        uint32_t mods, uint32_t prefer)
{
   const struct agx3_pack_spec *s = a->spec;
   const struct agx3_case *cases = s->cases + s->case_start[op];
   const struct agx3_case *fallback = NULL;

   for (unsigned i = 0; i < s->ncases[op]; i++) {
      const struct agx3_case *c = &cases[i];

      if (!c->nkind || c->kind != kind || (c->skey & AGX3_SKEY_BFLOAT))
         continue;
      if ((c->skey & AGX3_SKEY_SIZE_MASK) != size)
         continue;

      uint32_t offered = a3_offered(c);
      if (mods & ~offered)
         continue;
      if ((offered & prefer) == prefer)
         return c;
      if (!fallback)
         fallback = c;
   }

   return fallback;
}

/* The value bits of operand op that share instruction bits with an operand
 * already set, and those operands' values for them */
static uint64_t
a3_shared(const struct a3 *a, unsigned op, uint64_t *val)
{
   const struct agx3_pack_spec *s = a->spec;
   uint64_t mask = 0;

   *val = 0;
   for (unsigned i = s->shared_start[op]; i < s->shared_start[op + 1]; i++) {
      const struct agx3_shared *g = &s->shared[i];
      if (!(a->set & BITFIELD_BIT(g->j)))
         continue;

      uint64_t m = BITFIELD64_MASK(g->len);
      mask |= m << g->vpos;
      *val |= ((a->ops[g->j] >> g->j_vpos) & m) << g->vpos;
   }

#ifndef NDEBUG
   uint64_t check_val, check_mask = a3_shared_bits(a, op, &check_val);
   assert(check_mask == mask && check_val == *val);
#endif

   return mask;
}

/* The carry bits are outside the disassembler's model, but some of them
 * keep an earlier case from matching (a register destination whose carry
 * bit is clear reads as a cr register), and some are bits another operand
 * owns (cmpsel's selected values carry the destination's size bit). Choose
 * them so that the disassembler's first match is c: the bits operands set
 * earlier hold, then the template's bits if they match, else the smallest
 * subset of the free carry bits that does. */
static uint64_t
a3_fix_carry(const struct a3 *a, unsigned op, const struct agx3_case *c,
             uint64_t v)
{
   const struct agx3_pack_spec *s = a->spec;
   const struct agx3_case *cases = s->cases + s->case_start[op];
   unsigned n = s->ncases[op];
   uint64_t pad = s->op_pad ? s->op_pad[op] : 0;
   uint64_t shared_val, shared = a3_shared(a, op, &shared_val);
   uint64_t fixed = c->carry_mask & shared;
   uint64_t free = c->carry_mask & ~shared;
   uint64_t base = (v & ~c->carry_mask) | (shared_val & fixed);

   /* The disassembler reads the constant bits of the operand too */
   uint64_t t = base | (a->tmpl[op] & free);
   if (agx3_case_match(cases, n, t | pad) == c)
      return t;

   unsigned bits[64], nbits = 0;
   u_foreach_bit64(b, free)
      bits[nbits++] = b;
   assert(nbits <= 12);

   for (unsigned pop = 0; pop <= nbits; pop++) {
      for (unsigned m = 0; m < (1u << nbits); m++) {
         if (util_bitcount(m) != pop)
            continue;

         uint64_t carry = 0;
         u_foreach_bit(i, m)
            carry |= BITFIELD64_BIT(bits[i]);

         if (agx3_case_match(cases, n, base | carry | pad) == c)
            return base | carry;
      }
   }

   return UINT64_MAX;
}

static unsigned
a3_size(enum agx_size size)
{
   return size == AGX_SIZE_16 ? 0 : size == AGX_SIZE_32 ? 1 : 2;
}

/* AGX3_SURVEY=1: count what the packer cannot pack, by message and opcode,
 * print the table at exit and keep going (the instruction is dropped).
 * Shaders compile on several threads at once (hk's queues): each has its own
 * jump buffer, and the table is updated under a lock. */
static thread_local jmp_buf a3_survey_jmp;
static bool a3_survey_on, a3_debug;
static unsigned a3_survey_count[AGX_NUM_OPCODES][8];
static simple_mtx_t a3_survey_lock = SIMPLE_MTX_INITIALIZER;
static const char *a3_survey_what[8];

static void
a3_survey_print(void)
{
   for (unsigned op = 0; op < AGX_NUM_OPCODES; op++) {
      for (unsigned w = 0; w < ARRAY_SIZE(a3_survey_what); w++) {
         if (a3_survey_count[op][w])
            fprintf(stderr, "AGX3 survey: %6u %-24s %s\n",
                    a3_survey_count[op][w], agx_opcodes_info[op].name,
                    a3_survey_what[w]);
      }
   }
}

static void NORETURN
a3_fail(const struct a3 *a, const char *what)
{
   if (a->trial)
      longjmp(*a->trial, 1);

   if (a3_survey_on) {
      simple_mtx_lock(&a3_survey_lock);
      unsigned w = 0;
      while (w < ARRAY_SIZE(a3_survey_what) - 1 && a3_survey_what[w] &&
             strcmp(a3_survey_what[w], what))
         w++;
      a3_survey_what[w] = what;
      a3_survey_count[a->I->op][w]++;
      simple_mtx_unlock(&a3_survey_lock);
      longjmp(a3_survey_jmp, 1);
   }

   fprintf(stderr, "AGX3: %s: ", what);
   agx_print_instr(a->I, stderr);
   UNREACHABLE("AGX3 packing failed");
}

/* Whether the instruction, at its length, holds the value bits of case c's
 * modifiers mods for operand op (some instructions give an operand's bits
 * other uses: fmul_cf's sources have no high register bits) */
static bool
a3_holds(const struct a3 *a, unsigned op, const struct agx3_case *c,
         uint32_t mods)
{
   const struct agx3_pack_spec *s = a->spec;

   for (unsigned k = c->nkind; k < c->nfields; k++) {
      if (!(mods & BITFIELD_BIT(c->mod[k])))
         continue;

      for (unsigned p = c->f[k].start; p < c->f[k].start + c->f[k].size; p++) {
         bool held = false;

         for (unsigned f = s->op_start[op]; f < s->op_start[op + 1]; f++) {
            const struct agx3_field *fl = &s->fields[f];

            held |= p >= fl->vpos && p < fl->vpos + fl->size &&
                    fl->start + (p - fl->vpos) < a->length * 8;
         }

         if (!held)
            return false;
      }
   }

   return true;
}

/* A register or uniform operand. A register takes the cache and last-use
 * hints agx_opt_register_cache gave it where the instruction allows them
 * (a->hints) and its encoding holds them. */
static uint64_t
a3_reg(struct a3 *a, unsigned op, agx_index idx, uint32_t mods, uint32_t prefer,
       unsigned count_field)
{
   enum a3_kind kind;

   if (idx.type == AGX_INDEX_REGISTER)
      kind = A3_REG;
   else if (idx.type == AGX_INDEX_UNIFORM)
      kind = A3_UNIFORM;
   else
      a3_fail(a, "operand is not a register or uniform");

   uint32_t hints = 0;
   if (kind == A3_REG && idx.cache)
      hints |= a->hints & BITFIELD_BIT(A3_CACHE);
   if (kind == A3_REG && idx.discard)
      hints |= a->hints & BITFIELD_BIT(A3_LU);

   const struct agx3_case *c = NULL;
   if (hints) {
      c = a3_case(a, op, kind, a3_size(idx.size), mods | hints, prefer);
      if (c && a3_holds(a, op, c, hints))
         mods |= hints;
      else
         c = NULL;
   }

   if (!c)
      c = a3_case(a, op, kind, a3_size(idx.size), mods, prefer);
   if (!c)
      a3_fail(a, "no case for an operand");

   /* A uniform base's field counts 64-bit words (agx3_reg_dense): it would cut
    * half 66 to 64 and name another address */
   if (c->shift == 2 && (idx.value & 3))
      a3_fail(a, "a uniform base does not start on a 64-bit word");

   struct agx3_reg r = {
      .index = idx.value >> 1,
      .half = idx.value & 1,
      .count_field = count_field,
      .mods = mods,
   };

   uint64_t v = a3_fix_carry(a, op, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select the operand's case");

   return v;
}

/* The destination of an ALU instruction: its register, or the texture
 * coordinate register agx3_assign_crs gave it (g15_cr_dst,
 * AGX_G15_TEXOPS=direct), 32-bit. In the variable-length forms (vdst) the cr
 * case with its s bit, carry bit 15, as a3_mov_cr's and fmul_cf's, whose
 * group is 0 where the form has one. In the fixed ones (fdst: the integer
 * arithmetic, shifts, field extracts, conversions; AGX_G15_TEXOPS=idirect)
 * the cr case's carries 0, 8, 9, 11 and 12 are bit 11 alone, as Apple's
 * asr, bfeil and convert f_to_s32 have them (a3_cr_iproducer): asr cr0,
 * $r9.sx, 4, group 0 is a7115400002412387000 in Cyberpunk 2077's d552892e
 * (its operand 0x800, bit 59 the operand's bit 11) */
static uint64_t a3_kind_value(struct a3 *a, unsigned op, enum a3_kind kind,
                              uint32_t value, uint32_t mods);
static bool a3_cr_iproducer(const agx_instr *J);

static uint64_t
a3_dst(struct a3 *a, unsigned op, const agx_instr *I)
{
   if (I->g15_cr_dst) {
      const struct agx3_case *c = a3_case(a, op, A3_CR, 0, 0, 0);
      uint64_t v = a3_kind_value(a, op, A3_CR, I->g15_cr_dst - 1, 0);

      if (c->carry_mask & BITFIELD64_BIT(15))
         return v | BITFIELD64_BIT(15);

      if ((c->carry_mask & BITFIELD64_BIT(11)) && a3_cr_iproducer(I))
         return (v & ~c->carry_mask) | BITFIELD64_BIT(11);

      a3_fail(a, "no 32-bit cr destination");
   }

   return a3_reg(a, op, I->dest[0], 0, 0, 0);
}

/* An immediate operand of a register encoding: an integer, or for a float
 * operand the 8-bit float immediate (the case's first of the kind, falling
 * back to the other kind for operands that have only one) */
static uint64_t
a3_imm(struct a3 *a, unsigned op, uint32_t value, bool fl)
{
   const struct agx3_case *c = a3_case(a, op, fl ? A3_FIMM : A3_IMM, 0, 0, 0);
   uint64_t modvals[AGX3_MAX_CASE_FIELDS] = {0};

   if (!c)
      c = a3_case(a, op, fl ? A3_IMM : A3_FIMM, 0, 0, 0);
   if (!c)
      a3_fail(a, "no immediate case");

   unsigned bits = 0;
   for (unsigned f = 0; f < c->nkind; f++)
      bits += c->f[f].size;
   if (value >> bits)
      a3_fail(a, "immediate out of range");

   uint64_t v = a3_fix_carry(a, op, c, agx3_case_value(c, value, modvals, 0));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select the immediate's case");

   return v;
}

/* An operand of a kind without registers (a coordinate register, a
 * coefficient register): value is the number the disassembler shows,
 * mods the flags to set */
static uint64_t
a3_kind_value(struct a3 *a, unsigned op, enum a3_kind kind, uint32_t value,
              uint32_t mods)
{
   const struct agx3_case *c = a3_case(a, op, kind, 0, mods, 0);
   uint64_t modvals[AGX3_MAX_CASE_FIELDS] = {0};

   if (!c)
      a3_fail(a, "no case for an operand");

   unsigned bits = 0;
   for (unsigned f = 0; f < c->nkind; f++)
      bits += c->f[f].size;
   if (value >> bits)
      a3_fail(a, "operand out of range");

   for (unsigned f = c->nkind; f < c->nfields; f++)
      modvals[f - c->nkind] = (mods >> c->mod[f]) & 1;

   uint64_t v = a3_fix_carry(a, op, c, agx3_case_value(c, value, modvals, 0));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select the operand's case");

   return v;
}

/* A 32-bit stack register, stN (N in 32-bit units; Apple numbers them in
 * 16-bit units) */
static uint64_t
a3_stack(struct a3 *a, unsigned op, unsigned index, uint32_t mods)
{
   const struct agx3_case *c =
      a3_case(a, op, A3_STACK, a3_size(AGX_SIZE_32), mods, 0);
   if (!c)
      a3_fail(a, "no case for a stack register");

   struct agx3_reg r = {.index = index, .mods = mods};
   uint64_t v = a3_fix_carry(a, op, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select the operand's case");

   return v;
}

/* A stack register as a 32-bit word (st word) or a 16-bit half of one (half
 * 0 the low): the 16-bit forms number halves, the 32-bit ones words */
static uint64_t
a3_stack_sized(struct a3 *a, unsigned op, unsigned word, unsigned half,
               enum agx_size size)
{
   const struct agx3_case *c = a3_case(a, op, A3_STACK, a3_size(size), 0, 0);
   if (!c)
      a3_fail(a, "no case for a stack register");

   struct agx3_reg r = {.index = word, .half = half};
   uint64_t v = a3_fix_carry(a, op, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select the operand's case");

   return v;
}

/* A source of an ALU instruction: a register, a uniform or an 8-bit
 * immediate. Float sources carry abs and neg; integer sources pick the
 * integer cases (which offer sx). */
static uint64_t
a3_src(struct a3 *a, unsigned op, agx_index idx, bool integer)
{
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return a3_imm(a, op, idx.value, !integer);

   uint32_t mods = 0;
   if (idx.abs && !integer)
      mods |= BITFIELD_BIT(A3_ABS);
   if (idx.neg)
      mods |= BITFIELD_BIT(A3_NEG);

   return a3_reg(a, op, idx, mods, BITFIELD_BIT(integer ? A3_SX : A3_NEG), 0);
}

/* An extended integer source (iadd, imad, a memory index): the IR's abs is
 * G13's zero extension, so a source narrower than 64 bits without it is
 * sign-extended (sx) */
static uint64_t
a3_ext_src(struct a3 *a, unsigned op, agx_index idx)
{
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return a3_imm(a, op, idx.value, false);

   bool sx = !idx.abs && idx.size != AGX_SIZE_64;
   return a3_reg(a, op, idx, sx ? BITFIELD_BIT(A3_SX) : 0, BITFIELD_BIT(A3_SX),
                 0);
}

/* A compared value: G15 extends a 16-bit register before it compares, and
 * without sx it zero-extends, so a signed compare of 16-bit values needs sx
 * (the 16-bit clamp of a signed integer render target turned every value into
 * -128; cmpsel verified, cmp and the ballots by analogy). Immediates are small
 * and positive. */
static uint64_t
a3_cmp_src(struct a3 *a, unsigned op, agx_index idx, bool integer,
           enum agx_icond icond)
{
   bool sgn = icond == AGX_ICOND_SLT || icond == AGX_ICOND_SGT;

   if (!integer || !sgn || idx.type == AGX_INDEX_IMMEDIATE ||
       idx.size != AGX_SIZE_16)
      return a3_src(a, op, idx, integer);

   return a3_reg(a, op, idx, BITFIELD_BIT(A3_SX), BITFIELD_BIT(A3_SX), 0);
}

/* A t/v consistency modifier (dst_vt): its first bit is the complement of
 * its second; the destination holds both as carry bits (and the group the
 * second). Set the first from the second as packed so far, in every
 * operand that holds it. */
static void
a3_vt(struct a3 *a, unsigned op)
{
   const struct agx3_pack_spec *s = a->spec;
   uint8_t out[AGX3_MAX_BYTES] = {0};
   const struct agx3_field *t = &s->fields[s->op_start[op]];
   const struct agx3_field *v = t + 1;

   assert(s->op_start[op + 1] - s->op_start[op] == 2);
   assert(t->size == 1 && v->size == 1);
   a->ops[op] = 0;
   agx3_pack(out, s, a->length, a->ops);

   bool vbit = (out[v->start / 8] >> (v->start % 8)) & 1;
   a->ops[op] = vbit ? 2 : 1;

   for (unsigned j = 0; j < s->nops; j++) {
      for (unsigned f = s->op_start[j]; f < s->op_start[j + 1]; f++) {
         const struct agx3_field *g = &s->fields[f];
         if (j == op || t->start < g->start || t->start >= g->start + g->size)
            continue;

         uint64_t bit = BITFIELD64_BIT(g->vpos + t->start - g->start);
         a->ops[j] = vbit ? a->ops[j] & ~bit : a->ops[j] | bit;
         a->want[j] = vbit ? a->want[j] & ~bit : a->want[j] | bit;
      }
   }
}

/* Pack the instruction into out and check it. Operands share instruction
 * bits: an operand set later can change one set earlier, and an operand
 * value can have bits the encoding cannot hold (a register too high for a
 * short form, a modifier it lacks). The instruction must read back as set. */
static bool
a3_check(const struct a3 *a, uint8_t *out, bool report)
{
   uint64_t back[A3_MAX_OPS], ops[A3_MAX_OPS], want[A3_MAX_OPS];
   uint32_t set = a->set;

   memcpy(ops, a->ops, sizeof(ops));
   memcpy(want, a->want, sizeof(want));

   /* A wait folded into the instruction (agx3_fold_waits) joins its first
    * encoding's own (texture_load and st_var wait for group 0): a form
    * without a wait field, or with one group's and another set, does not
    * hold it */
   unsigned wait = (a->I->op != AGX_OPCODE_WAIT &&
                    (!a->emitted || !a->emitted->n))
                      ? a->I->g15_wait
                      : 0;
   if (wait) {
      int w = a->spec->wait_op;
      if (w < 0)
         return false;

      if (a->spec->wait_one) {
         if (util_bitcount(wait) != 1 || (ops[w] && ops[w] != ffs(wait)))
            return false;

         ops[w] = ffs(wait);
      } else {
         ops[w] |= wait;
      }

      want[w] = ops[w];
      set |= BITFIELD_BIT(w);
   }

   memset(out, 0, AGX3_MAX_BYTES);
   agx3_pack(out, a->spec, a->length, ops);
   agx3_unpack(out, a->spec, a->length, back);

   u_foreach_bit(op, set) {
      uint64_t pad = a->spec->op_pad ? a->spec->op_pad[op] : 0;

      if (back[op] != (want[op] | pad)) {
         /* a shorter form's failure is expected, and its longer forms are
          * tried next: AGX3_DEBUG reports the operand only where none holds
          * it (a3_emit), not each shorter form's miss (1,331 lines in
          * Cyberpunk's hot shaders, every one of them held by a longer form) */
         if (a3_debug && report && !a->trial)
            fprintf(stderr,
                    "AGX3: %s operand %u: set 0x%" PRIx64 ", reads 0x%" PRIx64
                    "\n",
                    a->spec->name, op, want[op], back[op]);
         return false;
      }
   }

   return agx3_instr_length(out, AGX3_MAX_BYTES) == a->length;
}

static void
a3_put(struct a3 *a, const uint8_t *out, struct util_dynarray *emission)
{
   memcpy(util_dynarray_grow_bytes(emission, 1, a->length), out, a->length);
   if (a->emitted)
      a->emitted->n++;
}

static void
a3_emit(struct a3 *a, struct util_dynarray *emission)
{
   uint8_t out[AGX3_MAX_BYTES];
   bool ok = a3_check(a, out, false);

   /* A multi-length encoding's longer forms hold operand bits the template's
    * length cannot (ffma10's abs on its second source is bit 81 of the 12-byte
    * form), so fall back to them. */
   for (unsigned i = 0; !ok && a->spec->has_length && i < a->spec->nlengths;
        i++) {
      if (a->spec->lengths[i] > a->length) {
         a->length = a->spec->lengths[i];
         ok = a3_check(a, out, false);
      }
   }

   if (!ok) {
      a3_check(a, out, true);
      a3_fail(a, "the operands do not fit the encoding");
   }

   a3_put(a, out, emission);
}

/* The instruction just emitted is a load or a texture read (agx3_mark_run) */
static void
a3_emitted_read(struct a3 *a, const struct util_dynarray *emission)
{
   if (a->emitted) {
      a->emitted->reads = true;
      a->emitted->read = emission->size - a->length;
      a->emitted->read_n = a->emitted->n - 1;
   }
}

/* G13 special registers to G15 (AGX3.xml's sr names) */
static unsigned
a3_sr(const struct a3 *a, enum agx_sr sr)
{
   switch (sr) {
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_X:
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_Y:
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_Z:
      return 28 + (sr - AGX_SR_THREADGROUP_POSITION_IN_GRID_X);
   case AGX_SR_THREADS_PER_THREADGROUP_X:
   case AGX_SR_THREADS_PER_THREADGROUP_Y:
   case AGX_SR_THREADS_PER_THREADGROUP_Z:
      return 24 + (sr - AGX_SR_THREADS_PER_THREADGROUP_X);
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_X:
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_Y:
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_Z:
      return 40 + (sr - AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_X);
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_X:
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_Y:
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_Z:
      return 36 + (sr - AGX_SR_THREAD_POSITION_IN_THREADGROUP_X);
   case AGX_SR_THREAD_INDEX_IN_THREADGROUP:
      return 39;
   case AGX_SR_THREAD_INDEX_IN_SUBGROUP:
      return 2;
   case AGX_SR_SUBGROUP_INDEX_IN_THREADGROUP:
      return 5;
   case AGX_SR_ACTIVE_THREAD_INDEX_IN_QUAD:
      return 20;
   case AGX_SR_ACTIVE_THREAD_INDEX_IN_SUBGROUP:
      return 21;
   case AGX_SR_IS_ACTIVE_THREAD:
      return 4;
   case AGX_SR_THREAD_POSITION_IN_GRID_X:
   case AGX_SR_THREAD_POSITION_IN_GRID_Y:
   case AGX_SR_THREAD_POSITION_IN_GRID_Z:
      return 32 + (sr - AGX_SR_THREAD_POSITION_IN_GRID_X);
   /* Apple's names (libLLVM's register table) PVQUAD and PVSIMD are the
    * active thread indices above; TVQUAD and TVSIMD read as the totals */
   case AGX_SR_TOTAL_ACTIVE_THREADS_IN_QUAD:
      return 22;
   case AGX_SR_TOTAL_ACTIVE_THREADS_IN_SUBGROUP:
      return 23;
   case AGX_SR_BACKFACING:
      return 69;
   /* The tile's layer: Apple's end-of-tile program reads sr67 into its
    * layered block writes' pack_imgwir (smp.md) */
   case AGX_SR_LAYER_ID:
      return 67;
   /* SR_CVGINFO, the pixel's sample coverage: Apple's per-sample shading
    * masks its tile stores with its bits (draws.md, Multisampling) */
   case AGX_SR_COVERAGE_MASK:
      return 66;
   /* demo15's vertex shader reads sr93 (VERTEXID in libLLVM's register
    * table) for its vertex; the instance ID is sr88 (INSTID, not verified
    * on the hardware). Whether sr93 includes the base vertex is not known. */
   case AGX_SR_VERTEX_ID:
      return 93;
   /* the ray unit's slot: Metal's ray query reads sr106 into cr4096's low
    * half and cr2 (spec agx-g15c/ray-tracing.md, The kernel) */
   case AGX_SR_RAY_SLOT:
      return 106;
   /* a driver program's token and ray (ray-tracing-programs.md) */
   case AGX_SR_RAY_TOKEN:
      return 104;
   case AGX_SR_RAY_POINTER:
      return 105;
   case AGX_SR_INSTANCE_ID:
      return 88;
   /* A post-tessellation vertex shader's patch and position in the patch:
    * libLLVM's register table names sr89 PATCHID, sr90 TESSU and sr91 TESSV,
    * and AGC's llvm.agx3.patch.id and position.in.patch.u/v intrinsics carry
    * the same names. The intrinsic to register selection is not read, and
    * none has run on the hardware. */
   case AGX_SR_PATCH_ID:
      return 89;
   case AGX_SR_TESS_U:
      return 90;
   case AGX_SR_TESS_V:
      return 91;
   /* Apple's mesh programs (spec agx-g15c/isa/mesh.md, Per-primitive data) */
   case AGX_SR_MESH_PRIMDATA_LO:
      return 98;
   case AGX_SR_MESH_PRIMDATA_HI:
      return 99;
   default:
      a3_fail(a, "special register not mapped");
   }
}

/* The device_load/store component mask: the IR's xyzw bitmask to the
 * hardware's enumeration (AGX3.xml device_load_mask) */
static const uint8_t a3_mem_mask[16] = {
   0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 2, 3, 4, 5, 6, 7,
};

static unsigned
a3_mem_type(const struct a3 *a, enum agx_format format)
{
   switch (format) {
   case AGX_FORMAT_I8:
      return 2;
   case AGX_FORMAT_I16:
      return 0;
   case AGX_FORMAT_I32:
      return 1;
   default:
      a3_fail(a, "memory format not supported");
   }
}

static unsigned
a3_format_shift(enum agx_format format)
{
   return format == AGX_FORMAT_I8 ? 0 : format == AGX_FORMAT_I16 ? 1 : 2;
}

/* The memreg operand: the register, the type and the mask in one value.
 * The case's count field is the mask; its exact bits pick the type. */
static uint64_t
a3_memreg(struct a3 *a, unsigned op, agx_index reg, unsigned type,
          unsigned mask)
{
   const struct agx3_pack_spec *s = a->spec;
   const struct agx3_case *cases = s->cases + s->case_start[op];
   unsigned size = type == 1 ? 1 : 0;

   if (reg.type != AGX_INDEX_REGISTER)
      a3_fail(a, "memory register is not a register");

   for (unsigned i = 0; i < s->ncases[op]; i++) {
      const struct agx3_case *c = &cases[i];
      uint64_t tbits = (uint64_t)type << 8;

      if (!c->nkind || c->kind != A3_REG ||
          (c->skey & AGX3_SKEY_SIZE_MASK) != size)
         continue;
      if ((tbits & c->exact_mask) != (c->exact & BITFIELD64_MASK(10)))
         continue;

      struct agx3_reg r = {
         .index = reg.value >> 1,
         .half = reg.value & 1,
         .count_field = mask,
         .carry = tbits,
      };

      uint64_t v = agx3_reg_value(c, &r);
      if (agx3_case_match(cases, s->ncases[op], v) != c)
         a3_fail(a, "memreg value does not select its case");

      return v;
   }

   a3_fail(a, "no memreg case");
}

static uint64_t
a3_membase(struct a3 *a, unsigned op, agx_index base)
{
   if (base.size != AGX_SIZE_64)
      a3_fail(a, "memory base is not 64-bit");

   return a3_reg(a, op, base, 0, 0, 0);
}

static uint64_t
a3_memidx(struct a3 *a, unsigned op, agx_index idx)
{
   return a3_ext_src(a, op, idx);
}

/* The memory index shift in bytes (G15's shift and offset are in bytes,
 * G13's in elements) to the field: 1 = none, 2-4 = lsl 1-3, and 0 = lsl 4
 * (Apple's encoding; boot #143: the 5 applegpu names lsl 4 read the
 * unscaled index). 5-7 are not used. */
static unsigned
a3_memshift(const struct a3 *a, unsigned bytes)
{
   if (bytes > 4)
      a3_fail(a, "memory index shift out of range");

   return bytes == 4 ? 0 : bytes + 1;
}

/* Templates (little-endian bytes) */
#define T_MOV_IMM32 "2c80020000000000"             /* mov_imm r2, 0 */
#define T_GET_SR    "fca05006"                     /* get_sr 0, r31, sr32 */
#define T_IADD      "9f015400020410a81105"         /* iadd r0, r1, r2 */
#define T_BFI       "270054000200001090100800"     /* bfi r0, r1, 0, 0 */
#define T_MOV       "0b020100"                     /* mov r0, r1 */
#define T_LOAD      "67005400061f2000570100404000" /* device_load 5, ... */
#define T_STORE                                                                \
   "e7005400020000001100009008"                                                \
   "00"
#define T_WAIT     "0604" /* wait 0 */
#define T_STOP     "0e000000"
#define T_BITOP    "0b030605000800000000" /* andn1 r0, r1, r2 */
#define T_CMPSEL   "02030305020605000008" /* cmpsel ult, r0..r4 */
#define T_CMPSEL14 T_CMPSEL "00000000"
#define T_IMADD    "9f00540002041030d0212a00" /* imadd r0, r1, r2, r3 */
#define T_IADD64   "9f015400020820501105"     /* iadd dr0, dr2, dr4 */
#define T_IADD_SH  "9f0154000200f8c81004"     /* iadd r0, 0, r0, lsl 1 */
#define T_BFEIL    "a70054000200001090100800" /* bfeil r0, r1, 0, 0 */
#define T_ASR      "a7015400020408182200"     /* asr r0, r1, r2 */
#define T_SHFL     "2704540002040c881800"     /* shfl r0, r1l, r1h */
#define T_IUNOP    "2705540002044c04"         /* popcount r0, r1 */
#define T_F2I      "27075400020494480300"     /* convert f_to_s32 */
#define T_I2F      "a707540002048c20"         /* convert u32_to_f */
#define T_FUNOP    "2f005400020490400200"     /* floor r0, r1 */
#define T_RCP_CF   "af00546c020c00482001"     /* rcp r54, r3, cf0 (Apple's) */
#define T_FMUL_CF  "39172fed00030000"         /* fmul r3, r11, r54, cf0, cf3 */
#define T_FADD     "01000400020000000000"     /* fadd (10 B) */
#define T_FFMA     "01000600020000000000"     /* ffma (10 B) */
#define T_ZERO4    "00000000"
#define T_ZERO6    "000000000000"
#define T_ZERO8    "0000000000000000"
#define T_ZERO10   "00000000000000000000"
#define T_ICMP_BAL "1707540002041038a202"     /* icmp_ballot ieq */
#define T_FCMP_BAL "97075400020410a888840000" /* fcmp_ballot flt */
#define T_SHUFFLE  "c70454000204022c0000"     /* simd_shuffle_xor */
#define T_RED      "3f00540000000000"         /* simd_and, no operands */
#define T_IF       "0f055401"                 /* if cc0, 1 */
#define T_ELSE     "0f042401"                 /* else cc0, 1 */
#define T_WHILE    "8f045405"                 /* while cc1, 1 */
#define T_BREAK    "8f0554010000"             /* break cc0, 1 */
#define T_POP_EXEC "0f0604010000"             /* pop_exec 1 */
#define T_JMP      "0f015402a0c900000100"     /* jmp_exec_none */
#define T_ZERO12   "000000000000000000000000"
#define T_ZERO14   "0000000000000000000000000000"

/* libLLVM 32023's encoder (GPUCompiler.framework, macOS 26A434) with the
 * operands below: wait none, the hint bits at their defaults */
#define T_LDTG     "6702540200000000440000400000" /* threadgroup_load r1, x */
#define T_STTG     "e702540200000000440000100000" /* threadgroup_store */
#define T_ATG      "670354010002000002000004"     /* threadgroup_atomic add */
#define T_ADEV     "6701540000048182000000008003" /* device_atomic add */
#define T_ADEV_RET "6701540000048182000600008003" /* ... 3, st0, add */
/* T_ADEV with bit 70, the 64-bit form (Metal's atomic_ulong max sets it) */
#define T_ADEV64      "6701540000048182400000008003" /* device_atomic imax */
#define T_GET_STACK   "0c80094300800000"         /* get_stack 2, 2, r0, ^st0 */
#define T_LDTPS       "6f0054000000112000000000" /* ldtps 0, i32, x, r0, 0 */
#define T_STTPS       "ef005400000011080000"     /* sttps i32, x, r0, 0 */
#define T_BARRIER     "070454610300"             /* threadgroup_barrier */
#define T_YIELD       "870454000000"             /* yield 0 */
/* Apple's mesh epilogue (the 2026-10-31 mesh capture, mesh.md) */
#define T_ALLOC_UVB   "570354011434"             /* allocate_uvb ^r0h, r5l */
#define T_UVST        "d70654860600"             /* uvst ^dr6, 0 */
#define T_ST_VAR      "5706540000404800"         /* st_var ^cr0, 0, 0 */
#define T_ST_TILE     "e70654000000012e00000000" /* tile_store i32 */
#define T_PACK_16     "97045401020208a845c2"     /* pack rg8unorm, r0h, r1l */
#define T_PACK_32     "97045400020008d045c2"     /* pack rg8unorm, r0, r1 */
#define T_UNPACK      "17045400010210ea"         /* unpack rg8unorm, r0, r0h */
/* Apple's (macOS 27.2.1, D3DMetal's cache): unpack rgb10a2_unorm_to_float,
 * r12_r13_r14_r15, ^r13 and pack rgb10a2_unorm, r0, ^r4, ^r2, ^r1, ^r0 */
#define T_UNPACK_FLOAT "2706540c011a5a08"
#define T_PACK_FLOAT   "a70654000210101000a0ea8b2411"
#define T_PACK_FLOAT_RG11B10F "a70654000200082010a0ca892408"
#define T_LD_TILE     "670654000000012e01000000" /* tile_load 2, i32 */
#define T_WAIT_PIX    "8702540c0800"             /* wait_pix 12, f1 */
#define T_SIG_PIX     "0702540c0000"             /* signal_pix 12 */
#define T_LDCF        "1f0354000002"             /* ldcf 2, r0, 0 */
#define T_ITER        "2f055400020000021000"     /* iter r0, cf0, center */
#define T_ITER_COORDS "2f055404030202022000"     /* iter $r2, cf1, ^r2 */
#define T_ITRCOORDS   "af04540403080a03"         /* itrcoords r2, $r2, sample */
#define T_ZS_EMIT     "d70454000003"             /* zs_emit ^cr0, 0, z */
#define T_MOVMSK      "570454000000"             /* movmsk ^cr0, 0 */
#define T_PACK_IMGWIR                                                          \
   "9705540400080000d0401000" /* pack_imgwir cr2, 0, u2l, 0, 0, 4 */
/* Apple's end-of-tile layer pack (pack_imgwir cr2, 2, ^r4l, 0x204, 0, 0) */
#define T_PACK_IMGWIR_LAYER "9705540400101000f0d00000"
#define T_PACK_SMPIR                                                           \
   "1705540600000004f0c00800" /* pack_smpir cr3, 0, ^r0l, 0, 10 */
/* The two-source form, libLLVM 32023's tree with a minimum LOD at 0 and a
 * bias at 16 (pack_smpir2 cr3, 0, ^r0l, r2l, 0, 8) */
#define T_PACK_SMPIR2 "1705540600001000d0c02100"
#define T_IMGWBLK                                                              \
   "5710540000000080a8750000" /* block_image_store ^cr0, 0, du0, 0, 7530 */
/* Apple's rw.write() of the imgw capture (macOS 27.0.1): image_write ^cr8,
 * group 0, du2, index 1, level 0, xyzw, wait 0 */
#define T_IMGW "d71054102040000100040000883a0900"

/* Metal's ray-query kernel (macOS 27.0.1, ray-tracing.md) */
#define T_LDSCS   "5f025422002c2000400b00006800" /* ldscs 5, x, r17, r0, r11 */
#define T_STSCS   "df02540a780420005c0500400800" /* stscs xyzw, r5, u60, r1 */
#define T_SCS_REL "5f02540f00100000402d00006100" /* scs_release 15, r0, r4l */
#define T_ISECT   "5f10540000c125c0864f4c00"     /* intersect_ray du16, u46 */
#define T_CONT    "5f1154040000"                 /* continue_ray 4 */
/* the replay's push (2026-11-23, #706, hwrt-blas.sh's fix arm) */
#define T_UPDBVH  "5f04541e0a100c00"             /* update_bvh r30_r31, r10 */

/* Apple's texture instructions (the 2026-10-16 capture's kernels and the
 * QuartzCore corpus, texture.md) */
#define T_TEX_L0 "05820cb830250900000010000100" /* texture_sample 2D, level 0 */
#define T_TEX_AUTO                                                             \
   "05000cb8b0000000010110000100" /* texture_sample 2D, auto LOD */
#define T_TEX_LOAD "25800c38b0001701000100000100" /* texture_load 2D, level 0 */
#define T_TEX_LEVELW                                                           \
   "15000c38b0000001000110000100" /* texture_sample 2D, level in cr3 */
#define T_TEX_BIASW                                                            \
   "05000cb8b0240400000010000100" /* texture_sample 2D, bias in cr3 */
/* QuartzCore 0x1A3 fragment 0238: texture_sample 2D, the bias in F28's u6l */
#define T_TEX_BIASF28 "05000cb8b0000764010010000100"

/* Operand positions (AGX3.xml order) */
enum {
   MOV_IMM_DST = 0,
   MOV_IMM_IMM = 1,
   GET_SR_G = 0,
   GET_SR_DST = 1,
   GET_SR_SR = 2,
   IADD_DST = 0,
   IADD_A = 3,
   IADD_B = 4,
   IADD_SAT = 7,
   BFI_DST = 0,
   BFI_A = 2,
   BFI_B = 3,
   BFI_C = 4,
   BFI_MASK = 5,
   MOV_DST = 0,
   MOV_SRC = 1,
   MOV_GROUP = 2,
   MEM_G = 0,
   MEM_REG = 3,
   MEM_BASE = 4,
   MEM_INDEX = 5,
   MEM_SHIFT = 6,
   MEM_OFFSET = 7,
   WAIT_MASK = 0,
   BITOP_TT = 0,
   CMPSEL_CC = 0,
   MINMAX_SEL_INT = 5,
   VT = 1,
   IADD_WT = 2,
   IADD_SHIFT = 5,
   CONVERT_MODE = 0,
   CONVERT_DST = 1,
   CONVERT_VT = 2,
   CONVERT_SRC = 3,
   CONVERT_RND = 4,
   STTG_REG = 2,
   STTG_BASE = 3,
   STTG_INDEX = 4,
   STTG_SHIFT = 5,
   STTG_OFFSET = 6,
   ATG_G = 0,
   ATG_DST = 1,
   ATG_DATA = 2,
   ATG_BASE = 3,
   ATG_INDEX = 4,
   ATG_OP = 5,
   ATG_SHIFT = 6,
   ATG_OFFSET = 7,
   ADEV_DATA = 0,
   ADEV_BASE = 1,
   ADEV_INDEX = 2,
   ADEV_OP = 3,
   ADEV_SHIFT = 4,
   ADEV_OFFSET = 5,
   ADEV_RET_G = 0,
   ADEV_RET_DST = 1,
   GET_STACK_G = 0,
   GET_STACK_Q = 1,
   GET_STACK_DST = 2,
   GET_STACK_SRC = 3,
   GET_STACK_WAIT = 4,
   TPS_G = 0,
   TPS_REG = 3,
   TPS_INDEX = 4,
   TPS_OFFSET = 5,
   BARRIER_FLAGS = 0,
   BARRIER_WAIT = 1,
   YIELD_AMOUNT = 0,
   ALLOC_UVB_PRIMS = 0,
   ALLOC_UVB_VERTS = 1,
   UVST_PAIR = 0,
   UVST_KIND = 1,
   ST_VAR_CR = 0,
   ST_VAR_SLOT = 1,
   ST_VAR_G = 2,
   ST_VAR_WAIT = 3,
   ST_TILE_REG = 2,
   LD_TILE_G = 0,
   LD_TILE_REG = 3,
   PIX_MASK = 0,
   WAIT_PIX_F0 = 1,
   WAIT_PIX_F1 = 2,
   LDCF_G = 0,
   LDCF_DST = 1,
   LDCF_CF = 2,
   ITER_DST = 0,
   ITER_CF = 1,
   ITER_MODE = 2,
   ITER_PERSP = 3,
   ITER_COORDS_DST = 0,
   ITER_COORDS_CF = 1,
   ITER_COORDS_CRD = 2,
   ITRCOORDS_DST = 0,
   ITRCOORDS_SRC = 1,
   ITRCOORDS_SAMPLE = 2,
   ITRCOORDS_DCACHE = 3,
   RCP_CF_DST = 0,
   RCP_CF_VT = 1,
   RCP_CF_SRC = 2,
   RCP_CF_CF = 6,
   FMUL_CF_DST = 0,
   FMUL_CF_A = 1,
   FMUL_CF_B = 2,
   FMUL_CF_W = 3,
   FMUL_CF_N = 4,
   SCS_G = 0,
   SCS_REG = 3,
   SCS_BASE = 4,
   SCS_INDEX = 5,
   SCS_SHIFT = 6,
   SCS_OFFSET = 7,
   SCS_U72 = 8,
   STSCS_REG = 2,
   STSCS_BASE = 3,
   STSCS_INDEX = 4,
   STSCS_SHIFT = 5,
   STSCS_OFFSET = 6,
   STSCS_U72 = 7,
   STSCS_LU = 8,
   SCS_REL_MASK = 0,
   SCS_REL_BASE = 2,
   SCS_REL_INDEX = 3,
   SCS_REL_SHIFT = 4,
   SCS_REL_OFFSET = 5,
   SCS_REL_U72 = 6,
   ISECT_A = 0,
   ISECT_B = 1,
   ISECT_C = 2,
   ISECT_D = 3,
   ISECT_K = 4,
   ISECT_WAIT = 6,
   CONT_K = 0,
   CONT_WAIT = 1,
   UPDBVH_A = 0,
   UPDBVH_B = 1,
   UPDBVH_WAIT = 2,
   ZS_CR = 0,
   ZS_G = 1,
   ZS_MODE = 2,
   ZS_WAIT = 3,
   MOVMSK_CR = 0,
   MOVMSK_G = 1,
   MOVMSK_WAIT = 2,
   PACK_IMGWIR_DST = 0,
   PACK_IMGWIR_G = 1,
   PACK_IMGWIR_A = 2,
   PACK_IMGWIR_B = 3,
   PACK_IMGWIR_C = 4,
   PACK_IMGWIR_LAYOUT = 5,
   PACK_IMGWIR_WAIT = 6,
   PACK_SMPIR_DST = 0,
   PACK_SMPIR_G = 1,
   PACK_SMPIR_A = 2,
   PACK_SMPIR_C = 3,
   PACK_SMPIR_MODE = 4,
   PACK_SMPIR_WAIT = 5,
   PACK_SMPIR2_DST = 0,
   PACK_SMPIR2_G = 1,
   PACK_SMPIR2_A = 2,
   PACK_SMPIR2_B = 3,
   PACK_SMPIR2_C = 4,
   PACK_SMPIR2_MODE = 5,
   PACK_SMPIR2_WAIT = 6,
   IMGWBLK_CR = 0,
   IMGWBLK_G = 1,
   IMGWBLK_PTR = 2,
   IMGWBLK_OFFSET = 3,
   IMGWBLK_FLAGS = 4,
   IMGWBLK_WAIT = 7,
   IMGW_CR = 0,
   IMGW_G = 1,
   IMGW_BASE = 2,
   IMGW_INDEX = 3,
   IMGW_LOD = 4,
   IMGW_DATA = 5,
   IMGW_WAIT = 6,
   TEX_G0 = 0,
   TEX_G1 = 1,
   TEX_MASK = 2,
   TEX_DST = 3,
   TEX_TS = 4,
   TEX_CR = 5,
   TEX_Q1 = 6,
   TEX_Q2 = 7,
   TEX_WAIT = 8,
   TEX_SS = 10,
   TEX_USMP = 11,
   TEX_UTEX = 12,
   TEX_LOD = 13,
   TEX_Q3 = 13,
   TEX_OFFSET = 14,
   TEX_MODE = 15,
   /* texture_sample_mode's F28 bits past 59:63 */
   TEX_MODE_LODH = 19,
   /* a gather's component sits where the others' mask does */
   TEX_COMPONENT = TEX_MASK,
   SPECLM_SAMPLES = 0,
   SPECLM_STRIDE = 1,
   SPECLM_SHAPE = 2,
   SPECLM_IMAGEBLOCK = 3,
   SPECLM_THREADGROUP = 4,
   SPECLM_SIZE = 5,
   LDSHDR_VA = 0,
   LDSHDR_SIZE = 1,
   SPECTPR_CR = 0,
   SPECTPR_STACK = 1,
   SPECTPR_STACK2 = 2,
};

/* An ALU instruction: the destination, the sources in IR order at the
 * operand positions srcs, the t/v modifiers and the saturate flag (-1 for
 * none) */
struct a3_alu {
   enum agx3_instr instr;
   const char *tmpl;
   uint8_t srcs[4];
   int8_t vt, wt, sat;
   bool integer, ext;
};

static void
a3_alu_set(struct a3 *a, const agx_instr *I, const struct a3_alu *d,
           const agx_index *srcs)
{
   unsigned nsrcs = agx_opcodes_info[I->op].nr_srcs;

   a3_begin(a, I, d->instr, d->tmpl);
   a3_set(a, 0, a3_dst(a, 0, I));

   for (unsigned i = 0; i < nsrcs; i++) {
      a3_set(a, d->srcs[i],
             d->ext ? a3_ext_src(a, d->srcs[i], srcs[i])
                    : a3_src(a, d->srcs[i], srcs[i], d->integer));
   }

   if (d->sat >= 0)
      a3_set(a, d->sat, I->saturate);
   else if (I->saturate)
      a3_fail(a, "saturate not supported");

   if (d->vt >= 0)
      a3_vt(a, d->vt);
   if (d->wt >= 0)
      a3_vt(a, d->wt);
}

static void
a3_alu(struct a3 *a, const agx_instr *I, const struct a3_alu *d,
       const agx_index *srcs, struct util_dynarray *emission)
{
   a3_alu_set(a, I, d, srcs);
   a3_emit(a, emission);
}

/* Whether the ALU instruction packs in form d, into out */
static bool
a3_alu_fits(struct a3 *a, const agx_instr *I, const struct a3_alu *d,
            const agx_index *srcs, uint8_t *out)
{
   jmp_buf *outer = a->trial, trial;

   if (setjmp(trial)) {
      a->trial = outer;
      return false;
   }

   a->trial = &trial;
   a3_alu_set(a, I, d, srcs);
   bool fits = a3_check(a, out, false);
   a->trial = outer;
   return fits;
}

/* An ALU instruction in the first of its forms that holds it, with its
 * first two sources in either order (they multiply or add), the last form
 * always */
static void
a3_alu_forms(struct a3 *a, const agx_instr *I, const struct a3_alu *forms,
             unsigned nforms, struct util_dynarray *emission)
{
   unsigned nsrcs = agx_opcodes_info[I->op].nr_srcs;
   agx_index swap[3];
   uint8_t out[AGX3_MAX_BYTES];

   assert(nsrcs >= 2 && nsrcs <= ARRAY_SIZE(swap));
   memcpy(swap, I->src, nsrcs * sizeof(*swap));
   SWAP(swap[0], swap[1]);

   for (unsigned i = 0; i + 1 < nforms; i++) {
      if (agx_compiler_debug & AGX_DBG_LONGALU)
         break;

      if (a3_alu_fits(a, I, &forms[i], I->src, out) ||
          a3_alu_fits(a, I, &forms[i], swap, out)) {
         a3_put(a, out, emission);
         return;
      }
   }

   a3_alu(a, I, &forms[nforms - 1], I->src, emission);
}

static const struct a3_alu a3_imadd = {AGX3_IMADD, T_IMADD, {2, 3, 4}, 1,
                                       -1,         7,       true,      true};
static const struct a3_alu a3_imsub = {AGX3_IMSUB, T_IMADD, {2, 3, 4}, 1,
                                       -1,         7,       true,      true};
static const struct a3_alu a3_iadd = {AGX3_IADD, T_IADD, {3, 4}, 1,
                                      2,         7,      true,   true};
static const struct a3_alu a3_isub = {AGX3_ISUB, T_IADD, {3, 4}, 1,
                                      2,         7,      true,   true};
static const struct a3_alu a3_iadd64 = {AGX3_IADD64, T_IADD64, {3, 4}, 1,
                                        2,           -1,       true,   true};
static const struct a3_alu a3_isub64 = {AGX3_ISUB64, T_IADD64, {3, 4}, 1,
                                        2,           -1,       true,   true};
static const struct a3_alu a3_iadd_sh = {
   AGX3_IADD_SHIFT, T_IADD_SH, {3, 4}, 1, 2, -1, true, true};
static const struct a3_alu a3_isub_sh = {
   AGX3_ISUB_SHIFT, T_IADD_SH, {3, 4}, 1, 2, -1, true, true};
static const struct a3_alu a3_bfi = {AGX3_BFI, T_BFI, {2, 3, 4}, 1,
                                     -1,       -1,    true};
static const struct a3_alu a3_bfeil = {AGX3_BFEIL, T_BFEIL, {2, 3, 4}, 1,
                                       -1,         -1,      true};
static const struct a3_alu a3_extr = {AGX3_EXTR, T_BFEIL, {2, 3, 4}, 1,
                                      -1,        -1,      true};
static const struct a3_alu a3_asr = {AGX3_ASR, T_ASR, {2, 3}, 1, -1, -1, true};
static const struct a3_alu a3_shfl = {
   AGX3_SHFL, T_SHFL, {2, 3}, 1, -1, -1, true};
static const struct a3_alu a3_bitrev = {AGX3_BITREV, T_IUNOP, {2}, 1,
                                        -1,          -1,      true};
static const struct a3_alu a3_popcount = {
   AGX3_POPCOUNT, T_IUNOP, {2}, 1, -1, -1, true};
static const struct a3_alu a3_ffs = {AGX3_FFS, T_IUNOP, {2}, 1, -1, -1, true};
/* The float arithmetic in its forms, shortest first, as Apple's B1 code
 * uses them all: 4 bytes reach r0-r63 without uniforms, immediates or
 * modifiers, 6 add those but neg on the first source (the second's in fmul
 * and fadd), 8 neg on all and saturate, and the longest abs. ffma's and
 * hfma's 4-byte forms add into their destination (z0) or multiply it (z1),
 * ffma4_z1 with bit 24 clear as in all of Apple's. */
static const struct a3_alu a3_fadd[] = {
   {AGX3_FADD4, T_ZERO4, {1, 2}, -1, -1, -1},
   {AGX3_FADD6, T_ZERO6, {1, 2}, -1, -1, -1},
   {AGX3_FADD8, T_ZERO8, {1, 2}, -1, -1, 5},
   {AGX3_FADD10, T_FADD, {1, 2}, -1, -1, 5},
};
static const struct a3_alu a3_fmul[] = {
   {AGX3_FMUL4, T_ZERO4, {1, 2}, -1, -1, -1},
   {AGX3_FMUL6, T_ZERO6, {1, 2}, -1, -1, -1},
   {AGX3_FMUL8, T_ZERO8, {1, 2}, -1, -1, 5},
   {AGX3_FMUL12, T_ZERO12, {1, 2}, -1, -1, 5},
};
static const struct a3_alu a3_ffma[] = {
   {AGX3_FFMA4_Z0, T_ZERO4, {1, 2, 3}, -1, -1, -1},
   {AGX3_FFMA4_Z1, T_ZERO4, {1, 2, 3}, -1, -1, -1},
   {AGX3_FFMA6, T_ZERO6, {1, 2, 3}, -1, -1, -1},
   {AGX3_FFMA8, T_ZERO8, {1, 2, 3}, -1, -1, -1},
   {AGX3_FFMA10, T_FFMA, {1, 2, 3}, -1, -1, 6},
};
static const struct a3_alu a3_hadd[] = {
   {AGX3_HADD4, T_ZERO4, {1, 2}, -1, -1, -1},
   {AGX3_HADD6, T_ZERO6, {1, 2}, -1, -1, -1},
   {AGX3_HADD8, T_ZERO8, {1, 2}, -1, -1, 4},
   {AGX3_HADD10, T_ZERO10, {1, 2}, -1, -1, 4},
};
static const struct a3_alu a3_hmul[] = {
   {AGX3_HMUL4, T_ZERO4, {1, 2}, -1, -1, -1},
   {AGX3_HMUL6, T_ZERO6, {1, 2}, -1, -1, -1},
   {AGX3_HMUL8, T_ZERO8, {1, 2}, -1, -1, 4},
   {AGX3_HMUL10, T_ZERO10, {1, 2}, -1, -1, 4},
};
static const struct a3_alu a3_hfma[] = {
   {AGX3_HFMA4_Z0, T_ZERO4, {1, 2, 3}, -1, -1, -1},
   {AGX3_HFMA4_Z1, T_ZERO4, {1, 2, 3}, -1, -1, -1},
   {AGX3_HFMA6, T_ZERO6, {1, 2, 3}, -1, -1, -1},
   {AGX3_HFMA8, T_ZERO8, {1, 2, 3}, -1, -1, -1},
   {AGX3_HFMA10, T_FFMA, {1, 2, 3}, -1, -1, 5},
};

/* The float unary operations: dest, t/v, source */
static enum agx3_instr
a3_funop(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_FLOOR:
      return AGX3_FLOOR;
   case AGX_OPCODE_CEIL:
      return AGX3_CEIL;
   case AGX_OPCODE_TRUNC:
      return AGX3_TRUNC;
   case AGX_OPCODE_ROUNDEVEN:
      return AGX3_RINT;
   case AGX_OPCODE_RCP:
      return AGX3_RCP;
   case AGX_OPCODE_RSQRT:
      return AGX3_RSQRT;
   case AGX_OPCODE_SRSQRT:
      return AGX3_RSQRT_SPECIAL;
   case AGX_OPCODE_LOG2:
      return AGX3_LOG2;
   case AGX_OPCODE_EXP2:
      return AGX3_EXP2;
   case AGX_OPCODE_SIN_PT_2:
      return AGX3_SINC; /* sin(A pi / 2) / A */
   case AGX_OPCODE_DFDX:
      return AGX3_DFDX;
   case AGX_OPCODE_DFDY:
      return AGX3_DFDY;
   default:
      return AGX3_NUM_INSTRS;
   }
}

static void a3_mov_cr(struct a3 *a, const agx_instr *I, unsigned cr,
                      agx_index value, struct util_dynarray *emission);

/* AGX_G15_CF=mov4: a copy of a register or uniform to a register of its size
 * as Apple's code has it, a mov: 4 bytes to a register below r64, 10 else.
 * False where neither form holds it (its wait, a modifier). */
static bool
a3_mov(struct a3 *a, const agx_instr *I, agx_index src,
       struct util_dynarray *emission)
{
   if (!(agx_g15_cf() & AGX_G15_CF_MOV4) || src.abs || src.neg ||
       (src.type != AGX_INDEX_REGISTER && src.type != AGX_INDEX_UNIFORM) ||
       I->dest[0].type != AGX_INDEX_REGISTER || I->g15_cr_dst ||
       src.size != I->dest[0].size || src.size == AGX_SIZE_64)
      return false;

   jmp_buf *outer = a->trial, trial;
   uint8_t out[AGX3_MAX_BYTES];
   volatile unsigned len = 4;
   volatile bool fits = false;

   if (setjmp(trial))
      len = len == 4 ? 10 : 0;

   if (len) {
      a->trial = &trial;
      a3_begin(a, I, len == 4 ? AGX3_MOV : AGX3_MOV10,
               len == 4 ? T_MOV : T_ZERO10);
      a3_set(a, MOV_DST, a3_reg(a, MOV_DST, I->dest[0], 0, 0, 0));
      a3_set(a, MOV_SRC, a3_reg(a, MOV_SRC, src, 0, BITFIELD_BIT(A3_SX), 0));
      fits = a3_check(a, out, false);
      if (!fits && len == 4)
         longjmp(trial, 1);
   }

   a->trial = outer;
   if (fits)
      a3_put(a, out, emission);
   return fits;
}

/* bitop: the truth table bit (a | b << 1) is the IR's. Tables that read
 * only b misbehave (applegpu: 0011 acts as and, 1100 hangs): those read
 * a with the sources swapped. */
static void
a3_bitop(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   unsigned tt = I->truth_table & 0xf;
   agx_index x = I->src[0], y = I->src[1];

   /* A move into a texture's coordinate register (agx3_assign_crs) is
    * a3_mov_cr's mov, as the texture's own */
   if (I->g15_cr_dst && tt == 0xa && y.type == AGX_INDEX_IMMEDIATE &&
       y.value == 0) {
      a3_mov_cr(a, I, I->g15_cr_dst - 1, x, emission);
      return;
   }

   if (tt == 0xa && y.type == AGX_INDEX_IMMEDIATE && y.value == 0 &&
       a3_mov(a, I, x, emission))
      return;

   if (tt == 0xc || tt == 0x3) {
      tt = (tt & 0x9) | ((tt & 2) << 1) | ((tt & 4) >> 1);
      x = I->src[1];
      y = I->src[0];
   }

   /* and, xor and or have 4-byte forms for r0-r63, as fadd4 */
   static const struct a3_alu bitop4[] = {
      [0x8] = {AGX3_AND4, T_ZERO4, {1, 2}, -1, -1, -1, true},
      [0x6] = {AGX3_XOR4, T_ZERO4, {1, 2}, -1, -1, -1, true},
      [0xe] = {AGX3_OR4, T_ZERO4, {1, 2}, -1, -1, -1, true},
   };
   if (tt < ARRAY_SIZE(bitop4) && bitop4[tt].tmpl &&
       !(agx_compiler_debug & AGX_DBG_LONGALU)) {
      const agx_index swap[2] = {I->src[1], I->src[0]};
      uint8_t out[AGX3_MAX_BYTES];

      if (a3_alu_fits(a, I, &bitop4[tt], I->src, out) ||
          a3_alu_fits(a, I, &bitop4[tt], swap, out)) {
         a3_put(a, out, emission);
         return;
      }
   }

   a3_begin(a, I, AGX3_BITOP10, T_BITOP);
   a3_set(a, BITOP_TT, tt);
   a3_set(a, 1, a3_dst(a, 1, I));
   a3_set(a, 2, a3_src(a, 2, x, true));
   a3_set(a, 3, a3_src(a, 3, y, true));
   a3_emit(a, emission);
}

/* min and max, D = A cc B ? A : B: 6 bytes for the first eight conditions
 * (the variant is cc), as Apple's fmax and fmin, when neither value is
 * modified. Bit 18 is the selected value's integer flag (cmpsel6's), clear
 * only beside a float immediate as in all of Apple's. */
static bool
a3_minmax(struct a3 *a, const agx_instr *I, unsigned cc, bool integer,
          struct util_dynarray *emission)
{
   static const enum agx3_instr minmax[] = {
      AGX3_FMAX, AGX3_FMIN, AGX3_FMAXSSE, AGX3_FMINSSE,
      AGX3_UMAX, AGX3_UMIN, AGX3_SMAX,    AGX3_SMIN,
   };
   agx_index x = I->src[0], y = I->src[1];
   uint8_t out[AGX3_MAX_BYTES];
   jmp_buf *outer = a->trial, trial;

   if (cc >= ARRAY_SIZE(minmax) || (agx_compiler_debug & AGX_DBG_LONGALU))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      agx_index v = I->src[i], sel = I->src[2 + i];

      if (v.type != sel.type || v.value != sel.value || v.size != sel.size ||
          v.abs || v.neg || sel.abs || sel.neg)
         return false;
   }

   /* one read for both: the last use is either's */
   x.discard |= I->src[2].discard;
   y.discard |= I->src[3].discard;

   if (setjmp(trial)) {
      a->trial = outer;
      return false;
   }

   a->trial = &trial;
   a3_begin(a, I, minmax[cc], T_ZERO6);
   a3_set(a, 0, a3_dst(a, 0, I));
   a3_set(a, 1, a3_cmp_src(a, 1, x, integer, I->icond));
   a3_set(a, 2, a3_cmp_src(a, 2, y, integer, I->icond));
   a3_set(a, MINMAX_SEL_INT,
          integer ||
             (x.type != AGX_INDEX_IMMEDIATE && y.type != AGX_INDEX_IMMEDIATE));
   bool fits = a3_check(a, out, false);
   a->trial = outer;

   if (!fits)
      return false;

   a3_put(a, out, emission);
   return true;
}

/* icmpsel/fcmpsel: D = A cc B ? X : Y. The selected values are moved as
 * integers unless they carry float modifiers. */
static void
a3_cmpsel(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   static const uint8_t icc[] = {
      [AGX_ICOND_UEQ] = 15, [AGX_ICOND_ULT] = 5, [AGX_ICOND_UGT] = 4,
      [AGX_ICOND_SEQ] = 15, [AGX_ICOND_SLT] = 7, [AGX_ICOND_SGT] = 6,
   };
   static const uint8_t fcc[] = {
      [AGX_FCOND_EQ] = 8,  [AGX_FCOND_LT] = 3,  [AGX_FCOND_GT] = 2,
      [AGX_FCOND_LTN] = 1, [AGX_FCOND_GE] = 10, [AGX_FCOND_LE] = 11,
      [AGX_FCOND_GTN] = 0,
   };
   bool integer = I->op == AGX_OPCODE_ICMPSEL;
   unsigned cc = integer ? icc[I->icond] : fcc[I->fcond];
   bool sel_int = true;

   for (unsigned i = 2; i < 4; i++)
      sel_int &= !I->src[i].abs && !I->src[i].neg;

   if (a3_minmax(a, I, cc, integer, emission))
      return;

   /* The 10-byte form lacks abs on the compared values and the high
    * destination bits; the 14-byte form has them */
   for (unsigned len = 10;; len = 14) {
      uint8_t out[AGX3_MAX_BYTES];

      a3_begin(a, I, len == 10 ? AGX3_CMPSEL10 : AGX3_CMPSEL14,
               len == 10 ? T_CMPSEL : T_CMPSEL14);
      a3_set(a, CMPSEL_CC, cc);
      a3_set(a, 1, a3_dst(a, 1, I));
      a3_set(a, 2, a3_cmp_src(a, 2, I->src[0], integer, I->icond));
      a3_set(a, 3, a3_cmp_src(a, 3, I->src[1], integer, I->icond));
      a3_set(a, 4, a3_src(a, 4, I->src[2], sel_int));
      a3_set(a, 5, a3_src(a, 5, I->src[3], sel_int));

      if (len == 14 || a3_check(a, out, false))
         break;
   }

   a3_emit(a, emission);
}

/* iadd: D = A + (B << shift), isub for a negated B; 64-bit adds have no
 * shift */
static void
a3_iadd_op(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   agx_index srcs[2] = {I->src[0], I->src[1]};
   bool sub = srcs[1].neg;
   srcs[1].neg = false;

   if (srcs[0].neg)
      a3_fail(a, "iadd with a negated first source");

   if (I->dest[0].size == AGX_SIZE_64) {
      if (I->shift)
         a3_fail(a, "64-bit iadd with a shift");

      a3_alu(a, I, sub ? &a3_isub64 : &a3_iadd64, srcs, emission);
   } else if (I->shift) {
      if (I->shift > 4 || I->saturate)
         a3_fail(a, "iadd shift form not supported");

      const struct a3_alu *d = sub ? &a3_isub_sh : &a3_iadd_sh;
      a3_begin(a, I, d->instr, d->tmpl);
      a3_set(a, 0, a3_dst(a, 0, I));
      a3_set(a, 3, a3_ext_src(a, 3, srcs[0]));
      a3_set(a, 4, a3_ext_src(a, 4, srcs[1]));
      a3_set(a, IADD_SHIFT, I->shift & 3);
      a3_vt(a, 1);
      a3_vt(a, 2);
      a3_emit(a, emission);
   } else {
      a3_alu(a, I, sub ? &a3_isub : &a3_iadd, srcs, emission);
   }
}

/* convert: src[0] is the G13 mode, src[1] the value */
/* pack_unorm: the mode, the 16-bit destination and the two float sources
 * (AGX3.xml's pack_unorm). The sources' sizes share bits 73 and 75 with the
 * mode and the destination, so the template is Apple's encoding of the
 * sources' size, and the IR's mode replaces the mode's bits 77:79 alone. */
static void
a3_pack_unorm(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->dest[0].size != AGX_SIZE_16)
      a3_fail(a, "pack_unorm's destination is not 16-bit");

   if (I->src[0].size != I->src[1].size)
      a3_fail(a, "pack_unorm's sources differ in size");

   a3_begin(a, I, AGX3_PACK_UNORM,
            I->src[0].size == AGX_SIZE_32 ? T_PACK_32 : T_PACK_16);
   a3_set(a, 0, (a->ops[0] & ~BITFIELD64_MASK(3)) | I->pack_mode);
   a3_set(a, 2, a3_src(a, 2, I->src[0], false));
   a3_set(a, 3, a3_src(a, 3, I->src[1], false));

   /* The destination's general register case (its fourth: bit 9 set), whose
    * bits 10 and 11 carry the second source's bits 73 and 75, as Apple's
    * encodings hold them; the first case ("one element") holds them clear */
   if (I->dest[0].type != AGX_INDEX_REGISTER)
      a3_fail(a, "pack_unorm's destination is not a register");

   const struct agx3_case *c = a->spec->cases + a->spec->case_start[1] + 3;
   assert(a->spec->ncases[1] > 3 && c->kind == A3_REG);
   struct agx3_reg r = {
      .index = I->dest[0].value >> 1,
      .half = I->dest[0].value & 1,
   };
   uint64_t v = a3_fix_carry(a, 1, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select pack_unorm's destination");

   a3_set(a, 1, v);
   a3_emit(a, emission);
}

/* unpack_unorm: the mode, the destination (two 16-bit floats, the halves of
 * a 32-bit register, or two 32-bit floats, a 64-bit pair) and the source, 16
 * bits for the 8-bit modes, the two halves of a 32-bit register for rg16snorm
 * and rg16unorm (AGX3.xml's unpack_unorm; Apple's unpack rg16snorm,
 * $r14_r15, ^r12l_r12h). The mode's bit 3 is the destination's count, so the
 * IR's mode replaces its bits 60:62 alone; the destination's case of two
 * 16-bit values is its second, of two 32-bit values its fourth (bit 50,
 * size32). */
static void
a3_unpack_unorm(struct a3 *a, const agx_instr *I,
                struct util_dynarray *emission)
{
   bool size32 = I->dest[0].size == AGX_SIZE_64;
   bool rg16 = I->pack_mode == AGX_PACK_MODE_RG16SNORM ||
               I->pack_mode == AGX_PACK_MODE_RG16UNORM;

   if ((I->dest[0].size != AGX_SIZE_32 && !size32) || (rg16 && !size32) ||
       I->src[0].size != (rg16 ? AGX_SIZE_32 : AGX_SIZE_16) ||
       I->dest[0].type != AGX_INDEX_REGISTER)
      a3_fail(a, "unpack_unorm's operands are not a 32- or 64-bit and a "
                 "16-bit register, or a 64-bit and a 32-bit one for rg16");

   a3_begin(a, I, AGX3_UNPACK_UNORM, T_UNPACK);
   a3_set(a, 0, (a->ops[0] & ~BITFIELD64_MASK(3)) | I->pack_mode);

   if (rg16) {
      /* the source's case of two halves, its second (bit 10, count 2), a
       * 32-bit register's number as the destination's below */
      const struct agx3_case *sc = a->spec->cases + a->spec->case_start[2] + 1;
      assert(a->spec->ncases[2] > 1 && sc->kind == A3_REG);
      struct agx3_reg sr = {
         .index = I->src[0].value >> 2,
         .half = (I->src[0].value >> 1) & 1,
      };
      uint64_t sv = a3_fix_carry(a, 2, sc, agx3_reg_value(sc, &sr));
      if (sv == UINT64_MAX)
         a3_fail(a, "no carry bits select unpack_unorm's source");

      a3_set(a, 2, sv);
   } else {
      a3_set(a, 2, a3_reg(a, 2, I->src[0], 0, 0, 0));
   }

   const struct agx3_case *c =
      a->spec->cases + a->spec->case_start[1] + (size32 ? 3 : 1);
   assert(a->spec->ncases[1] > (size32 ? 3 : 1) && c->kind == A3_REG);
   /* the field holds the first 32-bit register's number (base = dense << 1
    * halves): a 16-bit case's dense value of index and half, a 32-bit case's
    * index */
   struct agx3_reg r = {
      .index = I->dest[0].value >> (size32 ? 1 : 2),
      .half = size32 ? 0 : (I->dest[0].value >> 1) & 1,
   };
   uint64_t v = a3_fix_carry(a, 1, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select unpack_unorm's destination");

   a3_set(a, 1, v);
   a3_emit(a, emission);
}

/* unpack_float: the mode (bits 49:50 and 58, which the destination's case
 * bits 10:12 repeat), the destination, four 32-bit floats for
 * rgb10a2_unorm_to_float (its second case: size32, count 4) or three for
 * rg11b10f_to_float (its third: count 3, the mode's bit 0 its carry), at an
 * even 32-bit register, and a 32-bit source (AGX3.xml's unpack_float) */
static void
a3_unpack_float(struct a3 *a, const agx_instr *I,
                struct util_dynarray *emission)
{
   bool rgb10a2 =
      I->unpack_float_mode == AGX_UNPACK_FLOAT_MODE_RGB10A2_UNORM_TO_FLOAT;

   if (I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != (rgb10a2 ? 4 : 3) ||
       I->dest[0].type != AGX_INDEX_REGISTER || (I->dest[0].value & 3) ||
       I->src[0].size != AGX_SIZE_32)
      a3_fail(a, "unpack_float's operands are not a 32-bit vector at an even "
                 "register and a 32-bit source");

   a3_begin(a, I, AGX3_UNPACK_FLOAT, T_UNPACK_FLOAT);
   a3_set(a, 0, I->unpack_float_mode);
   a3_set(a, 2, a3_reg(a, 2, I->src[0], 0, 0, 0));

   const struct agx3_case *c =
      a->spec->cases + a->spec->case_start[1] + (rgb10a2 ? 1 : 2);
   assert(a->spec->ncases[1] > 2 && c->kind == A3_REG);
   struct agx3_reg r = {.index = I->dest[0].value >> 1};
   uint64_t v = a3_fix_carry(a, 1, c, agx3_reg_value(c, &r));
   if (v == UINT64_MAX)
      a3_fail(a, "no carry bits select unpack_float's destination");

   a3_set(a, 1, v);
   a3_emit(a, emission);
}

/* pack_float: the destination, the three channels and the fourth (alpha, which
 * rg11b10f ignores), whose operand's bits 17:18 are the mode's 107:108: the
 * mode goes in first and the fourth source's case keeps those bits
 * (AGX3.xml's pack_float) */
static void
a3_pack_float(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->dest[0].size != AGX_SIZE_32)
      a3_fail(a, "pack_float's destination is not 32-bit");

   /* Apple's form of each mode: its bits outside the operands (the fourth
    * source's carry bits among them) are Apple's */
   a3_begin(a, I, AGX3_PACK_FLOAT,
            I->pack_float_mode == AGX_PACK_FLOAT_MODE_RG11B10F
               ? T_PACK_FLOAT_RG11B10F
               : T_PACK_FLOAT);

   /* The mode first: the fourth source's bits 17:18 are the mode's, which its
    * case's carry bits then keep (rg11b10f's mode 1 sets bit 17). */
   a3_set(a, 0, I->pack_float_mode);
   a3_set(a, 1, a3_dst(a, 1, I));

   for (unsigned s = 0; s < 4; s++)
      a3_set(a, 2 + s, a3_src(a, 2 + s, I->src[s], false));

   a3_emit(a, emission);
}

static void
a3_convert(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   static const int8_t f2i[16] = {
      [0 ... 15] = -1,
      [AGX_CONVERT_F_TO_U16] = 4,
      [AGX_CONVERT_F_TO_S16] = 3,
      [AGX_CONVERT_F_TO_U32] = 0,
      [AGX_CONVERT_F_TO_S32] = 5,
   };
   static const int8_t i2f[16] = {
      [0 ... 15] = -1,
      [AGX_CONVERT_U8_TO_F] = 1,
      [AGX_CONVERT_S8_TO_F] = 3,
      [AGX_CONVERT_U16_TO_F] = 0,
      [AGX_CONVERT_S16_TO_F] = 2,
      [AGX_CONVERT_U32_TO_F] = 4,
      [AGX_CONVERT_S32_TO_F] = 6,
   };

   if (I->src[0].type != AGX_INDEX_IMMEDIATE || I->src[0].value > 15)
      a3_fail(a, "convert mode is not an immediate");

   unsigned mode = I->src[0].value;
   bool to_int = f2i[mode] >= 0;

   if (!to_int && i2f[mode] < 0)
      a3_fail(a, "convert mode not supported");

   a3_begin(a, I, to_int ? AGX3_CONVERT_F2I : AGX3_CONVERT_I2F,
            to_int ? T_F2I : T_I2F);
   a3_set(a, CONVERT_MODE, to_int ? f2i[mode] : i2f[mode]);
   a3_set(a, CONVERT_DST, a3_dst(a, CONVERT_DST, I));
   a3_set(a, CONVERT_SRC, a3_src(a, CONVERT_SRC, I->src[1], !to_int));
   if (!to_int)
      a3_set(a, CONVERT_RND, I->round == AGX_ROUND_RTZ ? 1 : 0);
   a3_vt(a, CONVERT_VT);
   a3_emit(a, emission);
}

static void
a3_mov_imm(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_MOV_IMM32, T_MOV_IMM32);
   a3_set(a, MOV_IMM_DST, a3_reg(a, MOV_IMM_DST, I->dest[0], 0, 0, 0));
   a3_set(a, MOV_IMM_IMM, (uint32_t)I->imm);
   a3_emit(a, emission);
}

static int a3_op_at_bit(const struct a3 *a, unsigned b);

static void
a3_mem(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool store = I->op == AGX_OPCODE_DEVICE_STORE;
   agx_index reg = store ? I->src[0] : I->dest[0];
   agx_index base = I->src[store ? 1 : 0];
   agx_index index = I->src[store ? 2 : 1];
   unsigned type = a3_mem_type(a, I->format);

   a3_begin(a, I, store ? AGX3_DEVICE_STORE : AGX3_DEVICE_LOAD,
            store ? T_STORE : T_LOAD);
   /* A store with g bit 0 set frees its source register: it reads 0 after
    * (boot #264). Apple's stores use g = 0. */
   a3_set(a, MEM_G, store ? 0 : I->scoreboard);
   a3_set(a, MEM_REG, a3_memreg(a, MEM_REG, reg, type, a3_mem_mask[I->mask]));
   a3_set(a, MEM_BASE, a3_membase(a, MEM_BASE, base));
   a3_set(a, MEM_INDEX, a3_memidx(a, MEM_INDEX, index));
   a3_set(a, MEM_SHIFT,
          a3_memshift(a, (I->shift & AGX_MEM_BYTE_SHIFT)
                            ? I->shift & ~AGX_MEM_BYTE_SHIFT
                            : I->shift + a3_format_shift(I->format)));
   if (I->imm > INT16_MAX)
      a3_fail(a, "memory offset out of range");
   a3_set(a, MEM_OFFSET, I->imm);
   if (!store) {
      /* q0 (bit 20): another load follows, set once it does
       * (agx3_mark_run), 1 without; q1 (bit 74): the base's last use, the
       * index's its own operand's */
      if (agx_g15_latency() & AGX_G15_LAT_BATCH)
         a3_set(a, a3_op_at_bit(a, 20), 0);
      if (agx_g15_latency() & AGX_G15_LAT_LASTUSE) {
         a3_set(a, a3_op_at_bit(a, 74),
                base.type == AGX_INDEX_REGISTER && base.discard);
      }
   }
   a3_emit(a, emission);
   if (!store)
      a3_emitted_read(a, emission);
}

/* The IR's local_load and local_atomic are synchronous; G15's ldtg and
 * atomictg deliver in a load group. They use group 2 (the scoreboard slots
 * are groups 3 and 4, agx3_assign_groups) and wait for it. */
#define A3_SYNC_G 2

static void
a3_wait(struct a3 *a, const agx_instr *I, unsigned g,
        struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_WAIT, T_WAIT);
   a3_set(a, WAIT_MASK, BITFIELD_BIT(g));
   a3_emit(a, emission);
}

/* A threadgroup memory base or index: a 16-bit register or uniform, or an
 * immediate (the IR's zero) */
static uint64_t
a3_tgsrc(struct a3 *a, unsigned op, agx_index idx)
{
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return a3_imm(a, op, idx.value, false);

   if (idx.size != AGX_SIZE_16)
      a3_fail(a, "threadgroup address is not 16-bit");

   return a3_reg(a, op, idx, 0, 0, 0);
}

/* local_load/local_store (ldtg/sttg): the IR's base is a byte address in a
 * 16-bit register (or zero) and its index zero, scaled by the format as on
 * device memory; or (AGX_G15_LAT=tgidx) the base zero and the index a 16-bit
 * register the instruction shifts by the IR's shift, in bytes 1-4. imm is a
 * constant byte offset the instruction adds (AGX_G15_LAT=tg:
 * agx_local_offset), as Apple's
 * `threadgroup_load 5, i32, xyzw, r15_r16_r17_r18, 0, 0, 3072`. */
static void
a3_local_mem(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool store = I->op == AGX_OPCODE_LOCAL_STORE;
   agx_index reg = store ? I->src[0] : I->dest[0];
   agx_index base = I->src[store ? 1 : 0];
   agx_index index = I->src[store ? 2 : 1];
   unsigned type = a3_mem_type(a, I->format);
   unsigned r = store ? STTG_REG : MEM_REG;

   a3_begin(a, I, store ? AGX3_THREADGROUP_STORE : AGX3_THREADGROUP_LOAD,
            store ? T_STTG : T_LDTG);
   if (!store)
      a3_set(a, MEM_G, A3_SYNC_G);
   a3_set(a, r, a3_memreg(a, r, reg, type, a3_mem_mask[I->mask]));
   a3_set(a, r + 1, a3_tgsrc(a, r + 1, base));
   a3_set(a, r + 2, a3_tgsrc(a, r + 2, index));
   /* an index of AGX_G15_LAT=tgidx's is shifted by the IR's byte shift
    * (1-4); the zero one of every other access by the format's, as before */
   a3_set(a, r + 3,
          a3_memshift(a, I->shift ? I->shift : a3_format_shift(I->format)));
   if (I->imm > INT16_MAX)
      a3_fail(a, "threadgroup offset out of range");
   a3_set(a, r + 4, I->imm);
   a3_emit(a, emission);

   if (!store && !I->g15_nosync)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* stack_load/stack_store (ldtps/sttps): the thread-private stack, which
 * the entry program's specTPR sizes (agx3_stack_size). The IR's offset in
 * bytes is the index (a register or a 16-bit immediate), unscaled: the
 * index shift stays 0, as in the corpus's ldtps through a byte pointer
 * (Apple's stack kernel scales an element index by 4 instead). 32-bit data
 * moves as 16-bit halves, as in every ldtps/sttps of Apple's, so one
 * instruction moves at most two 32-bit components: NIR splits wider
 * scratch accesses (mem_access_size_align_cb) and a wider spill, whose
 * offset is an immediate, is split here. A load delivers in its
 * scoreboard's group; a store keeps its data register (lu clear).
 * vkcompute's stk set passes on the hardware. */
static void a3_stack_reg(struct a3 *a, const agx_instr *I,
                         struct util_dynarray *emission);

static void
a3_stack_mem(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->g15_st) {
      a3_stack_reg(a, I, emission);
      return;
   }

   bool store = I->op == AGX_OPCODE_STACK_STORE;
   agx_index reg = store ? I->src[0] : I->dest[0];
   agx_index offset = I->src[store ? 1 : 0];
   bool halves = I->format == AGX_FORMAT_I32;
   unsigned type = a3_mem_type(a, halves ? AGX_FORMAT_I16 : I->format);
   unsigned comps = util_last_bit(I->mask);
   unsigned step = halves ? 2 : 4;

   if (I->mask != BITFIELD_MASK(comps))
      a3_fail(a, "stack access mask is not contiguous");

   for (unsigned c = 0; c < comps; c += step) {
      unsigned n = MIN2(comps - c, step);
      agx_index r = reg;
      r.value += halves ? 2 * c : c;

      a3_begin(a, I, store ? AGX3_STTPS : AGX3_LDTPS,
               store ? T_STTPS : T_LDTPS);
      if (!store)
         a3_set(a, TPS_G, I->scoreboard);
      a3_set(a, TPS_REG,
             a3_memreg(a, TPS_REG, r, type,
                       a3_mem_mask[BITFIELD_MASK(halves ? 2 * n : n)]));

      if (offset.type == AGX_INDEX_IMMEDIATE) {
         unsigned bytes = c * (halves ? 4 : agx_size_align_16(r.size) * 2);
         a3_set(a, TPS_INDEX,
                a3_imm(a, TPS_INDEX, offset.value + bytes, false));
      } else if (c == 0) {
         a3_set(a, TPS_INDEX,
                a3_reg(a, TPS_INDEX, offset, 0, BITFIELD_BIT(A3_SX), 0));
      } else {
         a3_fail(a, "wide stack access at a register offset");
      }

      a3_set(a, TPS_OFFSET, 0);
      a3_emit(a, emission);
   }
}

/* AGX_G15_SPILL=st: a spill or fill (agx_lower_spill, g15_st) through the
 * stack registers, as Apple's compiler spills (D3DMetal's Cyberpunk 2077
 * shaders: `mov stN, ^rM, group G` and `get_stack G, G, rM, stN`; work
 * notes, macprof). stN is the stack word at the spill's byte offset / 4: the
 * slots past the scratch, where sttps would have put them (whether the stack
 * registers and the stack name the same memory is not known, so a shader's
 * spills all take one way, and the specTPR's count covers both). A write to a
 * stack register is asynchronous: the destination group of an ALU write to st
 * or cr is a real group (AGX3.xml's vgroup), and Apple waits for it before a
 * get_stack of the register (its full-size CS: `mov st0, ^r3, group 1`, then
 * `get_stack 1, 5, r3, st0, wait 1`). Spills write in A3_SPILL_G, which
 * nothing else uses, and a fill's first get_stack waits for it in its own wait
 * field where a spill to its slot may still be in flight (agx3_wait_spills);
 * a fill delivers in its scoreboard's group (q the same, Apple's usual
 * form), as ldtps does, and keeps the register (no lu: a slot is filled again).
 * One word, or one 16-bit half, an instruction. */
#define A3_SPILL_G 5

static void
a3_stack_reg(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool store = I->op == AGX_OPCODE_STACK_STORE;
   agx_index reg = store ? I->src[0] : I->dest[0];
   agx_index offset = I->src[store ? 1 : 0];
   bool wide = I->format == AGX_FORMAT_I32;
   enum agx_size size = wide ? AGX_SIZE_32 : AGX_SIZE_16;
   unsigned step = wide ? 2 : 1, comps = util_last_bit(I->mask);

   if (offset.type != AGX_INDEX_IMMEDIATE)
      a3_fail(a, "stack register at a register offset");
   if (I->mask != BITFIELD_MASK(comps))
      a3_fail(a, "stack access mask is not contiguous");
   if (I->format != AGX_FORMAT_I32 && I->format != AGX_FORMAT_I16)
      a3_fail(a, "stack register format");
   if (offset.value & (wide ? 3 : 1))
      a3_fail(a, "stack register offset not aligned");

   for (unsigned c = 0; c < comps; c++) {
      agx_index r = reg;
      r.value += step * c;
      r.size = size;
      r.channels_m1 = 0;
      r.abs = r.neg = false;

      /* The value's halves in the stack */
      unsigned pos = offset.value / 2 + step * c;

      if (store) {
         a3_begin(a, I, AGX3_MOV10, T_ZERO10);
         a3_set(a, MOV_DST,
                a3_stack_sized(a, MOV_DST, pos / 2, pos & 1, size));
         a3_set(a, MOV_SRC,
                a3_reg(a, MOV_SRC, r, 0, BITFIELD_BIT(A3_SX), 0));

         /* The group shares the destination's kind bits */
         uint64_t held, mask = a3_shared(a, MOV_GROUP, &held);
         a3_set(a, MOV_GROUP, (A3_SPILL_G & ~mask) | held);
      } else {
         a3_begin(a, I, AGX3_GET_STACK, T_GET_STACK);
         a3_set(a, GET_STACK_G, I->scoreboard);
         a3_set(a, GET_STACK_Q, I->scoreboard);
         a3_set(a, GET_STACK_DST, a3_reg(a, GET_STACK_DST, r, 0, 0, 0));
         a3_set(a, GET_STACK_SRC,
                a3_stack_sized(a, GET_STACK_SRC, pos / 2, pos & 1, size));
         a3_set(a, GET_STACK_WAIT,
                c == 0 && I->g15_st_wait ? BITFIELD_BIT(A3_SPILL_G) : 0);
      }

      a3_emit(a, emission);
   }
}

/* The IR's atomic operations (G13's numbering, which Apple's compiler also
 * uses: the low 4 bits of its memory flags operand) to the hardware's code,
 * Apple's table. Its 11 is fp32 add, code 3 (on the hardware: exact sums);
 * G15C has it on device memory only (fp32-atomicdev, no fp32-atomictg). */
static unsigned
a3_atomic_op(const struct a3 *a, enum agx_atomic_opc op)
{
   static const uint8_t hw[] = {
      [AGX_ATOMIC_OPC_ADD] = 0,   [AGX_ATOMIC_OPC_SUB] = 11,
      [AGX_ATOMIC_OPC_XCHG] = 14, [AGX_ATOMIC_OPC_CMPXCHG] = 2,
      [AGX_ATOMIC_OPC_UMIN] = 13, [AGX_ATOMIC_OPC_IMIN] = 5,
      [AGX_ATOMIC_OPC_UMAX] = 12, [AGX_ATOMIC_OPC_IMAX] = 4,
      [AGX_ATOMIC_OPC_AND] = 1,   [AGX_ATOMIC_OPC_OR] = 6,
      [AGX_ATOMIC_OPC_XOR] = 15,  [AGX_ATOMIC_OPC_FADD] = 3,
   };

   if (op >= ARRAY_SIZE(hw))
      a3_fail(a, "atomic operation not mapped");

   return hw[op];
}

/* An atomic's data: a 32-bit register; cmpxchg's is a vector of two (the
 * new value, then the compared one, as on G13) in consecutive registers,
 * encoded by the first */
static uint64_t
a3_atomic_data(struct a3 *a, unsigned op, agx_index value)
{
   if (value.size != AGX_SIZE_32)
      a3_fail(a, "64-bit atomics not supported");

   return a3_reg(a, op, value, 0, 0, 0);
}

/* local_atomic (atomictg): the result in a load group (its field is the
 * group + 1, 0 for none), the base a byte address */
static void
a3_local_atomic(struct a3 *a, const agx_instr *I,
                struct util_dynarray *emission)
{
   bool result = !agx_is_null(I->dest[0]);

   a3_begin(a, I, AGX3_THREADGROUP_ATOMIC, T_ATG);
   if (I->atomic_opc == AGX_ATOMIC_OPC_FADD)
      a3_fail(a, "no threadgroup float atomics");
   a3_set(a, ATG_G, result ? A3_SYNC_G + 1 : 0);
   a3_set(a, ATG_DST, result ? a3_reg(a, ATG_DST, I->dest[0], 0, 0, 0) : 0);
   a3_set(a, ATG_DATA, a3_atomic_data(a, ATG_DATA, I->src[0]));
   a3_set(a, ATG_BASE, a3_tgsrc(a, ATG_BASE, I->src[1]));
   a3_set(a, ATG_INDEX, a3_tgsrc(a, ATG_INDEX, I->src[2]));
   a3_set(a, ATG_OP, a3_atomic_op(a, I->atomic_opc));
   a3_set(a, ATG_SHIFT, a3_memshift(a, 2));
   a3_set(a, ATG_OFFSET, 0);
   a3_emit(a, emission);

   if (result)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* atomic (atomicdev). The index counts 32-bit elements. G15 returns a
 * device atomic's result only to a stack register: the result goes to the
 * stack word after the shader's scratch in group 2 (the result form's
 * operands are the other form's after g and the destination), get_stack
 * waits for it and copies it to the destination in group 2 (its source
 * tagged with the atomic's group, as Apple's compiler tags a pending
 * source: q), then a wait. The entry program allocates the stack
 * (agx3_stack_size). */
static unsigned
a3_atomic_stack(unsigned scratch_B)
{
   return DIV_ROUND_UP(scratch_B, 4);
}

/* atomic's 64-bit form (device_atomic64): max and min without a result, the
 * data a register pair, the index in 64-bit elements (compute-program.md:
 * Metal emits nothing else; with a result it is not run) */
static void
a3_atomic64(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   unsigned op = 0;

   switch (I->atomic_opc) {
   case AGX_ATOMIC_OPC_IMAX:
      op = 0;
      break;
   case AGX_ATOMIC_OPC_IMIN:
      op = 1;
      break;
   case AGX_ATOMIC_OPC_UMAX:
      op = 2;
      break;
   case AGX_ATOMIC_OPC_UMIN:
      op = 3;
      break;
   default:
      a3_fail(a, "no 64-bit atomic but max and min");
   }

   if (!agx_is_null(I->dest[0]))
      a3_fail(a, "a 64-bit atomic returns nothing");

   a3_begin(a, I, AGX3_DEVICE_ATOMIC64, T_ADEV64);
   a3_set(a, ADEV_DATA, a3_reg(a, ADEV_DATA, I->src[0], 0, 0, 0));
   a3_set(a, ADEV_BASE, a3_membase(a, ADEV_BASE, I->src[1]));
   a3_set(a, ADEV_INDEX, a3_memidx(a, ADEV_INDEX, I->src[2]));
   a3_set(a, ADEV_OP, op);
   a3_set(a, ADEV_SHIFT, a3_memshift(a, 3));
   a3_set(a, ADEV_OFFSET, 0);
   a3_emit(a, emission);
}

static void
a3_atomic(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool result = !agx_is_null(I->dest[0]);
   unsigned o = result ? 2 : 0;

   if (I->src[0].size == AGX_SIZE_64) {
      a3_atomic64(a, I, emission);
      return;
   }

   if (result) {
      a3_begin(a, I, AGX3_DEVICE_ATOMIC_RET, T_ADEV_RET);
      a3_set(a, ADEV_RET_G, A3_SYNC_G + 1);
      a3_set(a, ADEV_RET_DST,
             a3_stack(a, ADEV_RET_DST, a3_atomic_stack(a->scratch_B), 0));
   } else {
      a3_begin(a, I, AGX3_DEVICE_ATOMIC, T_ADEV);
   }

   a3_set(a, o + ADEV_DATA, a3_atomic_data(a, o + ADEV_DATA, I->src[0]));
   a3_set(a, o + ADEV_BASE, a3_membase(a, o + ADEV_BASE, I->src[1]));
   a3_set(a, o + ADEV_INDEX, a3_memidx(a, o + ADEV_INDEX, I->src[2]));
   a3_set(a, o + ADEV_OP, a3_atomic_op(a, I->atomic_opc));
   a3_set(a, o + ADEV_SHIFT, a3_memshift(a, 2));
   a3_set(a, o + ADEV_OFFSET, 0);
   a3_emit(a, emission);

   if (!result)
      return;

   a3_begin(a, I, AGX3_GET_STACK, T_GET_STACK);
   a3_set(a, GET_STACK_G, A3_SYNC_G);
   a3_set(a, GET_STACK_Q, A3_SYNC_G);
   a3_set(a, GET_STACK_DST, a3_reg(a, GET_STACK_DST, I->dest[0], 0, 0, 0));
   a3_set(a, GET_STACK_SRC,
          a3_stack(a, GET_STACK_SRC, a3_atomic_stack(a->scratch_B),
                   BITFIELD_BIT(A3_LU)));
   a3_set(a, GET_STACK_WAIT, BITFIELD_BIT(A3_SYNC_G));
   a3_emit(a, emission);

   a3_wait(a, I, A3_SYNC_G, emission);
}

static uint64_t a3_src9(struct a3 *a, unsigned op, agx_index idx);

/* The texture instructions' result masks (texture.md): Apple's 4-bit code
 * for each IR mask (x = 1, y = 2, z = 4, w = 8), 0xff for none */
static const uint8_t a3_tex_mask[16] = {
   0xff, 0, 1, 5, 2, 8, 9, 6, 3, 4, 10, 13, 11, 12, 14, 7,
};

/* A texture table's pair, as the instruction names it: n for u(2n):u(2n+1),
 * or for r(2n):r(2n+1) with bit 83 (the texture's) or 82 (the sampler's) set
 * (texture.md), so the table base must be a 64-bit uniform below u32 or a
 * 64-bit register below r32 */
static unsigned
a3_tex_pair(struct a3 *a, agx_index base)
{
   if ((base.type != AGX_INDEX_UNIFORM && base.type != AGX_INDEX_REGISTER) ||
       base.size != AGX_SIZE_64 || (base.value & 3) || base.value >= 64)
      a3_fail(a, "texture table base is not a pair below u32 or r32");

   return base.value >> 2;
}

/* The operand of the current instruction that is the single bit b, or -1 */
static int
a3_op_at_bit(const struct a3 *a, unsigned b)
{
   const struct agx3_pack_spec *s = a->spec;

   for (unsigned op = 0; op < s->nops; op++) {
      if (s->op_start[op + 1] == s->op_start[op] + 1 &&
          s->fields[s->op_start[op]].start == b &&
          s->fields[s->op_start[op]].size == 1)
         return op;
   }

   return -1;
}

/* A texture or sampler index: an immediate, or a 16-bit register of the
 * low 64 (the field counts halves, boot #323); a 32-bit register is read as
 * its low half */
static uint64_t
a3_tex_index(struct a3 *a, unsigned op, enum a3_kind kind, agx_index idx)
{
   if (idx.type == AGX_INDEX_IMMEDIATE) {
      if (idx.value >= 256)
         a3_fail(a, "texture or sampler index immediate out of range");
      return a3_kind_value(a, op, kind, idx.value, 0);
   }

   /* AGX_G15_TEXOPS=uidx: a 64-bit preamble slot below u64 whose high word is
    * zero, read as its low word, the 32-bit uniform form Apple's heap
    * indices take (AGX3.xml's ts: the size bit is in the 20-byte form; the
    * 14-byte form's 16-bit read dropped a wide index's high bits) */
   if (idx.type == AGX_INDEX_UNIFORM) {
      if (idx.size != AGX_SIZE_64 || (idx.value & 3) || idx.value + 4 > 128)
         a3_fail(a, "texture or sampler index uniform not a 64-bit slot below u64");

      idx.size = AGX_SIZE_32;
      return a3_reg(a, op, idx, 0, 0, 0);
   }

   if (idx.type != AGX_INDEX_REGISTER || idx.size > AGX_SIZE_32 ||
       idx.value >= 128)
      a3_fail(a, "texture or sampler index is not a register below r64");

   idx.size = AGX_SIZE_16;
   return a3_reg(a, op, idx, 0, 0, 0);
}

/* The texture instruction of each form for each IR dimension (AGX3.xml: bits
 * 48:63 code the LOD mode, the dimension and the array kind, from libLLVM
 * 32023's smp tree). AGX3_NUM_INSTRS where the tree has none: 1D and
 * multisampled textures have no level, so they sample at the automatic LOD
 * and fetch without a level only. */
#define A3_NONE AGX3_NUM_INSTRS
static const enum agx3_instr a3_tex_l0[] = {
   [AGX_DIM_1D] = A3_NONE,
   [AGX_DIM_1D_ARRAY] = A3_NONE,
   [AGX_DIM_2D] = AGX3_TEXTURE_SAMPLE,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_SAMPLE_2D_ARRAY,
   [AGX_DIM_2D_MS] = A3_NONE,
   [AGX_DIM_3D] = AGX3_TEXTURE_SAMPLE_3D,
   [AGX_DIM_CUBE] = AGX3_TEXTURE_SAMPLE_CUBE,
   [AGX_DIM_CUBE_ARRAY] = AGX3_TEXTURE_SAMPLE_CUBE_ARRAY,
   [AGX_DIM_2D_MS_ARRAY] = A3_NONE,
};

static const enum agx3_instr a3_tex_auto[] = {
   [AGX_DIM_1D] = AGX3_TEXTURE_SAMPLE_AUTO_1D,
   [AGX_DIM_1D_ARRAY] = AGX3_TEXTURE_SAMPLE_AUTO_1D_ARRAY,
   [AGX_DIM_2D] = AGX3_TEXTURE_SAMPLE_AUTO,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_SAMPLE_AUTO_2D_ARRAY,
   [AGX_DIM_2D_MS] = AGX3_TEXTURE_SAMPLE_AUTO_2D_MS,
   [AGX_DIM_3D] = AGX3_TEXTURE_SAMPLE_AUTO_3D,
   [AGX_DIM_CUBE] = AGX3_TEXTURE_SAMPLE_AUTO_CUBE,
   [AGX_DIM_CUBE_ARRAY] = AGX3_TEXTURE_SAMPLE_AUTO_CUBE_ARRAY,
   [AGX_DIM_2D_MS_ARRAY] = AGX3_TEXTURE_SAMPLE_AUTO_2D_MS_ARRAY,
};

static const enum agx3_instr a3_tex_load[] = {
   [AGX_DIM_1D] = A3_NONE,
   [AGX_DIM_1D_ARRAY] = A3_NONE,
   [AGX_DIM_2D] = AGX3_TEXTURE_LOAD,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_LOAD_2D_ARRAY,
   [AGX_DIM_2D_MS] = A3_NONE,
   [AGX_DIM_3D] = AGX3_TEXTURE_LOAD_3D,
   [AGX_DIM_CUBE] = AGX3_TEXTURE_LOAD_CUBE,
   [AGX_DIM_CUBE_ARRAY] = AGX3_TEXTURE_LOAD_CUBE_ARRAY,
   [AGX_DIM_2D_MS_ARRAY] = A3_NONE,
};

static const enum agx3_instr a3_tex_load_nolod[] = {
   [AGX_DIM_1D] = AGX3_TEXTURE_LOAD_NOLOD_1D,
   [AGX_DIM_1D_ARRAY] = AGX3_TEXTURE_LOAD_NOLOD_1D_ARRAY,
   [AGX_DIM_2D] = AGX3_TEXTURE_LOAD_NOLOD,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_LOAD_NOLOD_2D_ARRAY,
   [AGX_DIM_2D_MS] = AGX3_TEXTURE_LOAD_NOLOD_2D_MS,
   [AGX_DIM_3D] = AGX3_TEXTURE_LOAD_NOLOD_3D,
   [AGX_DIM_CUBE] = AGX3_TEXTURE_LOAD_NOLOD_CUBE,
   [AGX_DIM_CUBE_ARRAY] = AGX3_TEXTURE_LOAD_NOLOD_CUBE_ARRAY,
   [AGX_DIM_2D_MS_ARRAY] = AGX3_TEXTURE_LOAD_NOLOD_2D_MS_ARRAY,
};

/* With F42's constant texel offset (auto LOD, level 0, a fetch's level) */
static const enum agx3_instr a3_tex_offset[] = {
   [AGX_DIM_2D] = AGX3_TEXTURE_SAMPLE_OFFSET,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_SAMPLE_OFFSET_2D_ARRAY,
   [AGX_DIM_3D] = AGX3_TEXTURE_SAMPLE_OFFSET_3D,
};

static const enum agx3_instr a3_tex_l0_offset[] = {
   [AGX_DIM_2D] = AGX3_TEXTURE_SAMPLE_L0_OFFSET,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_SAMPLE_L0_OFFSET_2D_ARRAY,
   [AGX_DIM_3D] = AGX3_TEXTURE_SAMPLE_L0_OFFSET_3D,
};

static const enum agx3_instr a3_tex_load_offset[] = {
   [AGX_DIM_2D] = AGX3_TEXTURE_LOAD_OFFSET,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_LOAD_OFFSET_2D_ARRAY,
   [AGX_DIM_3D] = AGX3_TEXTURE_LOAD_OFFSET_3D,
};

/* Gathers, at the automatic LOD (Apple's gather has no LOD operand) */
static const enum agx3_instr a3_tex_gather[] = {
   [AGX_DIM_2D] = AGX3_TEXTURE_GATHER,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_GATHER_2D_ARRAY,
};

static const enum agx3_instr a3_tex_gather_offset[] = {
   [AGX_DIM_2D] = AGX3_TEXTURE_GATHER_OFFSET,
   [AGX_DIM_2D_ARRAY] = AGX3_TEXTURE_GATHER_OFFSET_2D_ARRAY,
};

/* The mode codes (bits 48:63; 48:58 with F28, whose immediate is then 0) of
 * texture_sample_mode, texture_gather_mode and texture_load_mode, generated
 * from libLLVM 32023's smp encoder tree (instruction 180: the LOD mode f139,
 * the offset kind f141, the compare f143, the dimension f76, the array kind
 * f77 = 2, a register; a gather takes its sample form's code). Indexed by the
 * dimension, sample or fetch, the LOD form (enum a3_tex_lod), the offset kind
 * (none, F42's immediate, the LOD word) and the compare; A3_NO_CODE where the
 * tree has none. */
enum a3_tex_lod {
   A3_LOD_AUTO,
   A3_LOD_BIAS_F28,
   A3_LOD_LEVEL_F28,
   A3_LOD_BIAS_WORD,
   A3_LOD_LEVEL_WORD,
   A3_LOD_GRAD,
};

#define A3_NO_CODE 0xffff
#define N          A3_NO_CODE
static const uint16_t a3_tex_code[AGX_DIM_CUBE_ARRAY + 1][2][6][3][2] =
   {
      [AGX_DIM_2D] =
         {
            {{{0, 32}, {513, 545}, {64, 96}},
             {{7, 39}, {779, 811}, {71, 103}},
             {{9, 41}, {539, 571}, {73, 105}},
             {{4, 36}, {641, 673}, {68, 100}},
             {{256, 288}, {529, 561}, {320, 352}},
             {{260, 292}, {521, 553}, {324, 356}}},
            {{{1152, N}, {649, N}, {1216, N}},
             {{N, N}, {N, N}, {N, N}},
             {{279, N}, {515, N}, {343, N}},
             {{N, N}, {N, N}, {N, N}},
             {{9344, N}, {713, N}, {9408, N}},
             {{N, N}, {N, N}, {N, N}}},
         },
      [AGX_DIM_2D_ARRAY] =
         {
            {{{1024, 1056}, {769, 801}, {1088, 1120}},
             {{263, 295}, {843, 875}, {327, 359}},
             {{265, 297}, {603, 635}, {329, 361}},
             {{8, 40}, {897, 929}, {72, 104}},
             {{264, 296}, {593, 625}, {328, 360}},
             {{268, 300}, {777, 809}, {332, 364}}},
            {{{1184, N}, {905, N}, {1248, N}},
             {{N, N}, {N, N}, {N, N}},
             {{407, N}, {579, N}, {471, N}},
             {{N, N}, {N, N}, {N, N}},
             {{9376, N}, {969, N}, {9440, N}},
             {{N, N}, {N, N}, {N, N}}},
         },
      [AGX_DIM_3D] =
         {
            {{{384, N}, {657, N}, {416, N}},
             {{59, N}, {661, N}, {187, N}},
             {{57, N}, {917, N}, {185, N}},
             {{400, N}, {665, N}, {436, N}},
             {{8584, N}, {537, N}, {8616, N}},
             {{412, N}, {793, N}, {444, N}}},
            {{{388, N}, {785, N}, {420, N}},
             {{N, N}, {N, N}, {N, N}},
             {{121, N}, {899, N}, {249, N}},
             {{N, N}, {N, N}, {N, N}},
             {{408, N}, {601, N}, {440, N}},
             {{N, N}, {N, N}, {N, N}}},
         },
      [AGX_DIM_CUBE] =
         {
            {{{16, 48}, {N, N}, {N, N}},
             {{273, 305}, {N, N}, {N, N}},
             {{19, 51}, {N, N}, {N, N}},
             {{20, 52}, {N, N}, {N, N}},
             {{768, 800}, {N, N}, {832, 864}},
             {{772, 804}, {N, N}, {836, 868}}},
            {{{4224, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}},
             {{311, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}},
             {{12416, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}}},
         },
      [AGX_DIM_CUBE_ARRAY] =
         {
            {{{1040, 1072}, {N, N}, {N, N}},
             {{401, 433}, {N, N}, {N, N}},
             {{83, 115}, {N, N}, {N, N}},
             {{24, 56}, {N, N}, {N, N}},
             {{776, 808}, {N, N}, {840, 872}},
             {{780, 812}, {N, N}, {844, 876}}},
            {{{4256, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}},
             {{375, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}},
             {{12448, N}, {N, N}, {N, N}},
             {{N, N}, {N, N}, {N, N}}},
         },
};

/* The mode codes with a minimum LOD in the LOD word (the min-LOD kind f140 =
 * 2; AGX_G15_MINLOD=hw), from the same tree: indexed by the dimension, the
 * LOD form (a bias in the LOD word, gradients), the offset kind and the
 * compare. The tree has no compare with an array's bias and minimum, nor a
 * 3D bias and minimum with an offset in the LOD word. Cubes (788 a cube's
 * gradients, 2068 its bias) are not taken: Mesa samples them at an explicit
 * LOD when they have a minimum (cube_min_lod_to_txd). */
static const uint16_t a3_tex_code_minlod[AGX_DIM_3D + 1][2][3][2] = {
   [AGX_DIM_2D] = {{{2052, 2084}, {705, 737}, {2116, 2148}},
                   {{276, 308}, {585, 617}, {340, 372}}},
   [AGX_DIM_2D_ARRAY] = {{{12, N}, {961, N}, {76, N}},
                         {{284, 316}, {841, 873}, {348, 380}}},
   [AGX_DIM_3D] = {{{8592, N}, {729, N}, {N, N}},
                   {{8604, N}, {857, N}, {8636, N}}},
};

/* A 2D array's bias and minimum with an immediate layer (the array kind f77 =
 * 1, the layer F28's immediate, here 0; AGX_G15_MINLOD's imm): by the offset
 * kind and the compare, from the same tree. Apple's D3DMetal shaders in
 * Cyberpunk read every texture so, layer 0 (397 after a pack_smpir mode 8,
 * the 2D's word; macOS 27.2.1's cache). */
static const uint16_t a3_tex_code_minlod_imm[3][2] = {
   {397, 429}, {987, 1019}, {461, 493}};

/* A 2D array's layer 0 as F28's immediate, not in the coordinates
 * (AGX_G15_TEXOPS=layer0), by the LOD form and the compare, from the same tree:
 * the level or the bias that F28 holds without a layer is F42's, an immediate
 * or (bit 74) a uniform, in q5.6. 653 and 143 are Apple's explicit levels in
 * Cyberpunk's compute shaders, 399 its gradients with a minimum. The last row
 * is the gradients and a minimum in the LOD word. No offset (F42 and the word
 * are taken). */
static const uint16_t a3_tex_code_layer0[7][2] = {
   [A3_LOD_AUTO] = {13, 45},
   [A3_LOD_BIAS_F28] = {773, 805},
   [A3_LOD_LEVEL_F28] = {653, 685},
   [A3_LOD_BIAS_WORD] = {269, 301},
   [A3_LOD_LEVEL_WORD] = {143, 175},
   [A3_LOD_GRAD] = {271, 303},
   {399, 431},
};

/* A fetch's: its level in F42 (771, most of Apple's fetches) or in the LOD word */
#define A3_TEX_CODE_LOAD_LAYER0      771
#define A3_TEX_CODE_LOAD_LAYER0_WORD 183

/* A gather's takes its sample form's code, 13, and with F42's constant
 * offset 795: Apple's, in D3DMetal's Cyberpunk 2077 cache (macOS 27.2.1),
 * 2,462 gathers with 13 and 191 with 795, all with bit 84 clear
 * (texture_gather_layer0_mode); none with a compare */
#define A3_TEX_CODE_GATHER_LAYER0_OFFSET 795
#undef N

/* Whether I has a minimum LOD (AGX_G15_MINLOD=hw: lower_tex_min_lod_g15
 * leaves it): with a bias, the IR's LOD source is the bias in its low half
 * and the minimum in its high half (lower_regular_texture); with gradients,
 * the minimum is the low half of the word after them */
static bool
a3_tex_minlod(const agx_instr *I)
{
   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN ||
          I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN;
}

/* Whether I is an array's bias and minimum with its layer in a register.
 * libLLVM 32023's pack sequence for it puts the minimum in a second word
 * (sub_2223DC2DC: the layer at 0 and the minimum at 16 of the word after the
 * bias's), which the hardware does not read from cr4 (vkminlod's array
 * cases read the level the bias alone gives), and Apple's code never packs a
 * minimum beside a register layer: lower_tex_min_lod_g15 computes these
 * (g15_minlod_hw), and only an immediate layer's (g15_layer_imm) reaches
 * the packer. */
static bool
a3_tex_minlod_word2(const agx_instr *I)
{
   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN &&
          (I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_CUBE_ARRAY) &&
          !I->g15_layer_imm && !I->g15_layer0;
}

/* Whether I takes its LOD or bias through the LOD word: a bias, or a level
 * other than a sample's level 0 and a fetch's immediate (F28's); a minimum
 * LOD goes there too */
static bool
a3_tex_lod_word(const agx_instr *I)
{
   agx_index lod = I->src[1];
   bool load =
      I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD;

   if (a3_tex_minlod(I))
      return true;
   if (I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS)
      return !I->g15_bias_q56;
   if (I->lod_mode != AGX_LOD_MODE_LOD_MIN)
      return false;
   if (lod.type != AGX_INDEX_IMMEDIATE)
      return !I->g15_bias_q56;
   return load ? lod.value >= 32 : lod.value != 0;
}

/* An instruction of one of the tables above, A3_NONE for a dimension it
 * leaves out (a designated initialiser leaves those 0, a real instruction) */
static enum agx3_instr
a3_tex_pick(const enum agx3_instr *table, enum agx_dim dim)
{
   switch (dim) {
   case AGX_DIM_2D:
   case AGX_DIM_2D_ARRAY:
   case AGX_DIM_3D:
      if (table == a3_tex_gather || table == a3_tex_gather_offset)
         return dim == AGX_DIM_3D ? A3_NONE : table[dim];
      return table[dim];
   default:
      return A3_NONE;
   }
}

/* The IR's coordinate vector, G13's layout: the spatial coordinates (a
 * cube's direction), then for an array or a multisampled texture one 32-bit
 * word holding the layer, or the sample index in its low half and the layer
 * in its high half */
static unsigned
a3_tex_coords(const agx_instr *I)
{
   return I->src[0].channels_m1 + 1;
}

static bool
a3_tex_has_layer_word(const agx_instr *I)
{
   if (I->g15_layer0)
      return false;

   switch (I->dim) {
   case AGX_DIM_1D_ARRAY:
   case AGX_DIM_2D_ARRAY:
   case AGX_DIM_2D_MS:
   case AGX_DIM_2D_MS_ARRAY:
   case AGX_DIM_CUBE_ARRAY:
      return true;
   default:
      return false;
   }
}

/* The cr slot of IR coordinate word c (smp.md, Dimensions and arrays): the
 * spatial coordinates in slots 0-2, the layer word in slot 3 (a 2D array's
 * layer in slot 2 is ignored), but a multisampled read's word (the sample
 * index at bit 12, an array's layer below it, lower_regular_texture) right
 * after y, in slot 2 (in slot 3 both are ignored) */
static unsigned
a3_tex_slot(const agx_instr *I, unsigned c)
{
   if (I->dim == AGX_DIM_2D_MS || I->dim == AGX_DIM_2D_MS_ARRAY)
      return c;

   return (a3_tex_has_layer_word(I) && c == a3_tex_coords(I) - 1) ? 3 : c;
}

/* The offset of I that is not F42's immediate: the IR's offset word (with a
 * compare, the second word of the reference's pair), in the LOD word's
 * layout (lower_regular_texture) */
static agx_index
a3_tex_offset_word(const agx_instr *I)
{
   agx_index offset = I->src[5];

   if (I->shadow) {
      offset.value += 2;
      offset.channels_m1 = 0;
   }

   return offset;
}

/* Whether I's texel offset goes through the LOD word (cr3), not F42 */
static bool
a3_tex_offset_in_word(const agx_instr *I)
{
   return I->offset && (I->shadow || I->src[5].type != AGX_INDEX_IMMEDIATE);
}

/* The coordinates of a gradient sample: the IR's (G13's) order, dP/dx and
 * dP/dy of each coordinate in turn */
static unsigned
a3_tex_grad_words(const agx_instr *I)
{
   if (I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN)
      return I->src[1].channels_m1;

   return I->lod_mode == AGX_LOD_MODE_LOD_GRAD ? I->src[1].channels_m1 + 1 : 0;
}

/* The group a texture's result arrives in: its scoreboard slot's
 * (agx3_assign_groups), or A3_SYNC_G for a texture the IR waits for at
 * once */
static unsigned
a3_tex_group(const agx_instr *I)
{
   bool async = agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;

   return (async && !(agx_compiler_debug & AGX_DBG_SYNCTEX)) ? I->scoreboard
                                                             : A3_SYNC_G;
}

/* The coordinate registers a texture reads from its first */
static unsigned
a3_tex_crs(const agx_instr *I)
{
   unsigned n = MAX2(a3_tex_slot(I, a3_tex_coords(I) - 1) + 1,
                     (a3_tex_lod_word(I) || a3_tex_offset_in_word(I)) ? 4
                     : I->shadow                                      ? 3
                                                                      : 2);
   return MAX2(n, a3_tex_grad_words(I) ? 4 + a3_tex_grad_words(I) : 0);
}

/* pack_smpir into cr: D = pack(mode, a[, b]) | c, the one-source form
 * without b, the two-source one (pack_smpir2) with it */
static void
a3_tex_pack(struct a3 *a, const agx_instr *I, unsigned cr, unsigned mode,
            agx_index pa, agx_index pb, agx_index pc,
            struct util_dynarray *emission)
{
   bool two = !agx_is_null(pb);
   unsigned dst = two ? PACK_SMPIR2_DST : PACK_SMPIR_DST;
   unsigned c = two ? PACK_SMPIR2_C : PACK_SMPIR_C;

   a3_begin(a, I, two ? AGX3_PACK_SMPIR2 : AGX3_PACK_SMPIR,
            two ? T_PACK_SMPIR2 : T_PACK_SMPIR);
   a3_set(a, dst, a3_kind_value(a, dst, A3_CR, cr, 0));
   a3_set(a, two ? PACK_SMPIR2_G : PACK_SMPIR_G, 0);
   a3_set(a, two ? PACK_SMPIR2_A : PACK_SMPIR_A,
          a3_src9(a, two ? PACK_SMPIR2_A : PACK_SMPIR_A, pa));
   if (two)
      a3_set(a, PACK_SMPIR2_B, a3_src9(a, PACK_SMPIR2_B, pb));
   if (!agx_is_null(pc))
      a3_set(a, c, a3_reg(a, c, pc, 0, 0, 0));
   a3_set(a, two ? PACK_SMPIR2_MODE : PACK_SMPIR_MODE, mode);
   a3_set(a, two ? PACK_SMPIR2_WAIT : PACK_SMPIR_WAIT, 0);
   a3_emit(a, emission);
}

/* A minimum LOD's LOD word (AGX_G15_MINLOD), as libLLVM 32023's pack
 * sequences put it (sub_2223DC2DC; smp.md): with gradients, the minimum as
 * uq4.6 at bits 16:25 of cr3 (mode 0xb), the layer or the offset word ORed
 * in; with a bias, the minimum at 0 and the bias at 16 (pack_smpir2 mode 8,
 * minlod_bias), the offset word ORed in, an array's layer being F28's
 * immediate (g15_layer_imm, Apple's form). pc is the offset word or the
 * layer. */
static void
a3_tex_minlod_words(struct a3 *a, const agx_instr *I, unsigned cr,
                    agx_index pc, struct util_dynarray *emission)
{
   agx_index lod = I->src[1];
   agx_index lo = lod, hi = lod;

   lo.size = hi.size = AGX_SIZE_16;
   lo.channels_m1 = hi.channels_m1 = 0;

   if (I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN) {
      /* the minimum, the low half of the 32-bit word after the gradients, or
       * of the word its copy there read (AGX_G15_TEXOPS=grads) */
      lo.value += 2 * lod.channels_m1;
      if (!agx_is_null(I->g15_cr_src[AGX_G15_CR_MIN])) {
         lo = I->g15_cr_src[AGX_G15_CR_MIN];
         lo.size = AGX_SIZE_16;
         lo.channels_m1 = 0;
      }
      a3_tex_pack(a, I, cr + 3, 0xb, lo, agx_null(), pc, emission);
      return;
   }

   if (a3_tex_minlod_word2(I))
      a3_fail(a, "an array's bias and minimum LOD with a register layer");

   hi.value += 1;
   a3_tex_pack(a, I, cr + 3, 0x8, hi, lo, pc, emission);
}

/* texture_sample / texture_load (texture.md; boots #252 and #256 run
 * Apple's 2D forms): G15 has no texture state registers. The texture is
 * entry ts of the 32 B state array at a uniform pair (the IR's bindless base,
 * its index counting 32 B descriptors), the sampler entry ss of the 32 B
 * sampler table at another pair (src[6]). The coordinates go to cr slots
 * (smp.md), in group 0, which the instruction waits for, from its first cr
 * (I->g15_cr): x, y and z in slots 0-2, a depth reference in slot 2, the
 * LOD word in slot 3 (an array's layer at bits 0:10, a texel offset's x at
 * 12:15, y at 28:31 and z at 0:3 when it is not F42's immediate, the LOD or
 * bias at 16:27 through pack_smpir), the gradients from slot 4; the result
 * arrives in its scoreboard slot's group, which its first reader waits for
 * (agx_insert_waits), and the crs stay in use
 * until then (agx3_assign_crs; AGX_MESA_DEBUG=synctex: in group A3_SYNC_G,
 * waited for at once). Done: every dimension, automatic LOD (fragment
 * shaders) and level 0, a fetch at a constant level, a LOD, bias or fetch
 * level in a register (2D and 2D array samples and 2D fetches run on the
 * hardware), gradients, immediate or register indices, constant offsets and
 * offsets in a register, gathers, 2D and 2D array depth compares (the
 * reference in cr2). Gallium samples every cube in cube array mode, the
 * face-local (s, t) and the cube and face in the LOD word
 * (agx_nir_lower_cube_g15). */
static void
a3_texture(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool load =
      I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD;
   bool auto_lod = I->lod_mode == AGX_LOD_MODE_AUTO_LOD;
   bool minlod = a3_tex_minlod(I);
   bool grad = I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
               I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN;
   agx_index coords = I->src[0], lod = I->src[1];
   agx_index texture = I->src[3], sampler = I->src[4];

   /* An image load is a fetch with the txf sampler (agx_emit_image_load) */
   if (I->op == AGX_OPCODE_IMAGE_LOAD && agx_is_null(I->src[6]))
      a3_fail(a, "image load without the txf sampler");
   if (I->dim >= ARRAY_SIZE(a3_tex_auto))
      a3_fail(a, "texture dimension");
   if (I->query_lod)
      a3_fail(a, "texture LOD query");
   /* A cube is read in cube array mode (agx_nir_lower_cube_g15), whose cr2
    * (z) is free for the reference as a 2D array's is */
   if (I->shadow && I->dim != AGX_DIM_2D && I->dim != AGX_DIM_2D_ARRAY &&
       I->dim != AGX_DIM_CUBE_ARRAY)
      a3_fail(a, "texture compare other than 2D, 2D array or cube array");

   bool gather = I->gather != AGX_GATHER_NONE;
   /* A sparse read's mask carries its residency code in bit 4, which the
    * hardware writes after the components (bit 81, texture.md) */
   unsigned mask = I->mask & 0xf;
   bool off_word = a3_tex_offset_in_word(I);
   agx_index offset = off_word ? a3_tex_offset_word(I) : I->src[5];
   /* A fetch's level is F28's 12-bit immediate (Apple's loads have 0), in
    * q5.6 as the LOD word's (smp.md) */
   bool imm_level = load && I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
                    lod.type == AGX_INDEX_IMMEDIATE && lod.value < 32;
   bool level0 = I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
                 lod.type == AGX_INDEX_IMMEDIATE && lod.value == 0;
   bool lodw = a3_tex_lod_word(I);
   bool bias = I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
               I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN;
   /* A q5.6 bias in a uniform goes in F28 (agx_nir_g15_bias_q56): its 9-bit
    * index in 16-bit units at bits 59:63 and 89:92 (the QuartzCore corpus's
    * f31 over all its uniform F28s) */
   bool f28u = bias && I->g15_bias_q56 && !I->g15_layer0;
   /* And a bias or a level beside an immediate layer, in F42 */
   bool f42u = I->g15_bias_q56 && I->g15_layer0;

   if (f42u && (lod.type != AGX_INDEX_UNIFORM || lod.size != AGX_SIZE_16 ||
                lod.value >= agx_g15_q56_reach(true)))
      a3_fail(a, "q5.6 level not in a 16-bit uniform");
   /* A gather beside an immediate layer (AGX_G15_TEXOPS=gather0) has no
    * compare and may take a constant offset in F42 */
   if (I->g15_layer0 &&
       (I->dim != AGX_DIM_2D_ARRAY || (gather && I->shadow) ||
        (I->offset && (!gather || off_word))))
      a3_fail(a, "an immediate layer beside an offset or a gather's compare, "
                 "or not a 2D read's");
   if (!auto_lod && !imm_level && !level0 && !lodw && !grad && !f28u && !f42u)
      a3_fail(a, "texture LOD other than automatic, a level, a bias or "
                 "gradients");
   if (f28u && (lod.type != AGX_INDEX_UNIFORM || lod.size != AGX_SIZE_16 ||
                lod.value >= 256 || off_word || gather || load))
      a3_fail(a, "q5.6 bias not in a 16-bit uniform, or with an offset in the "
                 "LOD word");
   if (gather && (load || lodw || grad))
      a3_fail(a, "gather of a fetch or at a LOD");
   if (load && auto_lod)
      a3_fail(a, "texture_load with an automatic LOD");
   if (coords.size != AGX_SIZE_32 || a3_tex_coords(I) > 4)
      a3_fail(a, "texture coordinates are not 32-bit or more than four");
   if (mask == 0 || (I->mask > 15 && !I->sparse))
      a3_fail(a, "texture result mask");
   if (off_word &&
       (offset.type != AGX_INDEX_REGISTER || offset.size != AGX_SIZE_32))
      a3_fail(a, "texture offset is not a 32-bit register");

   /* The forms with a mode code: compares, a LOD word, gradients and an
    * offset in the LOD word (the code table); the others by name */
   bool coded =
      I->shadow || lodw || grad || off_word || f28u || I->g15_layer0 ||
      (gather && (I->dim == AGX_DIM_CUBE || I->dim == AGX_DIM_CUBE_ARRAY));
   enum agx3_instr instr = A3_NONE;
   const char *tmpl = load ? T_TEX_LOAD : auto_lod ? T_TEX_AUTO : T_TEX_L0;
   unsigned code = A3_NO_CODE;

   if (coded) {
      enum a3_tex_lod form = grad   ? A3_LOD_GRAD
                             : (f28u || (f42u && bias)) ? A3_LOD_BIAS_F28
                             : lodw
                                ? (bias ? A3_LOD_BIAS_WORD : A3_LOD_LEVEL_WORD)
                             : (auto_lod || gather) ? A3_LOD_AUTO
                                                    : A3_LOD_LEVEL_F28;

      /* F28's immediate stays 0 in these forms */
      if (form == A3_LOD_LEVEL_F28 && !level0 && !f42u &&
          !(I->g15_layer0 && imm_level))
         a3_fail(a, "texture fetch at a level with a compare or an offset in "
                    "a register");

      unsigned off_kind = off_word ? 2 : I->offset ? 1 : 0;

      if (I->g15_layer0 && load) {
         code = lodw ? A3_TEX_CODE_LOAD_LAYER0_WORD : A3_TEX_CODE_LOAD_LAYER0;
      } else if (I->g15_layer0 && gather && I->offset) {
         code = A3_TEX_CODE_GATHER_LAYER0_OFFSET;
      } else if (I->g15_layer0) {
         code = minlod ? (grad ? a3_tex_code_layer0[6][I->shadow]
                               : a3_tex_code_minlod_imm[0][I->shadow])
                       : a3_tex_code_layer0[form][I->shadow];
      } else switch (I->dim) {
      case AGX_DIM_2D:
      case AGX_DIM_2D_ARRAY:
      case AGX_DIM_3D:
         if (minlod) {
            if (!load)
               code = a3_tex_code_minlod[I->dim][grad][off_kind][I->shadow];
            if (I->g15_layer_imm)
               code = I->dim == AGX_DIM_2D_ARRAY
                         ? a3_tex_code_minlod_imm[off_kind][I->shadow]
                         : A3_NO_CODE;
            break;
         }
         FALLTHROUGH;
      case AGX_DIM_CUBE:
      case AGX_DIM_CUBE_ARRAY:
         if (!minlod)
            code = a3_tex_code[I->dim][load][form][off_kind][I->shadow];
         break;
      default:
         break;
      }

      instr = (gather && I->g15_layer0) ? AGX3_TEXTURE_GATHER_LAYER0_MODE
              : gather                     ? AGX3_TEXTURE_GATHER_MODE
              : load                       ? AGX3_TEXTURE_LOAD_MODE
                                           : AGX3_TEXTURE_SAMPLE_MODE;
      if (gather || (auto_lod && !load))
         tmpl = T_TEX_AUTO;
      else if (grad || (lodw && !bias && !load))
         tmpl = T_TEX_LEVELW;
      else if (lodw && bias)
         tmpl = T_TEX_BIASW;
      else if (f28u)
         tmpl = T_TEX_BIASF28;
   } else if (gather) {
      /* whatever the stage: a gather reads one level */
      instr =
         a3_tex_pick(I->offset ? a3_tex_gather_offset : a3_tex_gather, I->dim);
      tmpl = T_TEX_AUTO;
   } else if (I->offset) {
      instr = a3_tex_pick(load       ? a3_tex_load_offset
                          : auto_lod ? a3_tex_offset
                                     : a3_tex_l0_offset,
                          I->dim);
   } else if (load) {
      /* A dimension without levels fetches without F28 */
      instr = a3_tex_load[I->dim];
      if (instr == A3_NONE) {
         if (!level0)
            a3_fail(a, "texture_load at a level of a texture without levels");
         instr = a3_tex_load_nolod[I->dim];
      }
   } else {
      instr = auto_lod ? a3_tex_auto[I->dim] : a3_tex_l0[I->dim];
   }

   if (instr == A3_NONE || (coded && code == A3_NO_CODE))
      a3_fail(a, "texture form not in the encoder tree for this dimension");

   bool has_lod = load && !lodw && a3_tex_load[I->dim] != A3_NONE;
   /* the first cr, agx3_assign_crs's */
   unsigned cr = I->g15_cr;

   /* The layer word goes into the LOD word when there is one */
   bool word = lodw || off_word;
   agx_index layer = agx_null();
   for (unsigned c = 0; c < a3_tex_coords(I); ++c) {
      agx_index v = coords;
      v.value += 2 * c;
      v.channels_m1 = 0;
      if (word && a3_tex_slot(I, c) == 3)
         layer = v;
      else if (!I->g15_cr_from &&
               !(I->g15_cr_direct & BITFIELD_BIT(a3_tex_slot(I, c))))
         a3_mov_cr(a, I, cr + a3_tex_slot(I, c),
                   agx_is_null(I->g15_cr_src[a3_tex_slot(I, c)])
                      ? v
                      : I->g15_cr_src[a3_tex_slot(I, c)],
                   emission);
   }

   /* The LOD word: pack_smpir's A the f16 LOD or bias as q5.6 (mode 0xa,
    * Apple's for both) or a fetch's 16-bit level (mode 0xe, s16 to q5.6), at
    * bits 16:27; with none, the layer clamped to 0x7ff (mode 4, Apple's code
    * 4 at position 0); its C the offset word or the layer, ORed in. An
    * array's offset word already holds the layer (lower_regular_texture),
    * which a LOD and an offset need: C is one register. A minimum LOD's
    * words: a3_tex_minlod_words. */
   if (minlod) {
      /* an immediate layer: none to OR in */
      a3_tex_minlod_words(a, I, cr,
                          off_word                      ? offset
                          : (lodw && !I->g15_layer_imm) ? layer
                                                        : agx_null(),
                          emission);
   } else if (word) {
      agx_index pa = lodw ? lod : layer;
      agx_index pc = off_word ? offset : lodw ? layer : agx_null();

      if (agx_is_null(pa)) {
         a3_mov_cr(a, I, cr + 3, offset, emission);
      } else {
         a3_begin(a, I, AGX3_PACK_SMPIR, T_PACK_SMPIR);
         a3_set(a, PACK_SMPIR_DST,
                a3_kind_value(a, PACK_SMPIR_DST, A3_CR, cr + 3, 0));
         a3_set(a, PACK_SMPIR_G, 0);
         a3_set(a, PACK_SMPIR_A, a3_src9(a, PACK_SMPIR_A, pa));
         if (!agx_is_null(pc))
            a3_set(a, PACK_SMPIR_C, a3_reg(a, PACK_SMPIR_C, pc, 0, 0, 0));
         a3_set(a, PACK_SMPIR_MODE, !lodw ? 0x4 : load ? 0xe : 0xa);
         a3_set(a, PACK_SMPIR_WAIT, 0);
         a3_emit(a, emission);
      }
   }

   /* The depth reference goes to cr2, the slot a 2D or 2D array read leaves
    * free (texture.md: a 2D sweep on the hardware, 2026-10-18) */
   if (I->shadow) {
      agx_index ref = I->src[5];
      ref.channels_m1 = 0;
      a3_mov_cr(a, I, cr + 2, ref, emission);
   }

   /* The gradients from cr4 in the IR's order, dP/dx and dP/dy of each
    * coordinate in turn (libLLVM 32023's pack sequence for them,
    * sub_25092FFB0: four 32-bit words for 2D and cube, six for 3D; the order
    * from the CTS's texturegrad cases on the hardware) */
   for (unsigned i = 0; i < a3_tex_grad_words(I); ++i) {
      agx_index v = lod;
      v.value += 2 * i;
      v.channels_m1 = 0;

      /* AGX_G15_TEXOPS=grads: as the coordinates */
      if (I->g15_cr_direct & BITFIELD_BIT(4 + i))
         continue;
      if (!agx_is_null(I->g15_cr_src[4 + i]))
         v = I->g15_cr_src[4 + i];

      a3_mov_cr(a, I, cr + 4 + i, v, emission);
   }

   a3_begin(a, I, instr, tmpl);
   a3_set(a, TEX_G0, a3_tex_group(I));
   a3_set(a, TEX_G1, a3_tex_group(I));
   /* Bit 64 (q3) ends the quad's helper lanes (agx3_end_helpers); T_TEX_AUTO,
    * Apple's last sample, has it set */
   if (!load) {
      int q3 = a3_op_at_bit(a, 64);
      if (q3 >= 0)
         a3_set(a, q3, I->g15_end_helpers);
   }
   if (gather) {
      /* four values of one component (AGX_GATHER_R, _G, _B, _A) */
      a3_set(a, TEX_COMPONENT, I->gather >> 1);
      a3_set(a, TEX_DST,
             a3_reg(a, TEX_DST, I->dest[0], 0, 0, a3_tex_mask[0xf]));
   } else {
      a3_set(a, TEX_MASK, a3_tex_mask[mask]);
      a3_set(a, TEX_DST,
             a3_reg(a, TEX_DST, I->dest[0], 0, 0, a3_tex_mask[mask]));
   }
   if (I->sparse)
      a3_set(a, a3_op_at_bit(a, 81), 1);
   a3_set(a, TEX_TS, a3_tex_index(a, TEX_TS, A3_TS, texture));
   a3_set(a, TEX_CR, a3_kind_value(a, TEX_CR, A3_CR, cr, 0));
   /* the crs' last use, as Apple's: 0 where a later texture reads them */
   a3_set(a, TEX_Q1, !I->g15_cr_keep);
   /* The last of a run until another read follows (agx3_mark_run). Without:
    * 0 for a fetch and Apple's sample at a level in cr3 (gradients: a
    * guess) */
   if (agx_g15_latency() & AGX_G15_LAT_BATCH)
      a3_set(a, TEX_Q2, 1);
   else
      a3_set(a, TEX_Q2, (load || grad || (lodw && !bias)) ? 0 : 1);
   /* shared crs: the texture that wrote them has waited */
   a3_set(a, TEX_WAIT, I->g15_cr_from ? 0 : 1);
   a3_set(a, TEX_SS, a3_tex_index(a, TEX_SS, A3_SS, sampler));
   a3_set(a, TEX_USMP, a3_tex_pair(a, I->src[6]));
   a3_set(a, TEX_UTEX, a3_tex_pair(a, I->src[2]));
   assert(agx_g15_tex_uniform_rows(I) <= 4 &&
          "a texture instruction that names five uniform rows hangs the GPU");

   /* a fetch's level is F28's 12-bit immediate */
   if (has_lod && !coded)
      a3_set(a, TEX_LOD, imm_level ? lod.value << 6 : 0);
   if (I->offset && !off_word)
      a3_set(a, TEX_OFFSET, offset.value);
   /* a fetch's level beside an immediate layer: F42's immediate, q5.6 */
   if (I->g15_layer0 && imm_level)
      a3_set(a, TEX_OFFSET, lod.value << 6);
   /* F42 as a uniform: bit 74, the index in 16-bit units */
   if (f42u) {
      a3_set(a, TEX_OFFSET, lod.value);
      a3_set(a, a3_op_at_bit(a, 74), 1);
   }
   /* F28 as a uniform: bit 58 of the code (the immediate form's code plus
    * 0x400 for every form the encoder tree has, f37 = 3), the index's low 5
    * bits at 59:63 */
   if (f28u)
      a3_set(a, TEX_MODE, (code + 0x400) | (lod.value & 0x1f) << 11);
   else if (coded)
      a3_set(a, TEX_MODE, code);

   /* and its high 4 bits at 89:92 */
   if (f28u)
      a3_set(a, TEX_MODE_LODH, lod.value >> 5);

   a3_emit(a, emission);
   a3_emitted_read(a, emission);

   /* The table pairs in registers: bits 83 and 82, which no operand holds */
   if (I->src[2].type == AGX_INDEX_REGISTER ||
       I->src[6].type == AGX_INDEX_REGISTER) {
      uint8_t *out = (uint8_t *)emission->data + emission->size - a->length;

      assert(a->length >= 14);
      if (I->src[2].type == AGX_INDEX_REGISTER)
         out[10] |= BITFIELD_BIT(83 - 80);
      if (I->src[6].type == AGX_INDEX_REGISTER)
         out[10] |= BITFIELD_BIT(82 - 80);
   }

   if (a3_tex_group(I) == A3_SYNC_G)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* The coordinate registers the packing of I writes, the highest plus one,
 * for the entry program to back (the specTPR's 41:31: Apple's kernels and
 * render programs set it to their highest cr written plus one, pack_imgwir's
 * destination aside, 2026-10-16) */
unsigned
agx3_cr_count(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      return I->g15_cr + a3_tex_crs(I);
   case AGX_OPCODE_ZS_EMIT:
      /* the coverage word (with the stencil), then the depth (a3_zs_emit) */
      return (I->zs & 1) ? 2 : 1;
   case AGX_OPCODE_BLOCK_IMAGE_STORE:
      /* x, y and pack_imgwir's cr2; a layered target's layer pack in cr2
       * and the offset's in cr3 */
      return (I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_2D_MS_ARRAY) ? 4
                                                                           : 2;
   case AGX_OPCODE_IMAGE_WRITE:
      return I->vary_cr + 8;
   case AGX_OPCODE_ST_VARY:
   case AGX_OPCODE_ST_CHILD_COUNT:
      return I->vary_cr + 1;
   case AGX_OPCODE_SAMPLE_MASK:
      /* the mov to cr0 before movmsk: Apple's discard shader has 1 here;
       * with 0, movmsk does not kill (boots #333-#360) */
      return 1;
   case AGX_OPCODE_INTERSECT_RAY:
      /* its cr4096 and cr4097 (a3_intersect_ray: the slot and the options,
       * then 0) are the y halves of cr0 and cr1, as zs_emit's (Apple's
       * depth shader writes only those two and counts 2); an entry program
       * that backs none drops them, and the unit then takes no ray (hwrt-ray2,
       * #732: no start, no fault). Every captured Metal ray kernel counts 3
       * (spectpr 3, 0, 0; rt-captures ent-trace-*)
       */
      return 2;
   case AGX_OPCODE_CONTINUE_RAY:
      /* cr2, the slot (a3_continue_ray) */
      return 3;
   default:
      return 0;
   }
}

/* The thread-private stack (bytes per thread) the packing of I uses, for
 * the entry program to allocate (specTPR): the scratch, then a device
 * atomic's result word */
unsigned
agx3_stack_size(const agx_instr *I, unsigned scratch_B)
{
   switch (I->op) {
   case AGX_OPCODE_ATOMIC:
      return agx_is_null(I->dest[0]) ? 0 : 4 * (a3_atomic_stack(scratch_B) + 1);
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
      return scratch_B;
   default:
      return 0;
   }
}

/* Barriers: G15 has one barrier instruction whose flags (AGX3.xml) say
 * what it orders, as Apple's compiler sets them (sub_251C56ED8: Metal's
 * memory flags, ordering and scope). The IR's G13 sequences map to:
 * threadgroup_barrier = threadgroup_barrier(mem_threadgroup); the memory
 * barrier = a device memory acq_rel fence at threadgroup scope, the first
 * of the device-scope sequence (unknown_barrier_1) the same at device
 * scope, the rest of it nothing; image barriers 1 and 3 a texture release
 * and acquire, 2 and 4 nothing; flush_memory_to_texture (device memory
 * written by atomics, then read as a texture) an acq_rel fence of device and
 * texture memory at device scope. The texture fences carry bit 10, as
 * Apple's do with texture writes not L2-persistent (imgwci bit 107, which
 * a3_image_write sets), and the release waits for the image writes' group
 * (every imgwci delivers in group 0), as Apple's release waits for its
 * imgwci's: the corpus's 0x650 and 0x6D0. Not verified on the hardware. */
static void
a3_barrier(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   unsigned flags, wait = 0;

   switch (I->op) {
   case AGX_OPCODE_THREADGROUP_BARRIER:
      /* Apple's threadgroup_barrier(mem_threadgroup) is 0x961, the scope bit
       * 11 where ours has 9 (compute-program.md; Cyberpunk 2077's 9643e8b8) */
      flags = (agx_g15_cf() & AGX_G15_CF_TGBAR) ? 0x961 : 0x361;
      break;
   case AGX_OPCODE_MEMORY_BARRIER:
      flags = 0x284;
      break;
   case AGX_OPCODE_UNKNOWN_BARRIER_1:
      flags = 0x684;
      break;
   case AGX_OPCODE_IMAGE_BARRIER_1:
      flags = 0x650;
      wait = BITFIELD_BIT(0);
      break;
   case AGX_OPCODE_IMAGE_BARRIER_3:
      flags = 0x6d0;
      break;
   case AGX_OPCODE_FLUSH_MEMORY_TO_TEXTURE:
      flags = 0x694;
      break;
   case AGX_OPCODE_MEMORY_BARRIER_2:
   case AGX_OPCODE_MEMORY_BARRIER_3:
   case AGX_OPCODE_UNKNOWN_BARRIER_2:
   case AGX_OPCODE_DEVICE_BARRIER_1:
   case AGX_OPCODE_DEVICE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_4:
      return;
   default:
      a3_fail(a, "barrier not mapped");
   }

   a3_begin(a, I, AGX3_BARRIER, T_BARRIER);
   a3_set(a, BARRIER_FLAGS, flags);
   a3_set(a, BARRIER_WAIT, wait);
   a3_emit(a, emission);
}

/* uniform_store: a mov to the uniform per element. The value is a vector of
 * the mask's length (16 or 32-bit elements) or one 64-bit register, which is
 * two 32-bit movs. */
static void
a3_uniform_store(struct a3 *a, const agx_instr *I,
                 struct util_dynarray *emission)
{
   agx_index value = I->src[0];
   agx_index offset = I->src[1];

   if (offset.type != AGX_INDEX_IMMEDIATE)
      a3_fail(a, "uniform_store with a register offset");
   if (value.type != AGX_INDEX_REGISTER)
      a3_fail(a, "uniform_store of a non-register");

   unsigned count = MAX2(util_last_bit(I->mask), 1);
   enum agx_size size = value.size == AGX_SIZE_16 ? AGX_SIZE_16 : AGX_SIZE_32;
   unsigned stride = agx_size_align_16(size);

   if (value.size == AGX_SIZE_64) {
      assert(count == 1);
      count = 2;
   }

   for (unsigned w = 0; w < count; w++) {
      agx_index src = value;
      src.size = size;
      src.value += stride * w;
      src.abs = src.neg = false;

      agx_index dst = agx_uniform(offset.value + stride * w, size);

      /* The 4-byte mov reaches registers and uniforms below 64 */
      for (unsigned len = 4;; len = 10) {
         uint8_t out[AGX3_MAX_BYTES];

         a3_begin(a, I, len == 4 ? AGX3_MOV : AGX3_MOV10,
                  len == 4 ? T_MOV : T_ZERO10);
         a3_set(a, MOV_DST, a3_reg(a, MOV_DST, dst, 0, 0, 0));
         a3_set(a, MOV_SRC, a3_reg(a, MOV_SRC, src, 0, BITFIELD_BIT(A3_SX), 0));

         if (len == 10 || a3_check(a, out, false))
            break;
      }

      a3_emit(a, emission);
   }
}

/*
 * Fragment and vertex I/O, from libLLVM 32023's encoder. demo15 runs
 * st_var from a cr, tile_store, wait_pix and signal_pix on the hardware;
 * the rest is not verified there.
 */

/* A 16-bit source in the 11-bit form (src9): a 16-bit register, a uniform
 * or an 8-bit immediate */
static uint64_t
a3_src9(struct a3 *a, unsigned op, agx_index idx)
{
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return a3_imm(a, op, idx.value, false);

   idx.size = AGX_SIZE_16;
   return a3_reg(a, op, idx, 0, 0, 0);
}

/* A register to coordinate register cr (as the disassembler numbers it),
 * in group 0: the 4-byte mov reaches a cr below 64 in group 0 only and has
 * one size bit for both operands; the 10-byte one has its own for the
 * destination (vdst bit 15, a carry of the cr case), set for a 32-bit value
 * as Apple's 10-byte movs to cr4096 have it */
static void
a3_mov_cr(struct a3 *a, const agx_instr *I, unsigned cr, agx_index value,
          struct util_dynarray *emission)
{
   /* a uniform with AGX_G15_TEXOPS=nocollect (the coordinate vector's copy
    * of it dropped) */
   if (value.type != AGX_INDEX_REGISTER && value.type != AGX_INDEX_UNIFORM)
      a3_fail(a, "coordinate register value is not a register or uniform");

   value.abs = value.neg = false;

   for (unsigned len = 4;; len = 10) {
      uint8_t out[AGX3_MAX_BYTES];

      a3_begin(a, I, len == 4 ? AGX3_MOV : AGX3_MOV10,
               len == 4 ? T_MOV : T_ZERO10);
      uint64_t dst = a3_kind_value(a, MOV_DST, A3_CR, cr, 0);
      if (value.size == AGX_SIZE_32)
         dst |= BITFIELD64_BIT(15);

      a3_set(a, MOV_DST, dst);
      a3_set(a, MOV_SRC, a3_reg(a, MOV_SRC, value, 0, BITFIELD_BIT(A3_SX), 0));

      if (len == 10 || a3_check(a, out, false))
         break;
   }

   a3_emit(a, emission);
}

/* G15's groups: the IR's scoreboard slots 0 and 1 become groups 3 and 4
 * (A3_SLOT_G; with AGX_G15_LAT=groups, 2 and 3 become 5 and 1:
 * agx3_assign_groups), so that group 0 holds only the coordinate registers'
 * writes (a3_mov_cr) and st_var's and image_write's reads of them. A wait is
 * for a whole group, and a texture waits for its coordinates in group 0: in
 * group 0 itself, a texture or load waited for the one before it to complete
 * before it issued. Apple's textures likewise wait for their coordinates in
 * groups no texture in flight delivers in (the QuartzCore corpus; that a
 * wait is for the whole group is inferred from it). Group 2 is the
 * synchronous loads' (A3_SYNC_G). From here on I->scoreboard is the group;
 * the entry program's loads and waits (agx3_emit_load) name theirs. */
#define A3_SLOT_G 3

/* A sample's bit 64 ends the quad's helper lanes: after it, derivatives read 0
 * across an uncovered pixel, and a later sample's implicit LOD comes out wrong
 * (the last column of an odd-width viewport). Apple sets it on a fragment
 * shader's last sample when no sample or derivative follows (the QuartzCore
 * corpus: 222 of 222 flagged samples, none on an earlier one), so the helpers
 * run no further, and bit 11 of dfdx and dfdy likewise on a last derivative
 * (141 of the corpus's 5,450, none with a lane reader after it; that the bit
 * ends the helpers is inferred). Likewise here: on the last sample or
 * derivative in program order, when nothing after it reads another lane (a
 * sample, a derivative, a quad or subgroup operation, a register of the
 * quad's or the group's active lanes, the coverage) and no loop runs it
 * again. AGX_MESA_DEBUG=helpers keeps the helpers to the end.
 *
 * A read of sr4 (is_active_thread) is not one: a lane that runs after the end
 * is an active one, and D3DMetal's Cyberpunk 2077 programs read sr4 after it
 * for the coverage word (250 reads in 246 of the 1,276 fragment mains with an
 * end; sr66, the coverage, 23 times and never after it).
 *
 * Nor is a sample with gradients, which takes its LOD from them: in those
 * programs 119 samples with gradients and a minimum (code 399) come after
 * the end, in 44 mains, and none has the end itself; no other sample does
 * (a level's, 653 and 143, has the end in 72 mains and never follows one).
 * So only that form is left out here (a3_tex_own_gradients). Where nothing
 * else can have the end, the last such sample has it, as before.
 *
 * Where a loop runs the last reader again, the end is bit 11 of a pop_exec
 * after it, as in those programs: of the 26 mains whose first end comes after
 * their last reader, all 26 have a loop's branch back between the two, and no
 * main has a branch back after an end. Theirs is the last pop_exec of the run
 * that follows the branch back, whatever it closes: it leaves the program at
 * its top level in 18 (an enclosing if's in 12; the loop's own, "jmp_exec_any,
 * pop_exec 2", in 6) and levels open in 8 (one in 6, the G-buffer's, inside an
 * else around the whole body; two in 1; six in 1), where some groups never
 * come by it. Ours is the stricter place: the first pop_exec after the last
 * branch back that leaves the top level, which every group comes by. That is
 * Apple's in the 18, and later or none in the 8: never sooner for a group.
 * 874 pop_exec have the bit in all (n 1: 660, n 2: 214; the rest after a
 * reader with the end in a branch), and the encoder (libLLVM 32023, cndend)
 * has a one-bit field there. That the bit ends a lane on a pop_exec, and what
 * it does for a lane masked there, is inferred from those places: a wrong
 * guess costs the gain, no picture. Apple's other carriers (simd_shuffle
 * 160, if 59, iter 22, tile_load 14, ldcf 9, pack_unorm 9, log2 3,
 * device_load 2) are not emitted. */
static bool
a3_tex_own_gradients(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN && I->g15_layer0 &&
          !I->shadow && I->gather == AGX_GATHER_NONE;
}

static bool
a3_reads_lanes(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
      return !a3_tex_own_gradients(I);
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_PREFIX:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
      return true;
   case AGX_OPCODE_GET_SR:
   case AGX_OPCODE_GET_SR_BARRIER:
   case AGX_OPCODE_GET_SR_COVERAGE:
      return I->sr >= AGX_SR_ACTIVE_THREAD_INDEX_IN_QUAD &&
             I->sr <= AGX_SR_COVERAGE_MASK;
   default:
      return false;
   }
}

/* Whether a branch back runs from's instructions again */
static bool
a3_runs_again(agx_context *ctx, agx_block *from)
{
   agx_foreach_block_from(ctx, from, block) {
      agx_foreach_successor(block, succ) {
         if (succ->index <= from->index)
            return true;
      }
   }

   return false;
}

/* The first pop_exec after the program's last branch back (from the block
 * from on) that leaves it at its top level: the last one of a block before a
 * block of no masked lanes, so every group comes by it. With 1 or 2 levels,
 * the only ones Apple's have with the bit. */
static agx_instr *
a3_end_pop(agx_context *ctx, agx_block *from)
{
   agx_block *latch = NULL;

   agx_foreach_block_from(ctx, from, block) {
      agx_foreach_successor(block, succ) {
         if (succ->index <= block->index)
            latch = block;
      }
   }

   if (!latch)
      return NULL;

   agx_foreach_block_from(ctx, latch, block) {
      bool jumped = block != latch;
      agx_instr *pop = NULL;

      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_JMP_EXEC_ANY)
            jumped = true;
         else if (jumped && I->op == AGX_OPCODE_POP_EXEC)
            pop = I;
      }

      /* The program's last block has nothing after it to end them for */
      if (pop && block->link.next != &ctx->blocks &&
          !agx_next_block(block)->divergent)
         return (pop->nest == 1 || pop->nest == 2) ? pop : NULL;
   }

   return NULL;
}

/* Whether a comes before b in the program's order */
static bool
a3_comes_before(agx_context *ctx, const agx_instr *a, const agx_instr *b)
{
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I == a || I == b)
            return I == a;
      }
   }

   UNREACHABLE("both are the program's");
}

static void
a3_place_ends(agx_context *ctx)
{
   /* A prolog runs before the main program, whose own samples follow it; a
    * program agx_fast_link runs once a sample loops back to its start,
    * which the IR does not show
    */
   if (ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       ctx->key->secondary || ctx->key->fs.inside_sample_loop ||
       (agx_compiler_debug & AGX_DBG_HELPERS))
      return;

   /* The last lane reader, if it can have the end, and the last sample with
    * gradients after every reader */
   agx_instr *last = NULL, *grad = NULL;
   agx_block *last_block = NULL, *grad_block = NULL;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (a3_tex_own_gradients(I)) {
            grad = I;
            grad_block = block;
         } else if (a3_reads_lanes(I)) {
            bool carries = I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                           I->op == AGX_OPCODE_DFDX ||
                           I->op == AGX_OPCODE_DFDY;

            last = carries ? I : NULL;
            last_block = block;
            grad = NULL;
         }
      }
   }

   if (last && !a3_runs_again(ctx, last_block)) {
      last->g15_end_helpers = true;
      return;
   }

   /* After a loop that runs the last reader again: the pop_exec, and before
    * it the last sample with gradients that no loop runs again, as without
    * the pop_exec: the groups that come by it stop sooner */
   agx_instr *pop = NULL;

   if (last_block && a3_runs_again(ctx, last_block))
      pop = a3_end_pop(ctx, last_block);

   bool grad_ends = grad && !a3_runs_again(ctx, grad_block) &&
                    (!pop || a3_comes_before(ctx, grad, pop));

   if (grad_ends)
      grad->g15_end_helpers = true;

   /* Every group came by a sample at the top level */
   if (pop && !(grad_ends && !grad_block->divergent)) {
      pop->g15_end_helpers = true;
      if (ctx->out)
         ctx->out->helpers_end_pop = true;
   }
}

/* What the ends spare the helper lanes, for the driver's perf lines: a read
 * of sr4 after the first of them in the program's order, a sample with
 * gradients */
static void
a3_note_ends(agx_context *ctx)
{
   bool ended = false;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (!ended) {
            ended = I->g15_end_helpers;
         } else if ((I->op == AGX_OPCODE_GET_SR ||
                     I->op == AGX_OPCODE_GET_SR_BARRIER ||
                     I->op == AGX_OPCODE_GET_SR_COVERAGE) &&
                    I->sr == AGX_SR_IS_ACTIVE_THREAD) {
            ctx->out->helpers_end_active = true;
         } else if (a3_tex_own_gradients(I)) {
            ctx->out->helpers_end_grad = true;
         }
      }
   }
}

void
agx3_end_helpers(agx_context *ctx)
{
   a3_place_ends(ctx);

   if (ctx->out)
      a3_note_ends(ctx);
}

void
agx3_assign_groups(agx_context *ctx)
{
   /* AGX_G15_LAT=groups (agx_num_slots): slots 2 and 3 take group 5, which
    * nothing else uses, and group 1, st_vary's, where there is none. With
    * spills through the stack registers group 5 is theirs (A3_SPILL_G), and
    * slot 2 takes group 1 (fragment and compute shaders' third slot). */
   static const uint8_t group[AGX_MAX_SLOTS] = {A3_SLOT_G, A3_SLOT_G + 1,
                                                A3_SLOT_G + 2, 1};
   static const uint8_t group_st[AGX_MAX_SLOTS] = {A3_SLOT_G, A3_SLOT_G + 1,
                                                   1, 1};
   const uint8_t *map = ctx->g15_st_spills ? group_st : group;

   agx_foreach_instr_global(ctx, I) {
      if (agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD) {
         assert(I->scoreboard < agx_num_slots(ctx));
         I->scoreboard = map[I->scoreboard];
      }
   }
}

#define A3_VARY_CRS    8
#define A3_VARY_CRS_DIRECT 32
#define A3_IMGW_TUPLES 2
#define A3_TEX_CRS     32
#define A3_GROUPS      6
#define A3_VARY_G      1

/* G15: the perspective multiply that gives a sample a coordinate writes the
 * texture's cr itself, as Apple's compiler emits it (fmul cr0, ^r2, $r12,
 * cf0, cf1 before its first sample in 12 of the 16 programs of Grim Dawn's
 * G-buffer capture), so the texture's mov from the register is dropped. Only
 * when the value is the texture's coordinate alone: the coordinates die at the
 * texture (the last-use hint agx_opt_register_cache sets from the registers'
 * liveness, never in a divergent block), no instruction between the two
 * reads or writes the register, and none reads or writes a cr or waits, so
 * the cr is free from the multiply on (the caller has found no wait due for
 * the texture's crs). A texture's coordinates are 32-bit, fmul_cf's
 * destination is 32-bit and reaches cr63. */
static void
agx3_direct_crs(agx_block *block, agx_instr *I)
{
   agx_index coords = I->src[0];

   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || !coords.discard ||
       coords.type != AGX_INDEX_REGISTER || coords.size != AGX_SIZE_32)
      return;

   bool word = a3_tex_lod_word(I) || a3_tex_offset_in_word(I);
   unsigned n = a3_tex_coords(I), open = 0;

   for (unsigned c = 0; c < n; ++c) {
      unsigned r = coords.value + 2 * c;
      bool other = false;

      /* the texture's other sources (a LOD, an offset) keep it too */
      agx_foreach_src(I, s) {
         agx_index S = I->src[s];
         other |= s != 0 && S.type == AGX_INDEX_REGISTER &&
                  !(S.value >= r + 2 || S.value + agx_index_size_16(S) <= r);
      }

      if (!other && !(word && a3_tex_slot(I, c) == 3))
         open |= BITFIELD_BIT(c);
   }

   /* Apple's programs put one instruction at least between such a write and
    * its sample (fmul cr1; pack_smpir cr3; smp in three of them) */
   unsigned between = 0;
   agx_instr *J = list_entry(I->link.prev, agx_instr, link);
   for (; open && &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link), ++between) {
      if (J->op == AGX_OPCODE_WAIT || agx3_cr_count(J))
         break;

      /* The last writer of a coordinate before the texture */
      agx_foreach_dest(J, d) {
         agx_index D = J->dest[d];
         if (D.type != AGX_INDEX_REGISTER)
            continue;

         u_foreach_bit(c, open) {
            unsigned r = coords.value + 2 * c;
            if (D.value >= r + 2 || D.value + agx_index_size_16(D) <= r)
               continue;

            open &= ~BITFIELD_BIT(c);
            if (J->op == AGX_OPCODE_FMUL_CF && J->nr_dests == 1 &&
                D.value == r && D.size == AGX_SIZE_32 && !J->g15_cr_dst &&
                between > 0) {
               unsigned cr = I->g15_cr + a3_tex_slot(I, c);
               J->g15_cr_dst = cr + 1;
               I->g15_cr_direct |= BITFIELD_BIT(a3_tex_slot(I, c));
            }
         }
      }

      /* A reader between the writer and the texture keeps the register */
      agx_foreach_src(J, s) {
         agx_index S = J->src[s];
         if (S.type != AGX_INDEX_REGISTER)
            continue;

         u_foreach_bit(c, open) {
            unsigned r = coords.value + 2 * c;
            if (!(S.value >= r + 2 || S.value + agx_index_size_16(S) <= r))
               open &= ~BITFIELD_BIT(c);
         }
      }
   }
}

/* G15's st_var and image write read their coordinate registers after they
 * issue, until their group (st_var's A3_VARY_G, an image write's 0)
 * completes, and a later write to those crs does
 * not wait for it: a mov to the cr of the st_var just before stored the new
 * value in both slots (the point size and the first varying of a vertex
 * shader with two varyings, the GS copy shader's st_vars through cr0 with
 * dynamic slots). An image write likewise: of two writes from cr0-cr7, the
 * first stored the second's data, and the second, its tuple freed by the
 * first, wrote zero to texel (0, 0); a texture fetch whose coordinates went
 * to cr0 right after a write read texel (0, 0) (dEQP-VK
 * texel_view_compatible's decompress pass). The st_vars take their crs in
 * turn, as Apple's vertex shaders take a cr per output, and the image writes
 * take tuples from cr8 in turn, clear of the crs other instructions write
 * from cr0, as Apple's shaders give each write its own tuple, or the next
 * one free when that one is still being read. A cr still being read is
 * reused only after a wait for its group, as is one another instruction
 * writes. A block starts with the crs still being read at the end of each
 * predecessor and of the block before it (a SIMD group runs both sides of a
 * branch, one after the other): a wait on one side does not cover the other
 * (dEQP-VK descriptorset_random: a write in one branch, a wait in another,
 * and the write after the join stored zero to texel (0, 0)). A loop's back edge
 * may bring the last iteration's: a loop header starts with its back edges'
 * state, iterated to a fixed point (AGX_G15_LAT's crloop; without it, every cr
 * busy in every group: Cyberpunk's FS 1995 waited for groups 0, 1, 2, 4 and 5
 * before its loop's first sample, none of them needed). A texture is presumed
 * to read its crs until its result's group completes too (a3_tex_group; not
 * verified), so the crs still being read are kept per group, and a 1D or 2D
 * texture takes the lowest pair that none is reading and the texture before it
 * did not take, or with a LOD word (a bias, a level, an offset or a layer in
 * slot 3) the lowest such quad, so that a texture need not wait for the one
 * before it. The shader's cr count (specTPR) is the highest cr + 1, 8 B a
 * thread.
 */
/* AGX_G15_TEXOPS=direct and nocollect: what a texture's coordinates cost
 * (cp77-isa: 8-12 instructions a texture in Cyberpunk 2077's hot shaders).
 * Apple's compiler writes 61 % of its crs from the ALU op that computes the
 * coordinate (fadd 6,320, ffma 4,761, fmul 546, against 7,460 movs, the
 * QuartzCore corpus; smp.md) and Cyberpunk's own shaders through D3DMetal
 * likewise (cmpsel ieq, cr12, ..., ffma cr2, ...), where Mesa copied each
 * coordinate into a register vector (agx_emit_collect) and moved each word
 * from there. Post-RA, on the block's liveness (agx_opt_register_cache's, which
 * the waits agx3_assign_crs inserts and these changes keep a superset of):
 *
 * - nocollect: a coordinate word whose last writer before the texture is a
 *   plain 32-bit copy (the collect's, agx_lower_pseudo's bitop) of a register
 *   or uniform S, and that nothing else reads before the texture or after it,
 *   is moved to its cr from S itself (g15_cr_src) where S still holds it, and
 *   the copy is dropped. The cr's mov stays where it was, so the crs' waits
 *   do not change.
 * - direct: the word's (or S's) last writer, an fadd, fmul, ffma, bitop or
 *   select (the vdst forms, whose cr case the base's movs and fmul_cf use)
 *   writes the cr itself, under agx3_direct_crs's rules: an instruction at
 *   least between it and the texture, none between that waits or touches a
 *   cr, the crs free (no wait due), and only where its packing takes the cr
 *   (a trial pack). An fmul_cf does so in every texture, not only samples.
 */
static struct a3_emitted a3_pack_hinted(struct util_dynarray *emission,
                                        struct util_dynarray *fixups,
                                        const agx_instr *I, unsigned scratch_B,
                                        jmp_buf *trial);

static bool
a3_reg_overlaps(agx_index x, unsigned r, unsigned n)
{
   return x.type == AGX_INDEX_REGISTER && x.value < r + n &&
          x.value + agx_index_size_16(x) > r;
}

static bool
a3_writes_reg(const agx_instr *I, unsigned r, unsigned n)
{
   agx_foreach_dest(I, d) {
      if (a3_reg_overlaps(I->dest[d], r, n))
         return true;
   }

   return false;
}

/* I reads registers r to r + n - 1, through a source or, a texture, through a
 * mov to a cr from elsewhere (g15_cr_src) */
static bool
a3_reads_reg(const agx_instr *I, unsigned r, unsigned n)
{
   agx_foreach_src(I, s) {
      if (a3_reg_overlaps(I->src[s], r, n))
         return true;
   }

   for (unsigned k = 0; k < AGX_G15_CR_SLOTS; ++k) {
      if (a3_reg_overlaps(I->g15_cr_src[k], r, n))
         return true;
   }

   return false;
}

/* AGX_G15_LAT=crxblock: a texture read that reads its coordinates from an
 * earlier one's crs (agx3_share_crs) does not read its coordinate vector
 * (source 0; its handles it does): no mov to a cr is made for it, so a copy
 * into the vector that only such reads took goes (a3_tex_nocollect) */
static bool
a3_cr_shared(const agx_instr *I)
{
   return I->g15_cr_from && (agx_g15_latency() & AGX_G15_LAT_CRXBLK);
}

/* The registers live after I in its block, from the block's live-out */
static void
a3_live_after(agx_block *block, const agx_instr *I, BITSET_WORD *live)
{
   memcpy(live, block->reg_live_out, sizeof(block->reg_live_out));

   agx_foreach_instr_in_block_rev(block, J) {
      if (J == I)
         return;

      agx_foreach_reg_dest(J, d)
         BITSET_CLEAR_COUNT(live, J->dest[d].value,
                            agx_index_size_16(J->dest[d]));
      agx_foreach_reg_src(J, s) {
         if (s != 0 || !a3_cr_shared(J))
            BITSET_SET_COUNT(live, J->src[s].value,
                             agx_index_size_16(J->src[s]));
      }
      for (unsigned k = 0; k < AGX_G15_CR_SLOTS && !a3_cr_shared(J); ++k) {
         agx_index S = J->g15_cr_src[k];
         if (S.type == AGX_INDEX_REGISTER)
            BITSET_SET_COUNT(live, S.value, agx_index_size_16(S));
      }
   }
}

/* J, a plain 32-bit copy of a 32-bit register or uniform (a MOV after
 * agx_lower_pseudo) */
static bool
a3_is_mov32(const agx_instr *J)
{
   /* Any writer of a register comes here: a fill has one source */
   if (J->op != AGX_OPCODE_BITOP)
      return false;

   agx_index x = J->src[0], y = J->src[1];

   return (J->truth_table & 0xf) == 0xa && J->nr_dests == 1 &&
          J->dest[0].type == AGX_INDEX_REGISTER &&
          J->dest[0].size == AGX_SIZE_32 && !J->g15_cr_dst &&
          (x.type == AGX_INDEX_REGISTER || x.type == AGX_INDEX_UNIFORM) &&
          x.size == AGX_SIZE_32 && !x.abs && !x.neg &&
          y.type == AGX_INDEX_IMMEDIATE && y.value == 0;
}

/* AGX_G15_TEXOPS=idirect: J is an integer op or a conversion that writes a
 * texture's cr in place of its register (its fdst cr form, a3_dst): those
 * whose cr form is Apple's bit for bit (Cyberpunk 2077's D3DMetal cache):
 * asr, bfeil, and a float's conversion to a 32-bit integer. Apple's iadd to a
 * cr leaves the cr case's carries clear (iadd cr0, u12, r4 is
 * 9f115400203020a08304), not bit 11 as these, so it is not taken. Apple's put
 * such a write right before the texture too (asr cr1, r15.sx, 4 then
 * texture_load in 89ae9a81; convert f_to_s32, cr3 then texture_load): the
 * texture waits for the crs' group 0 (TEX_WAIT), as after its own movs */
static bool
a3_cr_iproducer(const agx_instr *J)
{
   if (!(agx_g15_texops() & AGX_G15_TEXOPS_IDIRECT))
      return false;

   switch (J->op) {
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFEIL:
      return true;
   case AGX_OPCODE_CONVERT:
      return J->src[0].type == AGX_INDEX_IMMEDIATE &&
             (J->src[0].value == AGX_CONVERT_F_TO_S32 ||
              J->src[0].value == AGX_CONVERT_F_TO_U32);
   default:
      return false;
   }
}

/* Whether J may write a texture's cr in place of its register: the vdst
 * forms (fmul_cf's own, the float arithmetic, bitops, selects; with
 * AGX_G15_TEXOPS=idirect the integer arithmetic, shifts, field extracts and
 * conversions, whose cr forms Apple's denoisers write: asr cr0, r11.sx, 4 and
 * convert f_to_s32, cr2, r6 in Cyberpunk 2077's 793) */
static bool
a3_cr_producer(const agx_instr *J, bool direct)
{
   if (J->nr_dests != 1 || J->dest[0].type != AGX_INDEX_REGISTER ||
       J->dest[0].size != AGX_SIZE_32 || J->g15_cr_dst)
      return false;

   switch (J->op) {
   case AGX_OPCODE_FMUL_CF:
      return true;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
      return direct;
   default:
      return direct && a3_cr_iproducer(J);
   }
}

/* AGX_G15_TEXOPS=sdirect: J, an integer select (or its min/max form: smin,
 * umin, smax, umax), writes its texture's cr even right before the texture,
 * as Apple's do (smin cr2, ^r8, u26; smin cr3, ^r7, u27, then texture_load
 * on cr2 in Cyberpunk 2077's d06dfb8f; 19 cmpsel and 6 smin right before a
 * texture over the 33 ray-tracing kernels matched with ours, never an fmul,
 * ffma, fmin or iadd). Its cr form is the vdst one (bit 15), Apple's bit for
 * bit (smin cr2, ^r8, u26 is 22112e354702) */
static bool
a3_cr_snext(const agx_instr *J)
{
   return (agx_g15_texops() & AGX_G15_TEXOPS_SDIRECT) &&
          J->op == AGX_OPCODE_ICMPSEL;
}

/* Whether J packs with its result in cr (a trial pack, as a3_takes_wait) */
static bool
a3_takes_cr(const agx_instr *J, unsigned cr, unsigned scratch_B)
{
   agx_instr K = *J;
   struct util_dynarray emission, fixups;
   jmp_buf trial;
   volatile bool ok = false;

   K.g15_cr_dst = cr + 1;
   util_dynarray_init(&emission, NULL);
   util_dynarray_init(&fixups, NULL);

   if (!setjmp(trial))
      ok = a3_pack_hinted(&emission, &fixups, &K, scratch_B, &trial).n > 0;

   util_dynarray_fini(&emission);
   util_dynarray_fini(&fixups);
   return ok;
}

/* nocollect: slot's word, register r, from the copy that wrote it; returns
 * whether the copy was dropped */
static bool
a3_tex_nocollect(agx_block *block, agx_instr *I, unsigned slot, unsigned r)
{
   agx_instr *J = list_entry(I->link.prev, agx_instr, link);

   for (; &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link)) {
      if (a3_writes_reg(J, r, 2)) {
         if (!a3_is_mov32(J) || J->dest[0].value != r)
            return false;
         break;
      }

      if (a3_reads_reg(J, r, 2))
         return false;
   }

   if (&J->link == &block->instructions)
      return false;

   agx_index S = J->src[0];
   bool discard = S.discard;

   /* S holds the word up to the texture; a last use of it in between moves
    * to the cr's mov, which reads it later */
   if (S.type == AGX_INDEX_REGISTER) {
      for (agx_instr *K = list_entry(J->link.next, agx_instr, link); K != I;
           K = list_entry(K->link.next, agx_instr, link)) {
         if (a3_writes_reg(K, S.value, 2))
            return false;
      }

      for (agx_instr *K = list_entry(J->link.next, agx_instr, link); K != I;
           K = list_entry(K->link.next, agx_instr, link)) {
         agx_foreach_src(K, s) {
            if (a3_reg_overlaps(K->src[s], S.value, 2) && K->src[s].discard) {
               K->src[s].discard = false;
               discard = true;
            }
         }
      }
   } else {
      discard = false;
   }

   S.discard = discard;
   S.cache = false;
   I->g15_cr_src[slot] = S;
   agx_remove_instruction(J);
   return true;
}

/* Whether K may run before M, which stands before it */
static bool
a3_passes(const agx_instr *K, const agx_instr *M)
{
   unsigned r = K->dest[0].value, n = agx_index_size_16(K->dest[0]);
   if (a3_reads_reg(M, r, n) || a3_writes_reg(M, r, n))
      return false;

   agx_foreach_reg_src(K, s) {
      n = agx_index_size_16(K->src[s]);

      /* What M gives, or a register whose last read K is */
      if (a3_writes_reg(M, K->src[s].value, n) ||
          (K->src[s].discard && a3_reads_reg(M, K->src[s].value, n)))
         return false;
   }

   return true;
}

/* An ALU instruction that runs where it stands: no condition code, no wait */
static bool
a3_is_free_alu(const agx_instr *K)
{
   switch (K->op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_MOV_IMM:
      return K->nr_dests == 1 && K->dest[0].type == AGX_INDEX_REGISTER &&
             !K->g15_cr_dst && !K->g15_wait;
   default:
      return false;
   }
}

static bool a3_is_tex(const agx_instr *I);

/* Whether the next texture reads K's result, which may write its cr */
static bool
a3_feeds_texture(agx_block *block, const agx_instr *K)
{
   unsigned r = K->dest[0].value, n = agx_index_size_16(K->dest[0]);
   agx_instr *M = list_entry(K->link.next, agx_instr, link);

   for (; &M->link != &block->instructions;
        M = list_entry(M->link.next, agx_instr, link)) {
      if (a3_is_tex(M))
         return a3_reads_reg(M, r, n);
      if (a3_writes_reg(M, r, n))
         return false;
   }

   return false;
}

/* fillgap: a float op's result right before its texture takes a register and a
 * mov, as Apple's compiler has no fmul, ffma or fadd into a cr there. One of
 * the instructions after the texture goes between the two, where it neither
 * gives the texture anything nor waits for it. */
static bool
a3_tex_fill_gap(agx_block *block, agx_instr *I)
{
   agx_instr *K = list_entry(I->link.next, agx_instr, link);

   for (unsigned ahead = 0; ahead < 8 && &K->link != &block->instructions;
        ++ahead, K = list_entry(K->link.next, agx_instr, link)) {
      if (!a3_is_free_alu(K)) {
         if (a3_is_tex(K) && !K->g15_wait)
            continue;
         return false;
      }

      bool free = !a3_feeds_texture(block, K);
      for (agx_instr *M = I; free && M != K;
           M = list_entry(M->link.next, agx_instr, link))
         free = a3_passes(K, M);

      if (free) {
         agx_remove_instruction(K);
         list_addtail(&K->link, &I->link);
         return true;
      }
   }

   return false;
}

/* wordgap: whether I packs a word of its own behind its coordinates (a level,
 * a bias, an offset, a minimum, a compare's reference), which then stands
 * between the last coordinate's writer and the read. Apple's do so: ffma cr0,
 * ffma cr1, pack_smpir2 cr3, texture_sample in Cyberpunk 2077's compute
 * shaders. */
static bool
a3_tex_packs_word(const agx_instr *I)
{
   return (agx_g15_texops() & AGX_G15_TEXOPS_WORDGAP) &&
          (a3_tex_lod_word(I) || a3_tex_offset_in_word(I) ||
           a3_tex_minlod(I) || I->shadow);
}

/* direct: the last writer of register R, slot's word, writes the cr. Not
 * across a pixel fence: a fragment's crs are written after its wait for 0x200
 * (agx_emit_tex; before it, neighbouring primitives read each other's
 * coordinates) */
static void
a3_tex_direct(agx_context *ctx, agx_block *block, agx_instr *I, unsigned slot,
              unsigned R, bool direct)
{
   unsigned between = 0;
   agx_instr *J = list_entry(I->link.prev, agx_instr, link);

   for (; &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link), ++between) {
      if (J->op == AGX_OPCODE_WAIT || J->op == AGX_OPCODE_WAIT_PIX ||
          agx3_cr_count(J))
         return;

      if (a3_writes_reg(J, R, 2)) {
         unsigned cr = I->g15_cr + slot;

         if (a3_cr_producer(J, direct) && J->dest[0].value == R &&
             a3_takes_cr(J, cr, ctx->scratch_size_B) &&
             (between > 0 || a3_cr_iproducer(J) || a3_cr_snext(J) ||
              a3_tex_packs_word(I) ||
              ((agx_g15_texops() & AGX_G15_TEXOPS_FILLGAP) &&
               a3_tex_fill_gap(block, I)))) {
            J->g15_cr_dst = cr + 1;
            I->g15_cr_direct |= BITFIELD_BIT(slot);
            I->g15_cr_src[slot] = agx_null();
         }

         return;
      }

      if (a3_reads_reg(J, R, 2))
         return;
   }
}

/* AGX_G15_TEXOPS=vdirect, a st_var's flags (g15_cr_direct): its value's
 * writer wrote its cr; it reads an earlier st_var's cr (vary_cr set by that
 * one), with no mov; a later st_var reads its cr again (no last-use mark) */
#define A3_VARY_DIRECT BITFIELD_BIT(0)
#define A3_VARY_SHARED BITFIELD_BIT(1)
#define A3_VARY_AGAIN  BITFIELD_BIT(2)

/* AGX_G15_TEXOPS=vdirect: a value two outputs take goes to one cr that both
 * st_vars read, as Apple's vertex shaders (st_var cr20, 3, 1 then st_var
 * ^cr20, 19, 4 in D3DMetal's b18462f1), and the last writer of a varying's
 * value writes its st_var's cr, as Apple's (fadd cr3, ^r0, u27, group 3, then
 * st_var ^cr3, 3, 3, wait 3 in 911cc26a), so that a3_st_vary makes no mov.
 *
 * The later st_vars of the value: in the block, before the value's register
 * is written, with no texture or image write between (they take crs from
 * cr0), and within A3_VARY_CRS_DIRECT - 1 st_vars, so that none between takes
 * the cr in its turn. A read of a cr after a read needs no wait.
 *
 * The writer, as a3_tex_direct: the value dies at its last st_var (its
 * liveness) and no other instruction reads it after the writer; nothing
 * between the writer and the st_var writes its register, waits, or uses a cr
 * but another st_var's own (one with another cr: the crs pending at the
 * writer are the st_var's, and the caller has found none due for the
 * st_var's); and the writer packs with the cr as its destination. The
 * writer's cr write is in group 0, as the mov's, which the st_var waits for.
 */
static void
a3_vary_direct(agx_context *ctx, agx_block *block, agx_instr *I)
{
   agx_index value = I->src[1];
   unsigned cr = I->vary_cr;

   if (value.type != AGX_INDEX_REGISTER || value.size != AGX_SIZE_32 ||
       (I->g15_cr_direct & A3_VARY_SHARED))
      return;

   agx_instr *last = I;
   bool other = false;
   unsigned turns = 0;

   for (agx_instr *K = list_entry(I->link.next, agx_instr, link);
        &K->link != &block->instructions;
        K = list_entry(K->link.next, agx_instr, link)) {
      if (K->op == AGX_OPCODE_ST_VARY) {
         if (++turns >= A3_VARY_CRS_DIRECT - 1)
            break;

         agx_index v = K->src[1];
         if (v.type == AGX_INDEX_REGISTER && v.size == AGX_SIZE_32 &&
             v.value == value.value && !(K->g15_cr_direct & A3_VARY_SHARED)) {
            K->g15_cr_direct = A3_VARY_SHARED;
            K->vary_cr = cr;
            last->g15_cr_direct |= A3_VARY_AGAIN;
            last = K;
            continue;
         }
      } else if (agx3_cr_count(K)) {
         break;
      }

      if (a3_writes_reg(K, value.value, 2))
         break;

      other |= a3_reads_reg(K, value.value, 2);
   }

   /* The value dies at its last st_var: the registers' liveness, not the
    * last-use hint, which a divergent block's sources do not get */
   BITSET_DECLARE(live, AGX_NUM_REGS);
   a3_live_after(block, last, live);
   if (other || BITSET_TEST_RANGE(live, value.value, value.value + 1))
      return;

   for (agx_instr *J = list_entry(I->link.prev, agx_instr, link);
        &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link)) {
      if (J->op == AGX_OPCODE_WAIT || J->op == AGX_OPCODE_WAIT_PIX)
         return;

      if (agx3_cr_count(J) &&
          !(J->op == AGX_OPCODE_ST_VARY && J->vary_cr != cr))
         return;

      if (a3_writes_reg(J, value.value, 2)) {
         if (a3_cr_producer(J, true) && J->dest[0].value == value.value &&
             a3_takes_cr(J, cr, ctx->scratch_size_B)) {
            J->g15_cr_dst = cr + 1;
            I->g15_cr_direct |= A3_VARY_DIRECT;
         }

         return;
      }

      if (a3_reads_reg(J, value.value, 2))
         return;
   }
}

/* The emission order of a texture's slots (a3_texture): the coordinates, the
 * LOD word's pack (a gradient read's minimum), then the gradients */
static const uint8_t a3_cr_slot_order[AGX_G15_CR_SLOTS] = {
   0, 1, 2, 3, AGX_G15_CR_MIN, 4, 5, 6, 7, 8, 9,
};

/* The register whose 32-bit word slot's mov to its cr reads (or, for
 * AGX_G15_CR_MIN, whose low half a gradient read's pack_smpir reads), or ~0
 * for none: the coordinates (but a layer that goes through the LOD word), the
 * gradients, a gradient read's minimum */
static unsigned
a3_tex_slot_reg(const agx_instr *I, unsigned slot)
{
   if (slot >= 4) {
      agx_index lod = I->src[1];
      if (lod.type != AGX_INDEX_REGISTER || lod.size != AGX_SIZE_32)
         return ~0u;

      if (slot == AGX_G15_CR_MIN)
         return I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN
                   ? lod.value + 2 * lod.channels_m1
                   : ~0u;

      return slot - 4 < a3_tex_grad_words(I) ? lod.value + 2 * (slot - 4)
                                               : ~0u;
   }

   agx_index coords = I->src[0];
   if (coords.type != AGX_INDEX_REGISTER || coords.size != AGX_SIZE_32)
      return ~0u;

   bool word = a3_tex_lod_word(I) || a3_tex_offset_in_word(I);
   for (unsigned c = 0; c < a3_tex_coords(I); ++c) {
      if (a3_tex_slot(I, c) == slot && !(word && slot == 3))
         return coords.value + 2 * c;
   }

   return ~0u;
}

static bool
a3_is_tex(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD;
}

/* The slots of texture T that read register r's word, or 0 where T reads r
 * otherwise too (another source, a layer in the LOD word, a slot already
 * sourced from elsewhere) */
static unsigned
a3_tex_slots_reading(const agx_instr *T, unsigned r)
{
   if (!a3_is_tex(T))
      return 0;

   unsigned slots = 0;
   for (unsigned k = 0; k < AGX_G15_CR_SLOTS; ++k) {
      if (a3_reg_overlaps(T->g15_cr_src[k], r, 2) ||
          ((T->g15_cr_direct & BITFIELD_BIT(k)) && a3_tex_slot_reg(T, k) == r))
         return 0;

      if (a3_tex_slot_reg(T, k) == r)
         slots |= BITFIELD_BIT(k);
   }

   /* the coordinate and gradient vectors read r at those slots alone */
   agx_foreach_src(T, s) {
      if (!a3_reg_overlaps(T->src[s], r, 2))
         continue;

      if (s > 1)
         return 0;

      bool slot_word = false;
      u_foreach_bit(k, slots)
         slot_word |= (k >= 4) == (s == 1);

      if (!slot_word)
         return 0;
   }

   return slots;
}

/* A register read by several movs of one texture: the last use is the last
 * in emission order */
static void
a3_tex_last_discard(agx_instr *I)
{
   for (unsigned i = 0; i < AGX_G15_CR_SLOTS; ++i) {
      agx_index *k = &I->g15_cr_src[a3_cr_slot_order[i]];
      for (unsigned j = i + 1; j < AGX_G15_CR_SLOTS; ++j) {
         agx_index *l = &I->g15_cr_src[a3_cr_slot_order[j]];
         if (k->type == AGX_INDEX_REGISTER && a3_reg_overlaps(*l, k->value, 2)) {
            l->discard |= k->discard;
            k->discard = false;
         }
      }
   }
}

/* AGX_G15_TEXOPS=grads: nocollect for word r of I, read by I and maybe by
 * textures after it. J, r's last writer before I, is a plain 32-bit copy of S
 * that nothing reads on the way; every reader of r from I up to r's next
 * write in the block (or the block's end, where r is dead) is a texture that
 * reads it at slots alone; nothing writes S before the last of them reads it.
 * Then each such slot reads S, and J is dropped. Returns the number of
 * readers, 0 where nothing changed. */
static unsigned
a3_tex_nocollect_all(agx_block *block, agx_instr *I, unsigned r)
{
   agx_instr *J = list_entry(I->link.prev, agx_instr, link);

   for (; &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link)) {
      if (a3_writes_reg(J, r, 2)) {
         if (!a3_is_mov32(J) || J->dest[0].value != r)
            return 0;
         break;
      }

      if (a3_reads_reg(J, r, 2))
         return 0;
   }

   if (&J->link == &block->instructions)
      return 0;

   agx_index S = J->src[0];
   if (a3_reg_overlaps(S, r, 2))
      return 0;

   struct {
      agx_instr *T;
      unsigned slots;
   } rd[8];
   unsigned nr = 0;
   bool written = false;

   for (agx_instr *K = I; &K->link != &block->instructions;
        K = list_entry(K->link.next, agx_instr, link)) {
      if (a3_reads_reg(K, r, 2)) {
         unsigned slots = a3_tex_slots_reading(K, r);
         if (!slots || nr == ARRAY_SIZE(rd))
            return 0;

         rd[nr].T = K;
         rd[nr].slots = slots;
         nr++;
      }

      if (a3_writes_reg(K, r, 2)) {
         written = true;
         break;
      }
   }

   if (!nr || rd[0].T != I ||
       (!written && BITSET_TEST_COUNT(block->reg_live_out, r, 2)))
      return 0;

   agx_instr *last = rd[nr - 1].T;

   /* S holds the word up to the last reader's movs; a uniform store (a
    * preamble's) may change a uniform */
   for (agx_instr *K = list_entry(J->link.next, agx_instr, link); K != last;
        K = list_entry(K->link.next, agx_instr, link)) {
      if ((S.type == AGX_INDEX_REGISTER && a3_writes_reg(K, S.value, 2)) ||
          (S.type == AGX_INDEX_UNIFORM && K->op == AGX_OPCODE_UNIFORM_STORE))
         return 0;
   }

   /* A last use of S on the way moves to the last mov, unless the last
    * reader reads S itself after its movs */
   bool discard = S.type == AGX_INDEX_REGISTER && S.discard;
   if (S.type == AGX_INDEX_REGISTER) {
      for (agx_instr *K = list_entry(J->link.next, agx_instr, link); K != last;
           K = list_entry(K->link.next, agx_instr, link)) {
         agx_foreach_src(K, s) {
            if (a3_reg_overlaps(K->src[s], S.value, 2) && K->src[s].discard) {
               K->src[s].discard = false;
               discard = true;
            }
         }
      }

      if (a3_reads_reg(last, S.value, 2))
         discard = false;
   }

   S.discard = false;
   S.cache = false;

   for (unsigned i = 0; i < nr; ++i) {
      u_foreach_bit(k, rd[i].slots)
         rd[i].T->g15_cr_src[k] = S;
   }

   u_foreach_bit(k, rd[nr - 1].slots) {
      last->g15_cr_src[k].discard = discard;
      break;
   }

   a3_tex_last_discard(last);
   agx_remove_instruction(J);
   return nr;
}

/* AGX_G15_TEXOPS=grads: a3_texops_crs over every slot, the gradients and the
 * minimum too */
static void
agx3_texops_crs_all(agx_context *ctx, agx_block *block, agx_instr *I,
                    bool due)
{
   uint32_t ops = agx_g15_texops();

   BITSET_DECLARE(live, AGX_NUM_REGS);
   a3_live_after(block, I, live);

   for (unsigned slot = 0; slot < AGX_G15_CR_SLOTS; ++slot) {
      unsigned r = a3_tex_slot_reg(I, slot);

      /* a slot an earlier texture's copy already sources */
      if (r == ~0u || !agx_is_null(I->g15_cr_src[slot]))
         continue;

      unsigned slots = a3_tex_slots_reading(I, r);
      if (!(slots & BITFIELD_BIT(slot)))
         continue;

      unsigned R = r;
      unsigned nr = 0;
      if (ops & AGX_G15_TEXOPS_NOCOLLECT)
         nr = a3_tex_nocollect_all(block, I, r);

      if (nr) {
         /* S's producer may write the cr where S dies at the texture */
         agx_index S = I->g15_cr_src[slot];
         if (nr > 1 || S.type != AGX_INDEX_REGISTER ||
             (BITSET_TEST_COUNT(live, S.value, 2) &&
              !a3_writes_reg(I, S.value, 2)))
            continue;
         R = S.value;
      } else if (BITSET_TEST_COUNT(live, r, 2) && !a3_writes_reg(I, r, 2)) {
         continue;
      }

      /* the minimum is packed, not moved; a word in several slots */
      if (due || slot == AGX_G15_CR_MIN || util_bitcount(slots) > 1)
         continue;

      /* R read by another slot's mov, or by the texture */
      bool shared = false;
      for (unsigned k = 0; k < AGX_G15_CR_SLOTS; ++k)
         shared |= k != slot && a3_reg_overlaps(I->g15_cr_src[k], R, 2);
      agx_foreach_src(I, s)
         shared |= R != r && a3_reg_overlaps(I->src[s], R, 2);

      if (!shared)
         a3_tex_direct(ctx, block, I, slot, R, ops & AGX_G15_TEXOPS_DIRECT);
   }

   a3_tex_last_discard(I);
}

static void
agx3_texops_crs(agx_context *ctx, agx_block *block, agx_instr *I, bool due)
{
   uint32_t ops = agx_g15_texops();

   if (ops & AGX_G15_TEXOPS_GRADS) {
      agx3_texops_crs_all(ctx, block, I, due);
      return;
   }
   agx_index coords = I->src[0];

   if (coords.type != AGX_INDEX_REGISTER || coords.size != AGX_SIZE_32)
      return;

   BITSET_DECLARE(live, AGX_NUM_REGS);
   a3_live_after(block, I, live);

   bool word = a3_tex_lod_word(I) || a3_tex_offset_in_word(I);
   unsigned n = a3_tex_coords(I);

   for (unsigned c = 0; c < n; ++c) {
      unsigned slot = a3_tex_slot(I, c);
      unsigned r = coords.value + 2 * c;

      /* the layer of a LOD word goes through pack_smpir */
      if (word && slot == 3)
         continue;

      /* a source of the texture's but its coordinates (a LOD, an offset),
       * or the word live past it */
      bool other = false;
      agx_foreach_src(I, s)
         other |= s != 0 && a3_reg_overlaps(I->src[s], r, 2);

      if (other || (BITSET_TEST_COUNT(live, r, 2) && !a3_writes_reg(I, r, 2)))
         continue;

      unsigned R = r;
      if ((ops & AGX_G15_TEXOPS_NOCOLLECT) &&
          a3_tex_nocollect(block, I, slot, r)) {
         /* S's producer may write the cr where S dies at the texture */
         agx_index S = I->g15_cr_src[slot];
         if (S.type != AGX_INDEX_REGISTER ||
             (BITSET_TEST_COUNT(live, S.value, 2) &&
              !a3_writes_reg(I, S.value, 2)))
            continue;
         R = S.value;
      }

      if (due)
         continue;

      /* R read by another slot's mov, or by the texture */
      bool shared = false;
      for (unsigned k = 0; k < 4; ++k)
         shared |= k != slot && a3_reg_overlaps(I->g15_cr_src[k], R, 2);
      agx_foreach_src(I, s)
         shared |= R != r && a3_reg_overlaps(I->src[s], R, 2);

      if (!shared)
         a3_tex_direct(ctx, block, I, slot, R,
                       ops & AGX_G15_TEXOPS_DIRECT);
   }

   /* one register read by several slots' movs: the last use is the last
    * slot's (they are packed in slot order) */
   for (unsigned k = 0; k < 4; ++k) {
      for (unsigned l = k + 1; l < 4; ++l) {
         if (I->g15_cr_src[k].type == AGX_INDEX_REGISTER &&
             a3_reg_overlaps(I->g15_cr_src[l], I->g15_cr_src[k].value, 2)) {
            I->g15_cr_src[l].discard |= I->g15_cr_src[k].discard;
            I->g15_cr_src[k].discard = false;
         }
      }
   }
}

/* An image write's tuple (a3_image_write): the cr, from its first, of
 * coordinate c (src 1) or data word c (src 0). With two coordinates (2D, a 1D
 * array's layer as the second): x, y, data x, data y in slots 0-3, data z
 * and w in 6 and 7. A 2D array's layer is slot 3 and moves data y to slot 5;
 * a 3D image's z is slot 2 and moves the data to slots 4-7. */
static unsigned
a3_imgw_slot(const agx_instr *I, unsigned src, unsigned c)
{
   static const uint8_t data_slots[3][4] = {
      {2, 3, 6, 7}, /* two coordinates */
      {2, 5, 6, 7}, /* an array's layer */
      {4, 5, 6, 7}, /* a 3D image's z */
   };
   bool is_3d = I->dim == AGX_DIM_3D;

   if (src == 1)
      return c < 2 ? c : (is_3d ? 2 : 3);

   unsigned ncoords = I->src[1].channels_m1 + 1;
   return data_slots[ncoords > 2 ? (is_3d ? 2 : 1) : 0][c];
}

/* AGX_G15_TEXOPS=imgw (with nocollect): an image write's words as a
 * texture's coordinates (a3_tex_nocollect). Apple's code moves each
 * coordinate and data word to its cr from the register that holds it
 * (Cyberpunk 2077's 568be6d3 in D3DMetal's cache: umin cr0, r0, u23; mov cr4,
 * r3), where Mesa copied the words into a coordinate and a data vector first
 * (agx_emit_collect) and moved them from there: seven copies a 3D write, in
 * its loops too (e8baa08f's slice loop, 50 instructions an iteration). The
 * movs stay at the write, so the tuple's waits do not change. g15_cr_src is
 * indexed by the cr's slot in the tuple; a register several slots read is
 * last used by the last mov packed (coordinates, then data). */
static void
agx3_imgw_nocollect(agx_block *block, agx_instr *I)
{
   unsigned slot[7], reg[7], src[7], n = 0;

   for (unsigned s = 0; s < 2; ++s) {
      agx_index v = I->src[s];
      if (v.type != AGX_INDEX_REGISTER || v.size != AGX_SIZE_32)
         continue;

      unsigned words = s == 1 ? v.channels_m1 + 1 : 4;
      for (unsigned c = 0; c < words; ++c) {
         slot[n] = a3_imgw_slot(I, s, c);
         reg[n] = v.value + 2 * c;
         src[n++] = s;
      }
   }

   BITSET_DECLARE(live, AGX_NUM_REGS);
   a3_live_after(block, I, live);

   for (unsigned i = 0; i < n; ++i) {
      unsigned r = reg[i];

      /* another source of the write's (the other vector, the base, the
       * index), or the word live past it */
      bool other = false;
      agx_foreach_src(I, s)
         other |= s != src[i] && a3_reg_overlaps(I->src[s], r, 2);

      if (other || (BITSET_TEST_COUNT(live, r, 2) && !a3_writes_reg(I, r, 2)))
         continue;

      a3_tex_nocollect(block, I, slot[i], r);
   }

   /* packed order: the coordinates' slots, then the data's (the order the
    * list was built in) */
   for (unsigned i = 0; i < n; ++i) {
      agx_index *k = &I->g15_cr_src[slot[i]];
      for (unsigned j = i + 1; j < n; ++j) {
         agx_index *l = &I->g15_cr_src[slot[j]];
         if (k->type == AGX_INDEX_REGISTER && a3_reg_overlaps(*l, k->value, 2)) {
            l->discard |= k->discard;
            k->discard = false;
         }
      }
   }
}

/* agx3_assign_crs's counters, which run on in layout order */
struct a3_crs {
   unsigned next_vary, next_imgw, last_tex;
};

/* AGX_G15_LAT=crshare. Apple's code writes a coordinate once and reads it in
 * every texture that takes it (Cyberpunk 2077's lighting shader: seven fetches
 * at cr12), q1 saying which is the last; Mesa wrote it for each. Within a
 * block, a 2D or 2D array texture whose words are those of one before it, of the
 * same kind, reads its crs, and its copies go. The crs stay reserved from the first
 * such texture to the last (a3_crs_block), at most A3_SHARE_MAX quads at a
 * time, and no other instruction with crs of its own comes between. */
#define A3_SHARE_MAX 4

struct a3_word {
   const agx_instr *def; /* the last writer in the block, null for none */
   unsigned type, value;
};

/* The value of the 32-bit register r before I, through plain copies */
static struct a3_word
a3_word_before(agx_block *block, const agx_instr *I, unsigned r)
{
   struct a3_word w = {.type = AGX_INDEX_REGISTER, .value = r};
   agx_instr *J = list_entry(I->link.prev, agx_instr, link);

   for (; &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link)) {
      if (!a3_writes_reg(J, w.value, 2))
         continue;

      if (!a3_is_mov32(J) || J->dest[0].value != w.value) {
         w.def = J;
         return w;
      }

      w.type = J->src[0].type;
      w.value = J->src[0].value;
      if (w.type != AGX_INDEX_REGISTER)
         return w;
   }

   return w;
}

static bool
a3_tex_flat(const agx_instr *I)
{
   return I->dim == AGX_DIM_1D || I->dim == AGX_DIM_1D_ARRAY ||
          I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY;
}

/* Coordinate words (and a layer's) and nothing else in crs */
static bool
a3_tex_sharable(const agx_instr *I)
{
   return a3_is_tex(I) && a3_tex_flat(I) && a3_tex_crs(I) <= 4 &&
          !I->shadow && !a3_tex_lod_word(I) && !a3_tex_offset_in_word(I) &&
          I->src[0].type == AGX_INDEX_REGISTER &&
          I->src[0].size == AGX_SIZE_32;
}

/* Whether each texture of the block that may share its crs reads a pair */
static bool
a3_share_pairs(agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (a3_tex_sharable(I) && a3_tex_crs(I) != 2)
         return false;
   }

   return true;
}

/* Drop the copy that wrote register r, where I alone read it */
static void
a3_drop_copy(agx_block *block, agx_instr *I, unsigned r)
{
   BITSET_DECLARE(live, AGX_NUM_REGS);
   a3_live_after(block, I, live);

   agx_foreach_src(I, s) {
      if (s != 0 && a3_reg_overlaps(I->src[s], r, 2))
         return;
   }

   if (BITSET_TEST_COUNT(live, r, 2) && !a3_writes_reg(I, r, 2))
      return;

   agx_instr *J = list_entry(I->link.prev, agx_instr, link);
   for (; &J->link != &block->instructions;
        J = list_entry(J->link.prev, agx_instr, link)) {
      if (a3_writes_reg(J, r, 2)) {
         if (a3_is_mov32(J) && J->dest[0].value == r)
            agx_remove_instruction(J);
         return;
      }

      if (a3_reads_reg(J, r, 2))
         return;
   }
}

/* The first cr a3_crs_block keeps a shared read's crs from: cr8, or cr12 in a
 * block with a texture that may take more than four from cr0 */
static unsigned
a3_block_share_lo(agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (a3_is_tex(I) && (a3_tex_crs(I) > 4 || !a3_tex_flat(I)))
         return 12;
   }

   return 8;
}

/* Whether block ends with an if (and the jump over its then side), which the
 * block after it, its then side, follows for the lanes that take it: a while
 * where the if had no level of its own (agx_opt_tail_ifs) */
static bool
a3_block_ends_if(agx_block *block)
{
   agx_foreach_instr_in_block_rev(block, I) {
      if (I->op == AGX_OPCODE_JMP_EXEC_NONE ||
          I->op == AGX_OPCODE_JMP_EXEC_NONE_AFTER)
         continue;

      return I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP ||
             I->op == AGX_OPCODE_WHILE_ICMP || I->op == AGX_OPCODE_WHILE_FCMP;
   }

   return false;
}

/* A texture read whose crs a later one may read (agx3_share_crs) */
struct a3_share_open {
   agx_instr *last;
   unsigned at, n;
   struct a3_word w[4];
};

/* AGX_G15_LAT=crxblock: a block's open reads at its end, for the block after
 * it in layout order: busy counts the shares open at each of its positions
 * (1-based, n of them) */
struct a3_share_carry {
   agx_block *block;
   unsigned n, nopen;
   uint8_t *busy;
   struct a3_share_open open[32];
};

/* Whether register r is written in block from F on (from its start for a
 * null F; past F alone with after) */
static bool
a3_reg_written_from(agx_block *block, const agx_instr *F, bool after,
                    unsigned r)
{
   bool on = F == NULL;

   agx_foreach_instr_in_block(block, J) {
      if (J == F) {
         on = true;
         if (after)
            continue;
      }

      if (on && a3_writes_reg(J, r, 2))
         return true;
   }

   return false;
}

/* Whether I, a read of block, takes the coordinates o (a read of the block
 * before, cy's) took: each word of I's (w, this block's) is either a uniform
 * or a constant o's is too, or a register nothing in this block wrote before
 * I, which holds o's word at the end of the block before: the register o
 * named, or the one o's word came through, unwritten since */
static bool
a3_share_carried(const struct a3_share_carry *cy,
                 const struct a3_share_open *o, const agx_instr *I,
                 const struct a3_word *w, unsigned nw)
{
   if (!o->last || o->n != nw || o->last->dim != I->dim)
      return false;

   for (unsigned c = 0; c < nw; ++c) {
      if (w[c].def)
         return false;

      if (w[c].type != AGX_INDEX_REGISTER) {
         if (o->w[c].def || o->w[c].type != w[c].type ||
             o->w[c].value != w[c].value)
            return false;
         continue;
      }

      unsigned v = w[c].value;
      bool named = v == o->last->src[0].value + 2 * c &&
                   !a3_reg_written_from(cy->block, o->last, false, v);
      bool through = o->w[c].type == AGX_INDEX_REGISTER &&
                     o->w[c].value == v &&
                     !a3_reg_written_from(cy->block, o->w[c].def, true, v);
      if (!named && !through)
         return false;
   }

   return true;
}

static void
agx3_share_crs(agx_block *block, struct a3_share_carry *cy)
{
   struct a3_share_open open[32];
   unsigned nopen = 0, n = 0;
   bool pairs = a3_share_pairs(block);
   unsigned max = pairs ? 2 * A3_SHARE_MAX : A3_SHARE_MAX;

   agx_foreach_instr_in_block(block, I)
      n++;

   uint8_t *busy = calloc(n + 1, 1);
   unsigned at = 0;

   /* AGX_G15_LAT=crxblock: the reads still open at the end of the block
    * before, where this block is the then side of the if that block ends
    * with (its only predecessor; Apple's denoisers read a tap's crs again
    * there), and keeps shared crs as that block does (a3_crs_block) */
   struct a3_share_open xo[32];
   unsigned nx = 0;
   if (cy && cy->block && cy->nopen && agx_num_predecessors(block) == 1 &&
       *util_dynarray_element(&block->predecessors, agx_block *, 0) ==
          cy->block &&
       a3_block_ends_if(cy->block) &&
       a3_share_pairs(cy->block) == pairs &&
       a3_block_share_lo(cy->block) == a3_block_share_lo(block)) {
      nx = cy->nopen;
      memcpy(xo, cy->open, nx * sizeof(xo[0]));
   }

   agx_foreach_instr_in_block_safe(block, I) {
      ++at;

      if (!a3_tex_sharable(I)) {
         /* its crs may be anywhere */
         if (agx3_cr_count(I) && !a3_is_tex(I))
            nopen = nx = 0;
         /* a fragment's crs from before its pixel fence are not kept, the
          * block's own shares' as the carried ones' */
         if (I->op == AGX_OPCODE_WAIT_PIX)
            nopen = nx = 0;
         continue;
      }

      struct a3_word w[4] = {0};
      unsigned nw = a3_tex_coords(I);
      for (unsigned c = 0; c < nw; ++c)
         w[c] = a3_word_before(block, I, I->src[0].value + 2 * c);

      int hit = -1;
      for (unsigned k = 0; k < nopen && hit < 0; ++k) {
         bool same = open[k].n == nw && open[k].last->dim == I->dim &&
                     open[k].at < at;
         for (unsigned c = 0; same && c < nw; ++c) {
            same = open[k].w[c].def == w[c].def &&
                   open[k].w[c].type == w[c].type &&
                   open[k].w[c].value == w[c].value;
         }
         if (same)
            hit = k;
      }

      if (hit >= 0) {
         bool room = true;
         for (unsigned i = open[hit].at; i <= at; ++i)
            room &= busy[i] < max;

         if (room) {
            /* the first's own position counts once */
            for (unsigned i = open[hit].at + (open[hit].last->g15_cr_from != NULL);
                 i <= at; ++i)
               busy[i]++;

            agx_instr *P = open[hit].last;
            I->g15_cr_from = P;
            P->g15_cr_keep = true;
            for (unsigned c = 0; c < nw; ++c)
               a3_drop_copy(block, I, I->src[0].value + 2 * c);
            I->src[0].discard = false;
         }

         open[hit].last = I;
         open[hit].at = at;
         continue;
      }

      /* A read of the block before at the same coordinates: its crs stay
       * reserved to that block's end and here up to I */
      for (unsigned k = 0; k < nx; ++k) {
         struct a3_share_open *o = &xo[k];
         if (!a3_share_carried(cy, o, I, w, nw))
            continue;

         unsigned first = o->at + (o->last->g15_cr_from != NULL);
         bool room = true;
         for (unsigned i = first; i <= cy->n; ++i)
            room &= cy->busy[i] < max;
         for (unsigned i = 1; i <= at; ++i)
            room &= busy[i] < max;

         if (room) {
            for (unsigned i = first; i <= cy->n; ++i)
               cy->busy[i]++;
            for (unsigned i = 1; i <= at; ++i)
               busy[i]++;

            agx_instr *P = o->last;
            I->g15_cr_from = P;
            P->g15_cr_keep = true;
            P->g15_cr_xkeep = true;
            for (unsigned c = 0; c < nw; ++c)
               a3_drop_copy(block, I, I->src[0].value + 2 * c);
            I->src[0].discard = false;
            o->last = NULL;
         }
         break;
      }

      /* a new share, or one that goes on from I in this block's words */
      unsigned k = nopen < ARRAY_SIZE(open) ? nopen++ : at % ARRAY_SIZE(open);
      open[k].last = I;
      open[k].at = at;
      open[k].n = nw;
      memcpy(open[k].w, w, sizeof(w));
   }

   if (cy) {
      free(cy->busy);
      cy->block = block;
      cy->n = n;
      cy->busy = busy;
      cy->nopen = nopen;
      memcpy(cy->open, open, nopen * sizeof(open[0]));
   } else {
      free(busy);
   }
}

/* The crs a texture read may name: 64 with AGX_G15_LAT=cr64 (its cr field's
 * high bit is bit 128, the 20-byte form's: AGX3.xml), 32 otherwise and for a
 * gather (not seen past cr31 in Apple's) */
static unsigned
a3_tex_cr_limit(const agx_instr *I)
{
   bool gather =
      I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->gather != AGX_GATHER_NONE;

   return !gather && (agx_g15_latency() & AGX_G15_LAT_CR64) ? 64 : A3_TEX_CRS;
}

/* One block's crs: pending holds the crs still being read per group on entry
 * and on return. With emit, the waits are inserted and the direct crs set;
 * the crs are assigned either way. keep holds the crs a read of the block
 * before keeps for one of this block on entry (AGX_G15_LAT=crxblock), and on
 * return those this block's keep for the next. */
static void
a3_crs_block(agx_context *ctx, agx_block *block, uint64_t *pending,
             struct a3_crs *c, bool emit, uint64_t *keep)
{
   /* crs a later texture of the block reads (agx3_share_crs): the quads from
    * share_lo up, clear of what another texture may take at cr0 */
   uint64_t reserved = *keep;
   unsigned share_lo = 8;
   unsigned share_step = 4;

   if (agx_g15_latency() & AGX_G15_LAT_CRSHARE) {
      share_step = a3_share_pairs(block) ? 2 : 4;
      share_lo = a3_block_share_lo(block);
   }

   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_WAIT)
         pending[I->scoreboard] = 0;

      uint64_t all = reserved;
      for (unsigned g = 0; g < A3_GROUPS; g++)
         all |= pending[g];

      uint64_t crs;
      bool tex = I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                 I->op == AGX_OPCODE_TEXTURE_LOAD ||
                 I->op == AGX_OPCODE_IMAGE_LOAD;

      if (I->op == AGX_OPCODE_ST_VARY || I->op == AGX_OPCODE_ST_CHILD_COUNT) {
         /* AGX_G15_TEXOPS=vdirect: a cr an output up to 32, as Apple's
          * vertex shaders (cr0-cr23 for D3DMetal's b18462f1's 25 outputs),
          * so that the ninth needs no wait for the first's and its writer
          * can write it (a3_vary_direct). A st_var that reads an earlier
          * one's cr keeps it, its turn passing */
         unsigned n = (agx_g15_texops() & AGX_G15_TEXOPS_VDIRECT)
                         ? A3_VARY_CRS_DIRECT
                         : A3_VARY_CRS;
         unsigned turn = (c->next_vary++) % n;
         if (!(I->op == AGX_OPCODE_ST_VARY &&
               (I->g15_cr_direct & A3_VARY_SHARED)))
            I->vary_cr = turn;
         crs = BITFIELD64_BIT(I->vary_cr);
      } else if (I->op == AGX_OPCODE_IMAGE_WRITE) {
         unsigned t = c->next_imgw++;
         for (unsigned i = 0; i < A3_IMGW_TUPLES; ++i) {
            unsigned cr = 8 * (1 + (t + i) % A3_IMGW_TUPLES);
            if (!(all & BITFIELD64_RANGE(cr, 8))) {
               t += i;
               break;
            }
         }
         I->vary_cr = 8 * (1 + t % A3_IMGW_TUPLES);
         crs = BITFIELD64_RANGE(I->vary_cr, 8);
      } else if (tex) {
         /* With AGX_G15_LAT=cr3d a 3D read takes a free quad too: 482 of the
          * 887 in Apple's Cyberpunk 2077 programs are not at cr0 (cr4, cr8,
          * cr12, cr16, cr28). Cubes: not seen there.
          *
          * A 1D or 2D read takes the lowest pair still free but the one
          * the texture before took, as Apple's (Grim Dawn's G-buffer shader
          * 10b36f20: cr2 and cr4 in turn down its chain of dependent
          * samples, cr0-cr7 in all, where the next pair in turn reached
          * cr31), and one with a LOD word the lowest such quad: at cr0 each
          * such read waited for the one before it, as Honeykrisp biases
          * every sample by its sampler's LOD bias (Apple's compiler takes a
          * uniform bias as F28 instead). The others keep cr0 (Apple's 3D
          * samples all read from cr0; other firsts not verified).
          *
          * With AGX_G15_LAT=crgrad a 1D or 2D read with gradients (eight
          * crs: the coordinates, the LOD word at cr3, the gradients from
          * cr4) takes the lowest free eight but the last's, as Apple's:
          * Cyberpunk 2077's G-buffer shader (fc060c36) reads its gradient
          * samples at cr0, cr8, cr16 and cr24 in turn, four in flight, where
          * at cr0 each waited for the one before it */
         unsigned span = a3_tex_crs(I);
         bool flat = a3_tex_flat(I) ||
                     (I->dim == AGX_DIM_3D &&
                      (agx_g15_latency() & AGX_G15_LAT_CR3D));
         bool octet = a3_tex_flat(I) && span > 4 && span <= 8 &&
                      (agx_g15_latency() & AGX_G15_LAT_CRGRAD);
         unsigned step = span == 2 ? 2 : octet ? 8 : 4;
         I->g15_cr = 0;
         if (I->g15_cr_from) {
            I->g15_cr = I->g15_cr_from->g15_cr;
         } else if (I->g15_cr_keep) {
            /* the lowest free pair, or one no later texture needs, after a
             * wait */
            unsigned cr = ~0u;
            for (unsigned k = share_lo; k < A3_TEX_CRS; k += share_step) {
               uint64_t m = BITFIELD64_RANGE(k, share_step);
               if (!(reserved & m) && (cr == ~0u || !(all & m))) {
                  cr = k;
                  if (!(all & m))
                     break;
               }
            }
            assert(cr != ~0u && "at most A3_SHARE_MAX quads, or twice the pairs");
            I->g15_cr = cr;
            c->last_tex = cr;
         } else if (span == 2 || octet ||
                    (flat && span <= 4 &&
                     !(agx_compiler_debug & AGX_DBG_CRQUAD0))) {
            /* None free: the lowest but the last, after a wait. Eight crs
             * from cr8 up may hold a shared coordinate a later read takes
             * (share_lo), which no wait frees: the lowest eight none
             * reserves, cr0 at the least */
            unsigned cr = c->last_tex == 0 ? step : 0;
            if (octet) {
               cr = 0;
               for (unsigned k = 0; k < A3_TEX_CRS; k += step) {
                  if (k != c->last_tex &&
                      !(reserved & BITFIELD64_RANGE(k, step))) {
                     cr = k;
                     break;
                  }
               }
            }
            /* AGX_G15_LAT=cr64: where cr0-cr31 are all held by reads in
             * flight, a free quad up to cr63 rather than a wait for one
             * (a3_tex_cr_limit), as Apple's: Cyberpunk 2077's r8g8 pass
             * (0a576c6b) writes ten fetches' coordinates to cr8-cr47, then
             * issues them together */
            unsigned lim = a3_tex_cr_limit(I);
            for (unsigned k = 0; k < lim; k += step) {
               if (k != c->last_tex && !(all & BITFIELD64_RANGE(k, span))) {
                  cr = k;
                  break;
               }
            }
            I->g15_cr = cr;
            c->last_tex = cr;
         }
         crs = BITFIELD64_RANGE(I->g15_cr, span);
      } else {
         /* Another instruction's crs (a vertex shader's texture fetch after
          * the point size's st_var: the fetch read the wrong texel) */
         crs = BITFIELD64_MASK(MIN2(agx3_cr_count(I), 64));
      }

      if (tex && I->g15_cr_keep)
         reserved |= crs;
      else if (tex && I->g15_cr_from)
         reserved &= ~crs;

      /* shared crs are read, not written */
      if (tex && I->g15_cr_from) {
         if (a3_tex_group(I) != A3_SYNC_G)
            pending[a3_tex_group(I)] |= crs;
         continue;
      }

      bool due = false;
      for (unsigned g = 0; g < A3_GROUPS; g++)
         due |= !!(pending[g] & crs);

      if (emit && tex && !(agx_compiler_debug & AGX_DBG_OLDBODY) &&
          (agx_g15_texops() &
           (AGX_G15_TEXOPS_DIRECT | AGX_G15_TEXOPS_NOCOLLECT)))
         agx3_texops_crs(ctx, block, I, due);
      else if (emit && tex && !due && !(agx_compiler_debug & AGX_DBG_OLDBODY))
         agx3_direct_crs(block, I);
      else if (emit && I->op == AGX_OPCODE_ST_VARY && !due &&
               (agx_g15_texops() & AGX_G15_TEXOPS_VDIRECT))
         a3_vary_direct(ctx, block, I);
      else if (emit && I->op == AGX_OPCODE_IMAGE_WRITE &&
               !(agx_compiler_debug & AGX_DBG_OLDBODY) &&
               (agx_g15_texops() & AGX_G15_TEXOPS_NOCOLLECT) &&
               (agx_g15_texops() & AGX_G15_TEXOPS_IMGW))
         agx3_imgw_nocollect(block, I);

      /* a st_var reading another's cr writes none: no wait for its reads */
      bool shared =
         I->op == AGX_OPCODE_ST_VARY && (I->g15_cr_direct & A3_VARY_SHARED);

      for (unsigned g = 0; g < A3_GROUPS && !shared; g++) {
         if (pending[g] & crs) {
            if (emit) {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               agx_wait(&b, g);
            }
            pending[g] = 0;
         }
      }

      if (I->op == AGX_OPCODE_ST_VARY || I->op == AGX_OPCODE_ST_CHILD_COUNT)
         pending[A3_VARY_G] |= crs;
      else if (I->op == AGX_OPCODE_IMAGE_WRITE)
         pending[0] |= crs;
      else if (tex && agx3_cr_count(I) && a3_tex_group(I) != A3_SYNC_G)
         pending[a3_tex_group(I)] |= crs;
   }

   *keep = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->g15_cr_xkeep)
         *keep |= BITFIELD64_RANGE(I->g15_cr, a3_tex_crs(I));
   }
}

/* One pass over the blocks in layout order. Without in, a loop header starts
 * with every cr of every group still being read (a back edge's state is not
 * known yet); with it (AGX_G15_LAT=crloop), each block starts with its in[]
 * as well, which the caller has grown to cover its back edges' out-states.
 * Returns whether an in-state grew. */
static bool
a3_crs_pass(agx_context *ctx, const unsigned *order,
            uint64_t (*in)[A3_GROUPS], uint64_t (*out)[A3_GROUPS], bool emit)
{
   struct a3_crs c = {.last_tex = ~0u};
   agx_block *prev = NULL;
   bool grew = false;
   uint64_t keep = 0;

   agx_foreach_block(ctx, block) {
      /* crs kept for a read of this block's (agx3_share_crs), which falls
       * through from prev alone */
      if (!prev || agx_num_predecessors(block) != 1 ||
          *util_dynarray_element(&block->predecessors, agx_block *, 0) != prev)
         keep = 0;

      uint64_t pending[A3_GROUPS] = {0};
      for (unsigned g = 0; g < A3_GROUPS; g++) {
         pending[g] = prev ? out[prev->index][g] : 0;
         agx_foreach_predecessor(block, pred) {
            if (!in && order[(*pred)->index] >= order[block->index])
               pending[g] = ~0ull;
            else
               pending[g] |= out[(*pred)->index][g];
         }

         if (in) {
            grew |= (pending[g] & ~in[block->index][g]) != 0;
            pending[g] |= in[block->index][g];
            in[block->index][g] = pending[g];
         }
      }

      a3_crs_block(ctx, block, pending, &c, emit, &keep);
      memcpy(out[block->index], pending, sizeof(pending));
      prev = block;
   }

   return grew;
}

/* agx_compute_postra_liveness, a shared read's coordinate vector unread
 * (a3_cr_shared) */
static void
a3_shared_liveness(agx_context *ctx)
{
   u_worklist worklist;
   agx_worklist_init(ctx, &worklist);

   agx_foreach_block(ctx, block) {
      BITSET_ZERO(block->reg_live_in);
      BITSET_ZERO(block->reg_live_out);
      agx_worklist_push_tail(&worklist, block);
   }

   while (!u_worklist_is_empty(&worklist)) {
      agx_block *blk = agx_worklist_pop_tail(&worklist);

      agx_foreach_successor(blk, succ)
         BITSET_OR(blk->reg_live_out, blk->reg_live_out, succ->reg_live_in);

      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, blk->reg_live_out, sizeof(live));

      agx_foreach_instr_in_block_rev(blk, I) {
         agx_foreach_reg_dest(I, d)
            BITSET_CLEAR_COUNT(live, I->dest[d].value,
                               agx_index_size_16(I->dest[d]));
         agx_foreach_reg_src(I, s) {
            if (s != 0 || !a3_cr_shared(I))
               BITSET_SET_COUNT(live, I->src[s].value,
                                agx_index_size_16(I->src[s]));
         }
      }

      if (BITSET_EQUAL(blk->reg_live_in, live))
         continue;

      memcpy(blk->reg_live_in, live, sizeof(live));
      agx_foreach_predecessor(blk, pred)
         agx_worklist_push_head(&worklist, *pred);
   }

   u_worklist_fini(&worklist);
}

void
agx3_assign_crs(agx_context *ctx)
{
   uint64_t (*out)[A3_GROUPS] = calloc(ctx->num_blocks, sizeof(*out));
   uint64_t (*in)[A3_GROUPS] = NULL;
   unsigned *order = calloc(ctx->num_blocks, sizeof(unsigned));
   unsigned n = 0;

   struct a3_share_carry *cy = NULL;
   if ((agx_g15_latency() & AGX_G15_LAT_CRSHARE) &&
       (agx_g15_latency() & AGX_G15_LAT_CRXBLK))
      cy = calloc(1, sizeof(*cy));

   agx_foreach_block(ctx, block) {
      order[block->index] = n++;
      if (agx_g15_latency() & AGX_G15_LAT_CRSHARE)
         agx3_share_crs(block, cy);
   }

   /* a shared read's coordinates are not read (a3_cr_shared): the registers'
    * liveness again without them */
   if (cy) {
      free(cy->busy);
      free(cy);
      a3_shared_liveness(ctx);
   }

   /* AGX_G15_LAT=crloop: the back edges' state to a fixed point, the
    * in-states only growing (so it ends: 64 bits a group), and the pass that
    * reaches it repeated with its waits; if none within 32 passes, the
    * headers' all-busy rule */
   if (agx_g15_latency() & AGX_G15_LAT_CRLOOP) {
      in = calloc(ctx->num_blocks, sizeof(*in));

      unsigned i = 0;
      while (a3_crs_pass(ctx, order, in, out, false) && ++i < 32)
         ;

      if (i == 32) {
         free(in);
         in = NULL;
      }
   }

   a3_crs_pass(ctx, order, in, out, true);

   free(in);
   free(out);
   free(order);
}

/* st_vary: G15 stores a varying from a coordinate register that an ALU
 * instruction wrote in a group (uvsw; demo15's transform writes cr0-cr3
 * in groups 0-3 and each st_var waits for its group). The value goes
 * through cr (agx3_assign_crs) in group 0; st_var waits for group 0
 * and frees the cr. It reads the cr in its own group, A3_VARY_G: in group
 * 0, each st_var's wait for its cr waited for the st_var before it too
 * (Apple's vertex shaders give each output a group of its own). The slot
 * counts 32-bit words, as G13's. G15 has no last flag: the IR's is
 * dropped. */
static void
a3_st_vary(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   agx_index slot = I->src[0];
   agx_index value = I->src[1];
   unsigned cr = I->vary_cr;

   if (value.size != AGX_SIZE_32)
      a3_fail(a, "st_vary of a value that is not 32-bit");

   /* AGX_G15_TEXOPS=vdirect (a3_vary_direct): the value's writer wrote the
    * cr, or an earlier st_var's mov or writer did; a later st_var reads it
    * again, so this one does not free it */
   if (!(I->g15_cr_direct & (A3_VARY_DIRECT | A3_VARY_SHARED)))
      a3_mov_cr(a, I, cr, value, emission);

   a3_begin(a, I, AGX3_ST_VAR, T_ST_VAR);
   a3_set(a, ST_VAR_CR,
          a3_kind_value(
             a, ST_VAR_CR, A3_CR, cr,
             (I->g15_cr_direct & A3_VARY_AGAIN) ? 0 : BITFIELD_BIT(A3_LU)));
   a3_set(a, ST_VAR_SLOT, a3_src9(a, ST_VAR_SLOT, slot));
   a3_set(a, ST_VAR_G, A3_VARY_G);
   a3_set(a, ST_VAR_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
}

/*
 * The mesh stages (mesh.md, from Apple's object and mesh programs of the
 * 2026-10-31 captures). The object stage's child count is a uvsw with no
 * slot (every slot bit clear), from a cr as st_vary's: thread t writes the
 * mesh grid's component t.
 */
static void
a3_st_child_count(struct a3 *a, const agx_instr *I,
                  struct util_dynarray *emission)
{
   agx_index value = I->src[0];
   unsigned cr = I->vary_cr;

   if (value.size != AGX_SIZE_32)
      a3_fail(a, "child count of a value that is not 32-bit");

   a3_mov_cr(a, I, cr, value, emission);

   a3_begin(a, I, AGX3_ST_VAR, T_ST_VAR);
   a3_set(a, ST_VAR_CR,
          a3_kind_value(a, ST_VAR_CR, A3_CR, cr, BITFIELD_BIT(A3_LU)));
   a3_set(a, ST_VAR_SLOT, 0);
   a3_set(a, ST_VAR_G, A3_VARY_G);
   a3_set(a, ST_VAR_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
}

static void
a3_wait_mask(struct a3 *a, const agx_instr *I, unsigned mask,
             struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_WAIT, T_WAIT);
   a3_set(a, WAIT_MASK, mask);
   a3_emit(a, emission);
}

/* The mesh epilogue's allocate_uvb delivers in group 0, which Apple's
 * epilogue waits for at its next instruction: here at once. */
static void
a3_allocate_uvb(struct a3 *a, const agx_instr *I,
                struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_ALLOCATE_UVB, T_ALLOC_UVB);
   a3_set(a, ALLOC_UVB_PRIMS, a3_src9(a, ALLOC_UVB_PRIMS, I->src[0]));
   a3_set(a, ALLOC_UVB_VERTS, a3_src9(a, ALLOC_UVB_VERTS, I->src[1]));
   a3_emit(a, emission);
   a3_wait_mask(a, I, BITFIELD_BIT(0), emission);
}

/* uvst: lane i moves the dword at the pair's address + 4i to its element + i.
 * The IR's immediate is the kind (bits 1:0) and AGX_UVB_STORE_WAIT. Apple's
 * 4-vertex epilogue waits for group 1 after its index uvst, its 256-vertex
 * one for groups 4 and 5 between chunks of vertex uvsts, which no
 * instruction in sight delivers in, and reuses an index uvst's registers at
 * once. Which group uvst delivers in is not known: where the epilogue asks
 * (after the indices, between chunks), this waits for every group. */
#define A3_UVST_WAIT 0x3f

static void
a3_uvb_store(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->src[0].type != AGX_INDEX_REGISTER || I->src[0].size != AGX_SIZE_64)
      a3_fail(a, "uvst of a value that is not a 64-bit register");

   a3_begin(a, I, AGX3_UVST, T_UVST);
   a3_set(a, UVST_PAIR, a3_reg(a, UVST_PAIR, I->src[0], 0, 0, 0));
   a3_set(a, UVST_KIND, I->imm & AGX_UVB_STORE_KIND);
   a3_emit(a, emission);

   if (I->imm & AGX_UVB_STORE_WAIT)
      a3_wait_mask(a, I, A3_UVST_WAIT, emission);
}

/* The tile formats G15 can move: its tile instructions have no format
 * (demo15 converts with fltnorm before tile_store) and pack 8-bit data
 * two per 16-bit register, where G13 has one per register */
static unsigned
a3_tile_type(const struct a3 *a, const agx_instr *I)
{
   switch (I->format) {
   case AGX_FORMAT_I8:
      /* A store's mask may name several bytes: its register holds them
       * packed in order, two to a 16-bit half (Apple's tile_store i8, xyz
       * from r3l_r3h, i8, xw from r0h). Loads stay one byte. */
      if (util_bitcount(I->mask) > 1 && I->op != AGX_OPCODE_ST_TILE)
         a3_fail(a, "8-bit tile load vector");
      return 2;
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      return 0;
   case AGX_FORMAT_I32:
      return 1;
   default:
      a3_fail(a, "tile format conversion (G15's tile data is raw)");
   }
}

/* ld_tile/st_tile (lldcol/lstcol): the sample mask and the pixel offset go
 * to the two 16-bit sources demo15 sets to 1 and 0 (the mapping and the
 * offset's unit are guesses); the load is synchronous in the IR, but a
 * fragment program's, which its first reader waits for (agx3_wait_tile_loads). */
static void
a3_tile(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool load = I->op == AGX_OPCODE_LD_TILE;
   agx_index reg = load ? I->dest[0] : I->src[0];
   agx_index samples = I->src[load ? 0 : 1];
   agx_index coords = I->src[load ? 1 : 2];
   unsigned r = load ? LD_TILE_REG : ST_TILE_REG;
   unsigned type = a3_tile_type(a, I);

   /* Explicit coordinates are x and y as two 16-bit halves (the compute
    * blit's local invocation id): the encoding names them as one 32-bit
    * register */
   if (I->explicit_coords && coords.type == AGX_INDEX_REGISTER &&
       coords.size == AGX_SIZE_16 && agx_channels(coords) == 2 &&
       !(coords.value & 1))
      coords = agx_register(coords.value, AGX_SIZE_32);

   a3_begin(a, I, load ? AGX3_TILE_LOAD : AGX3_TILE_STORE,
            load ? T_LD_TILE : T_ST_TILE);
   if (load)
      a3_set(a, LD_TILE_G, A3_SYNC_G);
   a3_set(a, r, a3_memreg(a, r, reg, type, a3_mem_mask[I->mask]));
   a3_set(a, r + 1, I->explicit_coords ? a3_reg(a, r + 1, coords, 0, 0, 0) : 0);
   a3_set(a, r + 2, a3_src9(a, r + 2, samples));
   a3_set(a, r + 3, a3_imm(a, r + 3, I->pixel_offset, false));
   a3_emit(a, emission);

   if (load && !I->g15_nosync)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* wait_pix/signal_pix (pixwait/pixrel), G13's masks. G13 releases its fences
 * at the end of the shader; demo15's fragment shader signals what it waited
 * for (0x20C) and its entry program the rest (0x2F3): G15's linked program
 * ends with a signal_pix of what it waited for (agx_fast_link), and its entry
 * program releases the others. demo15 waits for 0x200 and 0xC with two
 * instructions, each with its own flag (bit 34 for 0x200, bit 35 for 0xC);
 * what they mean is not known. Other fences are waited for without a flag
 * (a guess). */
static void
a3_pixwait(struct a3 *a, const agx_instr *I, unsigned mask, bool f0, bool f1,
           struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_WAIT_PIX, T_WAIT_PIX);
   a3_set(a, PIX_MASK, mask);
   a3_set(a, WAIT_PIX_F0, f0);
   a3_set(a, WAIT_PIX_F1, f1);
   a3_emit(a, emission);
}

static void
a3_pix(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   unsigned mask = I->writeout;

   if (mask >> 10)
      a3_fail(a, "pixel mask out of range");

   if (I->op == AGX_OPCODE_WAIT_PIX) {
      if (mask & 0x200)
         a3_pixwait(a, I, 0x200, true, false, emission);
      if (mask & 0xC)
         a3_pixwait(a, I, mask & 0xC, false, true, emission);
      if (mask & ~0x20C)
         a3_pixwait(a, I, mask & ~0x20C, false, false, emission);
      return;
   }

   a3_begin(a, I, AGX3_SIGNAL_PIX, T_SIG_PIX);
   a3_set(a, PIX_MASK, mask);
   a3_emit(a, emission);
}

/* ldcf (ldcfr): a coefficient register's A, B and C, as G13's ldcf of one
 * channel, in a load group the IR's synchronous ldcf waits for */
static void
a3_ldcf(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->channels != 1)
      a3_fail(a, "ldcf of more than one channel");

   a3_begin(a, I, AGX3_LDCF, T_LDCF);
   a3_set(a, LDCF_G, A3_SYNC_G);
   a3_set(a, LDCF_DST, a3_reg(a, LDCF_DST, I->dest[0], 0, 0, 0));
   a3_set(a, LDCF_CF, a3_src9(a, LDCF_CF, I->src[0]));
   a3_emit(a, emission);

   if (!I->g15_nosync)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* iter (f32interp): one instruction per channel, coefficient registers cf,
 * cf + 1, ...; synchronous. persp is Apple's flag on the iteration of W's
 * coefficients, whose result only the coefficient-register forms of rcp and
 * fmul that follow it in Apple's code consume (a plain read gives 0; the
 * compiler does not set it). G15 has no projected
 * iteration: agx_emit_load_vary lowers iterproj. Centroid and a dynamic
 * sample need itrcoords into a register first. */
static void
a3_iter(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   agx_index cf = I->src[0];
   agx_index sample = I->src[1];
   agx_index dest = I->dest[0];
   unsigned mode = 0;

   if (I->op == AGX_OPCODE_ITERPROJ)
      a3_fail(a, "iterproj (G15 iterates W, takes its reciprocal and "
                 "multiplies: agx_emit_load_vary)");

   if (cf.type != AGX_INDEX_IMMEDIATE)
      a3_fail(a, "iter with a coefficient register in a GPR");

   switch (I->interpolation) {
   case AGX_INTERPOLATION_CENTER:
      break;
   case AGX_INTERPOLATION_SAMPLE:
      if (sample.type != AGX_INDEX_IMMEDIATE || sample.value > 3)
         a3_fail(a, "iter at a dynamic sample (G15: itrcoords)");
      mode = 4 | sample.value;
      break;
   case AGX_INTERPOLATION_COORDS:
      /* At the coordinates itrcoords wrote to the register sample */
      if (I->perspective)
         a3_fail(a, "projected iter at coordinates");

      for (unsigned i = 0; i < I->channels; i++) {
         agx_index d = dest;
         d.value += i * (dest.size == AGX_SIZE_32 ? 2 : 1);

         a3_begin(a, I, AGX3_ITER_COORDS, T_ITER_COORDS);
         a3_set(a, ITER_COORDS_DST, a3_reg(a, ITER_COORDS_DST, d, 0, 0, 0));
         a3_set(a, ITER_COORDS_CF,
                a3_kind_value(a, ITER_COORDS_CF, A3_CF, cf.value + i, 0));
         a3_set(a, ITER_COORDS_CRD,
                a3_reg(a, ITER_COORDS_CRD, sample, 0, 0, 0));
         a3_emit(a, emission);
      }
      return;
   default:
      a3_fail(a, "iter at the centroid (G15: itrcoords)");
   }

   for (unsigned i = 0; i < I->channels; i++) {
      agx_index d = dest;
      d.value += i * (dest.size == AGX_SIZE_32 ? 2 : 1);

      a3_begin(a, I, AGX3_ITER, T_ITER);
      a3_set(a, ITER_DST, a3_reg(a, ITER_DST, d, 0, 0, 0));
      a3_set(a, ITER_CF, a3_kind_value(a, ITER_CF, A3_CF, cf.value + i, 0));
      a3_set(a, ITER_MODE, mode);
      a3_set(a, ITER_PERSP, I->perspective);
      a3_emit(a, emission);
   }
}

/* itrcoords: the coordinates of a sample by its index (bit 57 set), or of the
 * centroid of the coverage and the sample mask input (bit 57 clear), from a
 * 32-bit register: the index in its low half, or the two masks (AGX3.xml).
 * The compiler builds the 32-bit source as a vector of two 16-bit halves,
 * which register allocation aligns to a 32-bit register. Synchronous like
 * iter. */
static void
a3_itrcoords(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   agx_index src = I->src[0];

   if (I->interpolation != AGX_INTERPOLATION_SAMPLE &&
       I->interpolation != AGX_INTERPOLATION_CENTROID)
      a3_fail(a, "itrcoords of a location other than a sample or centroid");

   if (src.type == AGX_INDEX_REGISTER && src.size == AGX_SIZE_16 &&
       agx_channels(src) == 2 && !(src.value & 1)) {
      src.size = AGX_SIZE_32;
      src.channels_m1 = 0;
   }

   if (src.type != AGX_INDEX_REGISTER || src.size != AGX_SIZE_32)
      a3_fail(a, "itrcoords of a source other than a 32-bit register");

   a3_begin(a, I, AGX3_ITRCOORDS, T_ITRCOORDS);
   a3_set(a, ITRCOORDS_DST, a3_reg(a, ITRCOORDS_DST, I->dest[0], 0, 0, 0));
   a3_set(a, ITRCOORDS_SRC, a3_reg(a, ITRCOORDS_SRC, src, 0, 0, 0));
   a3_set(a, ITRCOORDS_SAMPLE, I->interpolation == AGX_INTERPOLATION_SAMPLE);
   a3_set(a, ITRCOORDS_DCACHE, 0);
   a3_emit(a, emission);
}

/* rcp_cf and fmul_cf: G15's perspective projection as Apple's compiler emits
 * it, the reciprocal of W's flagged iteration and a varying's iteration times
 * it, naming W's and the varying's coefficient registers (AGX3.xml). Their
 * registers are r0-r63 (register allocation's low_only). */
static void
a3_rcp_cf(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_RCP_CF, T_RCP_CF);
   a3_set(a, RCP_CF_DST, a3_reg(a, RCP_CF_DST, I->dest[0], 0, 0, 0));
   a3_set(a, RCP_CF_SRC, a3_src(a, RCP_CF_SRC, I->src[0], false));
   a3_set(a, RCP_CF_CF, a3_kind_value(a, RCP_CF_CF, A3_CF, I->src[1].value, 0));
   a3_vt(a, RCP_CF_VT);
   a3_emit(a, emission);
}

static void
a3_fmul_cf(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_FMUL_CF, T_FMUL_CF);
   if (I->g15_cr_dst) {
      /* A texture's coordinate (agx3_direct_crs), 32-bit as a3_mov_cr's */
      uint64_t dst =
         a3_kind_value(a, FMUL_CF_DST, A3_CR, I->g15_cr_dst - 1, 0);
      a3_set(a, FMUL_CF_DST, dst | BITFIELD64_BIT(15));
   } else {
      a3_set(a, FMUL_CF_DST, a3_reg(a, FMUL_CF_DST, I->dest[0], 0, 0, 0));
   }
   a3_set(a, FMUL_CF_A, a3_src(a, FMUL_CF_A, I->src[0], false));
   a3_set(a, FMUL_CF_B, a3_src(a, FMUL_CF_B, I->src[1], false));
   a3_set(a, FMUL_CF_W, a3_kind_value(a, FMUL_CF_W, A3_CF, I->src[2].value, 0));
   a3_set(a, FMUL_CF_N, a3_kind_value(a, FMUL_CF_N, A3_CF, I->src[3].value, 0));
   a3_emit(a, emission);
}

/* G15's ray tracing (ray-tracing.md). An SCS address is B + (C << shift) +
 * the offset; B and C are each a register, a uniform or an immediate (the IR's
 * zero or a constant index), C 16- or 32-bit. The 16-bit offset is signed, as
 * device memory's: Metal's compiler emits none past 0x7fff and puts 0x8000
 * (RayCorePairs) in a register; a query's ray stored and read back through
 * offsets 0x8000-0x8018 read back 0 (#732). Bit 72 is set as Metal's
 * kernels set it, when B or C is not an immediate (its meaning is not known).
 * ldscs delivers in A3_SYNC_G and is waited for at once, or at its first reader
 * (AGX_G15_LAT=scswait, agx3_wait_tile_loads). ldscs's mask
 * has its own code (AGX3.xml scs_load_mask), stscs's is device memory's. */
static const uint8_t a3_scs_load_mask[16] = {
   [1] = 0,   [2] = 1,   [4] = 2,   [8] = 3,  [10] = 4,
   [12] = 5,  [3] = 6,   [5] = 7,   [6] = 8,  [9] = 9,
   [11] = 10, [13] = 11, [14] = 12, [7] = 13, [15] = 14,
};

static uint64_t
a3_scs_src(struct a3 *a, unsigned op, agx_index idx)
{
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return a3_imm(a, op, idx.value, false);

   return a3_reg(a, op, idx, 0, 0, 0);
}

static void
a3_scs_mem(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool store = I->op == AGX_OPCODE_SCS_STORE;
   bool release = I->op == AGX_OPCODE_SCS_RELEASE;
   agx_index base = I->src[store ? 1 : 0];
   agx_index index = I->src[store ? 2 : 1];
   bool u72 =
      base.type != AGX_INDEX_IMMEDIATE || index.type != AGX_INDEX_IMMEDIATE;
   unsigned b, x, s, o, u;

   if (I->shift > 4 || I->imm > 0x7fff)
      a3_fail(a, "SCS address out of range");

   if (release) {
      a3_begin(a, I, AGX3_SCS_RELEASE, T_SCS_REL);
      a3_set(a, SCS_REL_MASK, I->mask);
      b = SCS_REL_BASE, x = SCS_REL_INDEX, s = SCS_REL_SHIFT;
      o = SCS_REL_OFFSET, u = SCS_REL_U72;
   } else if (store) {
      unsigned type = a3_mem_type(a, I->format);

      a3_begin(a, I, AGX3_SCS_STORE, T_STSCS);
      a3_set(a, STSCS_REG,
             a3_memreg(a, STSCS_REG, I->src[0], type, a3_mem_mask[I->mask]));
      a3_set(a, STSCS_LU, 0);
      b = STSCS_BASE, x = STSCS_INDEX, s = STSCS_SHIFT;
      o = STSCS_OFFSET, u = STSCS_U72;
   } else {
      unsigned type = a3_mem_type(a, I->format);

      if (!I->mask)
         a3_fail(a, "SCS load of nothing");

      a3_begin(a, I, AGX3_SCS_LOAD, T_LDSCS);
      a3_set(a, SCS_G, A3_SYNC_G);
      a3_set(
         a, SCS_REG,
         a3_memreg(a, SCS_REG, I->dest[0], type, a3_scs_load_mask[I->mask]));
      b = SCS_BASE, x = SCS_INDEX, s = SCS_SHIFT;
      o = SCS_OFFSET, u = SCS_U72;
   }

   a3_set(a, b, a3_scs_src(a, b, base));
   a3_set(a, x, a3_scs_src(a, x, index));
   a3_set(a, s, a3_memshift(a, I->shift));
   a3_set(a, o, I->imm);
   a3_set(a, u, u72);
   a3_emit(a, emission);

   if (!store && !release && !I->g15_nosync)
      a3_wait(a, I, A3_SYNC_G, emission);
}

/* A barrier with Metal's ray-query flags, which its kernels put after the
 * control-register moves: 2376 before intersect_ray, 2312 before
 * continue_ray (trace-inst2ff; the flags' meaning is not known) */
static void
a3_ray_barrier(struct a3 *a, const agx_instr *I, unsigned flags,
               struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_BARRIER, T_BARRIER);
   a3_set(a, BARRIER_FLAGS, flags);
   a3_set(a, BARRIER_WAIT, 0);
   a3_emit(a, emission);
}

/* The wait on the unit's walk (group 5) after intersect_ray and
 * continue_ray: Metal's first ldscs after each waits on group 5 (the wait
 * field's bit 17, trace-inst2ff 0x3d2 and 0x448). Without it the kernel read
 * the walk's answer before the walk ended and released the clique's rays
 * under it (#757: the push read a Header and tmax of 0, no quad started)
 */
static void
a3_ray_wait(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   a3_begin(a, I, AGX3_WAIT, T_WAIT);
   a3_set(a, WAIT_MASK, BITFIELD_BIT(5));
   a3_emit(a, emission);
}

/* intersect_ray: cr4096 and cr4097 first, in group 0 (Metal's kernel: the
 * options and the slot, then 0), which it waits for, as Metal's does; then
 * Metal's barrier */
static void
a3_intersect_ray(struct a3 *a, const agx_instr *I,
                 struct util_dynarray *emission)
{
   a3_mov_cr(a, I, 4096, I->src[4], emission);
   a3_mov_cr(a, I, 4097, I->src[5], emission);
   a3_ray_barrier(a, I, 2376, emission);

   if (I->imm >> 13)
      a3_fail(a, "intersect_ray field out of range");

   a3_begin(a, I, AGX3_INTERSECT_RAY, T_ISECT);
   a3_set(a, ISECT_A, a3_reg(a, ISECT_A, I->src[0], 0, 0, 0));
   a3_set(a, ISECT_B, a3_scs_src(a, ISECT_B, I->src[1]));
   a3_set(a, ISECT_C, a3_scs_src(a, ISECT_C, I->src[2]));
   a3_set(a, ISECT_D, a3_scs_src(a, ISECT_D, I->src[3]));
   a3_set(a, ISECT_K, I->imm);
   a3_set(a, ISECT_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
   a3_ray_wait(a, I, emission);
}

/* continue_ray: the slot to cr2 first (Metal's kernel), in group 0 */
static void
a3_continue_ray(struct a3 *a, const agx_instr *I,
                struct util_dynarray *emission)
{
   a3_mov_cr(a, I, 2, I->src[0], emission);
   a3_ray_barrier(a, I, 2312, emission);

   if (I->imm >> 13)
      a3_fail(a, "continue_ray field out of range");

   a3_begin(a, I, AGX3_CONTINUE_RAY, T_CONT);
   a3_set(a, CONT_K, I->imm);
   a3_set(a, CONT_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
   a3_ray_wait(a, I, emission);
}

/* update_bvh: A the heap, a 64-bit register pair; B the index, a register or
 * a 16-bit immediate */
static void
a3_update_bvh(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   if (I->src[0].type != AGX_INDEX_REGISTER || I->src[0].size != AGX_SIZE_64)
      a3_fail(a, "update_bvh's heap is not a register pair");

   /* the replays' push, which the unit ran, waited on every group first
    * (#709's inst2-push-fix)
    */
   a3_begin(a, I, AGX3_WAIT, T_WAIT);
   a3_set(a, WAIT_MASK, 0x3f);
   a3_emit(a, emission);

   a3_begin(a, I, AGX3_UPDATE_BVH, T_UPDBVH);
   a3_set(a, UPDBVH_A, a3_reg(a, UPDBVH_A, I->src[0], 0, 0, 0));
   a3_set(a, UPDBVH_B, a3_scs_src(a, UPDBVH_B, I->src[1]));
   a3_set(a, UPDBVH_WAIT, 0);
   a3_emit(a, emission);
}

/* zs_emit (depthf) reads movmsk's coverage word and the depth from the
 * coordinate registers Apple's depth-output shader writes before it: its
 * 10-byte mov and cmpsel name cr4096 and cr4097 (the destination's y field,
 * vdst bit 13, set), 32-bit, and its zs_emit names cr0 (draws.md, depth
 * output). With the same values in cr0 and cr1 the 3D job hangs in a
 * punch-through pass (kernel #281). The stencil's place, after the depth,
 * or the depth's when alone, is a guess (the IR widens it to 32 bits with
 * depth). */
#define A3_ZS_CR 4096

static void
a3_zs_emit(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   static const uint8_t mode[] = {[1] = 1, [2] = 0, [3] = 3};

   if (I->zs < 1 || I->zs > 3)
      a3_fail(a, "zs_emit of nothing");

   /* cr4096: the coverage word with the stencil in bits 16:23 (the
    * compiler builds it); cr4097: the depth, the first of zs_emit's
    * second source. The stencil alone (mode 0) writes nothing on the
    * hardware, so the drivers add the depth (agx_nir_lower_stencil_only_g15) */
   a3_mov_cr(a, I, A3_ZS_CR + 0, I->src[0], emission);
   if (I->zs & 1) {
      agx_index z = I->src[1];
      z.size = AGX_SIZE_32;
      a3_mov_cr(a, I, A3_ZS_CR + 1, z, emission);
   }

   a3_begin(a, I, AGX3_ZS_EMIT, T_ZS_EMIT);
   a3_set(a, ZS_CR, a3_kind_value(a, ZS_CR, A3_CR, 0, BITFIELD_BIT(A3_LU)));
   a3_set(a, ZS_G, 0);
   a3_set(a, ZS_MODE, mode[I->zs]);
   a3_set(a, ZS_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
}

/* sample_mask: G15's version has one source, the 32-bit value for cr0 that
 * the compiler built (LIVE | active << 4 | TARGET << 8, see movmsk in
 * AGX3.xml); a mov writes cr0 and movmsk waits for it and applies it. The
 * second source is unused. */
static void
a3_sample_mask(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   a3_mov_cr(a, I, 0, I->src[0], emission);

   a3_begin(a, I, AGX3_MOVMSK, T_MOVMSK);
   a3_set(a, MOVMSK_CR,
          a3_kind_value(a, MOVMSK_CR, A3_CR, 0, BITFIELD_BIT(A3_LU)));
   a3_set(a, MOVMSK_G, 0);
   a3_set(a, MOVMSK_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
}

/* imgwblk bits 77:79, by the tilebuffer format (smp.md): Metal's driver gives
 * each render target a tile format index (TextureFormatTable entry +0x20:
 * 2/3 8-bit snorm/unorm, 4/5 8-bit sint/uint, 6/7 16-bit snorm/unorm, 8/9
 * 16-bit sint/uint, 10/11 32-bit sint/uint, 12 16-bit float, 14 the packed
 * 16-bit unorms, 17 32-bit float), from which its end-of-tile program picks
 * 3, 2, 4, 0, 1, 0, 0 and 1. RGB10A2 and RG11B10F take 3 (probed on the
 * hardware); RGB9E5 is not known. */
static unsigned
a3_imgwblk_format(enum agx_format format)
{
   switch (format) {
   case AGX_FORMAT_I8:
      return 2;
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      return 0;
   case AGX_FORMAT_I32:
      return 1;
   case AGX_FORMAT_U16NORM:
   case AGX_FORMAT_S16NORM:
      return 4;
   default:
      return 3;
   }
}

/* block_image_store (imgwblk): the tile to the image a PBE descriptor
 * describes. G15 takes the descriptor's address in a 64-bit uniform (the IR's
 * base, which the entry program loads) and coordinate registers: x and y of
 * the tile's first pixel (the IR's coords, a 32-bit vec2) in cr0 and cr1, and
 * pack_imgwir's register in cr2 (cr3 for a multisampled or layered target),
 * all written in group 0 as demo15's
 * end-of-tile program does (it ran on the hardware: imadd to cr0 and cr1,
 * pack_imgwir to cr4 in 16-bit units, imgwblk waiting for group 0).
 * pack_imgwir's first source is the render target's offset in the tilebuffer
 * in bytes (boot #406: a second target at 4 comes out right with it, and
 * every offset in imgwblk's own operand reads another descriptor); its
 * other two are not known, the supported forms, 2D with no layer, take
 * demo15's: zero sources and the layout it uses (Apple's multisampled pass
 * too), with the flags of the image type. imgwblk's own operand stays 0,
 * each render target has its own
 * descriptor pointer. A following block write overwrites cr2 before the
 * earlier one has read it, so each is followed by a wait (boots #404, #406:
 * without it the two swap their data). The coordinates move through mov to
 * cr, which demo15 does not use (its imadd writes the cr), the way st_vary
 * does. */
static void
a3_block_image_store(struct a3 *a, const agx_instr *I,
                     struct util_dynarray *emission)
{
   agx_index base = I->src[0];
   agx_index offset = I->src[2];
   agx_index coords = I->src[3];

   bool array = I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_2D_MS_ARRAY;

   /* The tilebuffer offset's pack is the fourth coordinate register of every
    * form but the 1-sample 2D write's: a multisampled 2D write leaves cr2
    * unwritten (Apple's end-of-tile program, its 0x08a writes) */
   unsigned offset_cr = (array || I->dim == AGX_DIM_2D_MS) ? 3 : 2;

   if (base.type != AGX_INDEX_UNIFORM || base.size != AGX_SIZE_64 ||
       coords.type != AGX_INDEX_REGISTER || coords.size != AGX_SIZE_32 ||
       agx_channels(coords) != (array ? 3 : 2) || !I->explicit_coords ||
       (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_2D_MS && !array))
      a3_fail(a, "block_image_store of a bindless image or of this dimension");

   agx_index x = agx_register(coords.value, AGX_SIZE_32);
   agx_index y = agx_register(coords.value + 2, AGX_SIZE_32);

   a3_mov_cr(a, I, 0, x, emission);
   a3_mov_cr(a, I, 1, y, emission);

   /* A layered target (Apple's end-of-tile program, its 2D array writes):
    * the layer packed into cr2 by pack_imgwir B code 0x204, the tilebuffer
    * offset's pack moved to cr3 */
   if (array) {
      agx_index layer = agx_register(coords.value + 4, AGX_SIZE_16);

      a3_begin(a, I, AGX3_PACK_IMGWIR, T_PACK_IMGWIR_LAYER);
      a3_set(a, PACK_IMGWIR_DST,
             a3_kind_value(a, PACK_IMGWIR_DST, A3_CR, 2, 0));
      a3_set(a, PACK_IMGWIR_G, 0);
      a3_set(a, PACK_IMGWIR_A, a3_src9(a, PACK_IMGWIR_A, layer));
      a3_emit(a, emission);
   }

   a3_begin(a, I, AGX3_PACK_IMGWIR, T_PACK_IMGWIR);
   a3_set(a, PACK_IMGWIR_DST,
          a3_kind_value(a, PACK_IMGWIR_DST, A3_CR, offset_cr, 0));
   a3_set(a, PACK_IMGWIR_G, 0);
   a3_set(a, PACK_IMGWIR_A, a3_src9(a, PACK_IMGWIR_A, offset));
   a3_set(a, PACK_IMGWIR_B, a3_imm(a, PACK_IMGWIR_B, 0, false));
   a3_set(a, PACK_IMGWIR_C, a3_imm(a, PACK_IMGWIR_C, 0, false));
   a3_emit(a, emission);

   a3_begin(a, I, AGX3_BLOCK_IMAGE_STORE, T_IMGWBLK);
   a3_set(a, IMGWBLK_CR,
          a3_kind_value(a, IMGWBLK_CR, A3_CR, 0, BITFIELD_BIT(A3_LU)));
   a3_set(a, IMGWBLK_G, 0);
   a3_set(a, IMGWBLK_PTR, a3_membase(a, IMGWBLK_PTR, base));
   a3_set(a, IMGWBLK_OFFSET, a3_imm(a, IMGWBLK_OFFSET, 0, false));
   /* The image type in the flags (smp.md): 2D 0x1d6a, 2D multisampled
    * 0x1c8a, the dimension's fields only; bits 77:79 (flags 11:13) the tile
    * format's class */
   unsigned flags = I->dim == AGX_DIM_2D_MS         ? 0x1c8a
                    : I->dim == AGX_DIM_2D_MS_ARRAY ? 0x1c0a
                    : I->dim == AGX_DIM_2D_ARRAY    ? 0x1d4a
                                                    : 0x1d6a;
   flags = (flags & ~(7u << 11)) | (a3_imgwblk_format(I->format) << 11);
   a3_set(a, IMGWBLK_FLAGS, flags);
   a3_set(a, IMGWBLK_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);

   a3_wait(a, I, 0, emission);
}

/* image_write (imgwci): the PBE descriptor is entry index of the 32 B array
 * at the IR's bindless base (a 64-bit uniform or register pair), the index an
 * immediate or a register. The coordinates and the data go to a tuple of
 * eight 32-bit coordinate registers from vary_cr (agx3_assign_crs), written
 * in group 0, which the instruction waits for and frees. With two
 * coordinates (2D, a 1D array's layer as the second): x, y, data x, data y in
 * slots 0-3, data z and w in 6 and 7 (Apple's code). A 2D array's layer is
 * slot 3 and moves data y to slot 5; a 3D image's z is slot 2 and moves the
 * data to slots 4-7 (both on the hardware, kernels #274 and #276; the 1D
 * array is not verified). Apple's builder clamps a layer to 0x7ff (pack_args'
 * min7ff).
 * Cube images are 2D arrays here. The level is the instruction's immediate;
 * all four data components are given. */

static void
a3_image_write(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   static const enum agx3_instr instr[] = {
      [AGX_DIM_1D] = AGX3_IMAGE_WRITE_1D,
      [AGX_DIM_1D_ARRAY] = AGX3_IMAGE_WRITE_1D_ARRAY,
      [AGX_DIM_2D] = AGX3_IMAGE_WRITE,
      [AGX_DIM_2D_ARRAY] = AGX3_IMAGE_WRITE_2D_ARRAY,
      [AGX_DIM_2D_MS] = A3_NONE,
      [AGX_DIM_3D] = AGX3_IMAGE_WRITE_3D,
      [AGX_DIM_CUBE] = AGX3_IMAGE_WRITE_CUBE,
      [AGX_DIM_CUBE_ARRAY] = AGX3_IMAGE_WRITE_CUBE_ARRAY,
      [AGX_DIM_2D_MS_ARRAY] = A3_NONE,
   };
   agx_index data = I->src[0], coords = I->src[1], lod = I->src[2];
   agx_index base = I->src[3], index = I->src[4];

   if (I->dim >= ARRAY_SIZE(instr) || instr[I->dim] == A3_NONE)
      a3_fail(a, "image write to a multisampled image (lowered on G13)");
   if (lod.type != AGX_INDEX_IMMEDIATE || lod.value >= 4096)
      a3_fail(a, "image write at a level that is not an immediate");
   if (data.size != AGX_SIZE_32 || coords.size != AGX_SIZE_32)
      a3_fail(a, "image write of 16-bit data or coordinates");

   unsigned ncoords = coords.channels_m1 + 1;

   /* Each word from its vector, or from where it lives (AGX_G15_TEXOPS=imgw,
    * agx3_imgw_nocollect) */
   for (unsigned c = 0; c < ncoords; ++c) {
      unsigned slot = a3_imgw_slot(I, 1, c);
      agx_index v = coords;
      v.value += 2 * c;
      v.channels_m1 = 0;
      if (!agx_is_null(I->g15_cr_src[slot]))
         v = I->g15_cr_src[slot];
      a3_mov_cr(a, I, I->vary_cr + slot, v, emission);
   }

   for (unsigned c = 0; c < 4; ++c) {
      unsigned slot = a3_imgw_slot(I, 0, c);
      agx_index v = data;
      v.value += 2 * c;
      v.channels_m1 = 0;
      if (!agx_is_null(I->g15_cr_src[slot]))
         v = I->g15_cr_src[slot];
      a3_mov_cr(a, I, I->vary_cr + slot, v, emission);
   }

   a3_begin(a, I, instr[I->dim], T_IMGW);
   a3_set(a, IMGW_CR,
          a3_kind_value(a, IMGW_CR, A3_CR, I->vary_cr, BITFIELD_BIT(A3_LU)));
   a3_set(a, IMGW_G, 0);
   a3_set(a, IMGW_BASE, a3_membase(a, IMGW_BASE, base));

   if (index.type == AGX_INDEX_IMMEDIATE) {
      a3_set(a, IMGW_INDEX, a3_imm(a, IMGW_INDEX, index.value, false));
   } else {
      if (index.size == AGX_SIZE_64)
         a3_fail(a, "image index is 64-bit");
      index.abs = index.neg = false;
      a3_set(a, IMGW_INDEX, a3_reg(a, IMGW_INDEX, index, 0, 0, 0));
   }

   a3_set(a, IMGW_LOD, lod.value);
   a3_set(a, IMGW_DATA, 4);
   a3_set(a, IMGW_WAIT, BITFIELD_BIT(0));
   a3_emit(a, emission);
}

/* icmp_ballot/fcmp_ballot (and the quad forms): cc, dest, t/v, A, B. The
 * inverted conditions are the condition + 8. G15 has no NaN-aware ballot
 * compare (G13's LTN and GTN). */
static void
a3_ballot(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   static const int8_t icc[] = {
      [AGX_ICOND_UEQ] = 1, [AGX_ICOND_ULT] = 6, [AGX_ICOND_UGT] = 5,
      [AGX_ICOND_SEQ] = 1, [AGX_ICOND_SLT] = 3, [AGX_ICOND_SGT] = 2,
   };
   static const int8_t fcc[] = {
      [AGX_FCOND_EQ] = 0,   [AGX_FCOND_LT] = 4, [AGX_FCOND_GT] = 2,
      [AGX_FCOND_LTN] = -1, [AGX_FCOND_GE] = 1, [AGX_FCOND_LE] = 3,
      [AGX_FCOND_GTN] = -1,
   };
   bool fl =
      I->op == AGX_OPCODE_FCMP_BALLOT || I->op == AGX_OPCODE_FCMP_QUAD_BALLOT;
   bool quad = I->op == AGX_OPCODE_ICMP_QUAD_BALLOT ||
               I->op == AGX_OPCODE_FCMP_QUAD_BALLOT;
   int cc = fl ? fcc[I->fcond] : icc[I->icond];

   if (cc < 0)
      a3_fail(a, "ballot condition not supported");

   a3_begin(a, I,
            fl ? (quad ? AGX3_FCMP_QUAD_BALLOT : AGX3_FCMP_BALLOT)
               : (quad ? AGX3_ICMP_QUAD_BALLOT : AGX3_ICMP_BALLOT),
            fl ? T_FCMP_BAL : T_ICMP_BAL);
   a3_set(a, 0, cc + (I->invert_cond ? 8 : 0));
   a3_set(a, 1, a3_reg(a, 1, I->dest[0], 0, 0, 0));
   a3_set(a, 3, a3_cmp_src(a, 3, I->src[0], !fl, I->icond));
   a3_set(a, 4, a3_cmp_src(a, 4, I->src[1], !fl, I->icond));
   a3_vt(a, 2);
   a3_emit(a, emission);
}

/* The shuffles: dest, t/v, the value, the lane (index, mask or delta) */
static enum agx3_instr
a3_shuffle(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_SHUFFLE:
      return AGX3_SIMD_SHUFFLE;
   case AGX_OPCODE_SHUFFLE_XOR:
      return AGX3_SIMD_SHUFFLE_XOR;
   case AGX_OPCODE_SHUFFLE_UP:
      return AGX3_SIMD_SHUFFLE_UP;
   case AGX_OPCODE_SHUFFLE_DOWN:
      return AGX3_SIMD_SHUFFLE_DOWN;
   case AGX_OPCODE_QUAD_SHUFFLE:
      return AGX3_QUAD_SHUFFLE;
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
      return AGX3_QUAD_SHUFFLE_XOR;
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
      return AGX3_QUAD_SHUFFLE_UP;
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
      return AGX3_QUAD_SHUFFLE_DOWN;
   default:
      return AGX3_NUM_INSTRS;
   }
}

/* The SIMD-group and quad reductions and the SIMD group's exclusive prefix
 * (AGX_G15_LAT=sred): one instruction, sRed or qRed, as Apple's code has them
 * (AGX3.xml's red_* groups). The operation picks the layout, and with it the
 * scan bit: 58 for the bitwise and unsigned operations, 59 for iadd, smin and
 * smax (58 their flag, which Apple's smax sets), 61 for the 32-bit float ones
 * (and their 16-bit forms of fmin and fmax), 60 for hadd and hmul. A 16-bit
 * fadd or fmul is hadd or hmul, as a half's own add. */
static void
a3_reduce(struct a3 *a, const agx_instr *I, struct util_dynarray *emission)
{
   bool quad =
      I->op == AGX_OPCODE_QUAD_REDUCE || I->op == AGX_OPCODE_QUAD_PREFIX;
   bool scan =
      I->op == AGX_OPCODE_SIMD_PREFIX || I->op == AGX_OPCODE_QUAD_PREFIX;
   bool h = I->dest[0].size == AGX_SIZE_16;
   enum agx3_instr instr;
   unsigned scan_bit = 58;
   bool flag = false;

   if (I->dest[0].size != I->src[0].size ||
       (I->dest[0].size != AGX_SIZE_16 && I->dest[0].size != AGX_SIZE_32))
      a3_fail(a, "a reduction of other sizes");

#define A3_RED(x) (quad ? AGX3_QUAD_##x : AGX3_SIMD_##x)
   switch (I->simd_op) {
   case AGX_SIMD_OP_AND:
      instr = A3_RED(AND);
      break;
   case AGX_SIMD_OP_OR:
      instr = A3_RED(OR);
      break;
   case AGX_SIMD_OP_XOR:
      instr = A3_RED(XOR);
      break;
   case AGX_SIMD_OP_UMIN:
      instr = A3_RED(UMIN);
      break;
   case AGX_SIMD_OP_UMAX:
      instr = A3_RED(UMAX);
      break;
   case AGX_SIMD_OP_IADD:
      instr = A3_RED(IADD);
      scan_bit = 59;
      break;
   case AGX_SIMD_OP_SMIN:
      instr = A3_RED(SMIN);
      scan_bit = 59;
      flag = true;
      break;
   case AGX_SIMD_OP_SMAX:
      instr = A3_RED(SMAX);
      scan_bit = 59;
      flag = true;
      break;
   case AGX_SIMD_OP_FADD:
      instr = h ? A3_RED(HADD) : A3_RED(FADD);
      scan_bit = h ? 60 : 61;
      break;
   case AGX_SIMD_OP_FMUL:
      instr = h ? A3_RED(HMUL) : A3_RED(FMUL);
      scan_bit = h ? 60 : 61;
      break;
   case AGX_SIMD_OP_FMIN:
      instr = A3_RED(FMIN);
      scan_bit = 61;
      break;
   case AGX_SIMD_OP_FMAX:
      instr = A3_RED(FMAX);
      scan_bit = 61;
      break;
   default:
      a3_fail(a, "a reduction's operation");
   }
#undef A3_RED

   a3_begin(a, I, instr, T_RED);
   a3_set(a, 0, a3_reg(a, 0, I->dest[0], 0, 0, 0));
   a3_set(a, 1, a3_reg(a, 1, I->src[0], 0, 0, 0));

   int op = a3_op_at_bit(a, scan_bit);
   assert(op >= 0);
   a3_set(a, op, scan);

   if (flag) {
      op = a3_op_at_bit(a, 58);
      assert(op >= 0);
      a3_set(a, op, 1);
   }

   a3_emit(a, emission);
}

/* Control flow. G15 keeps the exec mask stack in hardware, not in r0l
 * (boot #145: r0l = 1 + pop_exec 0 masks nothing). The stack instructions
 * (if, else, while, break; push_exec = if cc_always, pop_exec) take a
 * condition code cc0-cc5 that a cmp sets, and otherwise behave as G13's:
 * if, else cc_always, nested ifs, pop_exec 2, while and break (also from
 * inside an if) all match G13's model on the hardware (#145). else cc
 * re-enables only the threads whose cc is true. Jumps count from the jump
 * instruction's start. The IR's compare-and-branch instructions are a cmp
 * to CF_CC and the instruction on it. */
#define CF_CC      0
#define CC_ALWAYS  6
#define CMP_CC     0
#define CMP_D      1
#define CMP_A      2
#define CMP_B      3
#define EXEC_A     0
#define EXEC_N     1
#define JMP_TARGET 0

struct agx3_fixup {
   agx_block *block;
   uint32_t offset;
   bool skip_to_end;
};

static unsigned
a3_icc(enum agx_icond c)
{
   static const uint8_t icc[] = {
      [AGX_ICOND_UEQ] = 15, [AGX_ICOND_ULT] = 5, [AGX_ICOND_UGT] = 4,
      [AGX_ICOND_SEQ] = 15, [AGX_ICOND_SLT] = 7, [AGX_ICOND_SGT] = 6,
   };
   return icc[c];
}

static unsigned
a3_fcc(enum agx_fcond c)
{
   static const uint8_t fcc[] = {
      [AGX_FCOND_EQ] = 8,  [AGX_FCOND_LT] = 3,  [AGX_FCOND_GT] = 2,
      [AGX_FCOND_LTN] = 1, [AGX_FCOND_GE] = 10, [AGX_FCOND_LE] = 11,
      [AGX_FCOND_GTN] = 0,
   };
   return fcc[c];
}

/* cmp: cc = A cond B, inverted by invert (cmpselcc4: 32 + cond, 48 + the
 * inverted cond). The 10-byte form lacks bits of the compared values (an
 * abs on A); the 14-byte form has them, as cmpsel's. */
static void
a3_cmp(struct a3 *a, const agx_instr *I, bool fl, unsigned cond, bool invert,
       unsigned cc, struct util_dynarray *emission)
{
   for (unsigned len = 10;; len = 14) {
      uint8_t out[AGX3_MAX_BYTES];

      a3_begin(a, I, len == 10 ? AGX3_CMPCC10 : AGX3_CMPCC14,
               len == 10 ? T_ZERO10 : T_ZERO14);
      a3_set(a, CMP_CC, (invert ? 48 : 32) + cond);
      a3_set(a, CMP_D, cc);
      a3_set(a, CMP_A, a3_cmp_src(a, CMP_A, I->src[0], !fl, I->icond));
      a3_set(a, CMP_B, a3_cmp_src(a, CMP_B, I->src[1], !fl, I->icond));

      if (len == 14 || a3_check(a, out, false))
         break;
   }

   a3_emit(a, emission);
}

/* An exec stack instruction on a condition code */
static void
a3_exec(struct a3 *a, const agx_instr *I, enum agx3_instr instr,
        const char *tmpl, unsigned cc, unsigned n,
        struct util_dynarray *emission)
{
   a3_begin(a, I, instr, tmpl);
   a3_set(a, EXEC_A, cc);
   a3_set(a, EXEC_N, n);
   a3_emit(a, emission);
}

/* if/else/while: the IR's compare, then the instruction on its result.
 * A compare of 0.0 == 0.0 (emit_if's unconditional else, agx_push_exec's
 * if) is cc_always: the if is push_exec. */
static void
a3_cf_cmp(struct a3 *a, const agx_instr *I, enum agx3_instr instr,
          const char *tmpl, struct util_dynarray *emission)
{
   bool fl = I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_ELSE_FCMP ||
             I->op == AGX_OPCODE_WHILE_FCMP ||
             I->op == AGX_OPCODE_BREAK_IF_FCMP;
   unsigned cond = fl ? a3_fcc(I->fcond) : a3_icc(I->icond);
   unsigned cc = CF_CC;

   bool always = fl && I->fcond == AGX_FCOND_EQ && !I->invert_cond &&
                 agx_is_equiv(I->src[0], agx_zero()) &&
                 agx_is_equiv(I->src[1], agx_zero());

   if (always)
      cc = CC_ALWAYS;
   else
      a3_cmp(a, I, fl, cond, I->invert_cond, cc, emission);

   a3_exec(a, I, instr, tmpl, cc, I->nest, emission);
}

/* A jump: the target is patched by agx3_fixup_branches */
static void
a3_jmp(struct a3 *a, const agx_instr *I, enum agx3_instr instr,
       struct util_dynarray *emission, struct util_dynarray *fixups)
{
   if (!I->target || !fixups)
      a3_fail(a, "jump without a target");

   struct agx3_fixup fixup = {
      .block = I->target,
      .offset = emission->size,
      .skip_to_end = I->op == AGX_OPCODE_JMP_EXEC_NONE_AFTER,
   };
   util_dynarray_append(fixups, fixup);

   a3_begin(a, I, instr, T_JMP);
   a3_set(a, JMP_TARGET, 0);
   a3_emit(a, emission);
}

/* The branch operand: bit 0 clear (relative), the offset in halfwords from
 * the jump instruction's start in bits 1:47; at instruction bits 24:71 */
void
agx3_fixup_branches(struct util_dynarray *emission,
                    struct util_dynarray *fixups)
{
   util_dynarray_foreach(fixups, struct agx3_fixup, fix) {
      uint8_t *p = (uint8_t *)emission->data + fix->offset;
      uint32_t target =
         fix->skip_to_end ? fix->block->last_offset : fix->block->offset;
      int64_t bytes = (int64_t)target - (int64_t)fix->offset;
      uint64_t v = ((uint64_t)(bytes >> 1) & BITFIELD64_MASK(47)) << 1;

      assert((bytes & 1) == 0);
      for (unsigned i = 0; i < 6; i++)
         p[3 + i] = v >> (8 * i);
   }
}

/* The instructions whose register operands take the register-cache hints, as
 * Apple's compiler sets them on G15: its QuartzCore corpus marks about two in
 * three ALU operands ($ cache, ^ last use; a half of a register is freed while
 * the other is read on) and no texture or memory operand. */
static uint32_t
a3_hints(const agx_instr *I)
{
   if (agx_compiler_debug & AGX_DBG_NOHINTS)
      return 0;

   switch (I->op) {
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_INTL:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_2:
   case AGX_OPCODE_ITER:
   /* as Apple's (unpack rgb10a2_unorm_to_float r12_r13_r14_r15, ^r13) */
   case AGX_OPCODE_PACK_UNORM:
   case AGX_OPCODE_UNPACK_UNORM:
   case AGX_OPCODE_PACK_FLOAT:
   case AGX_OPCODE_UNPACK_FLOAT:
      return BITFIELD_BIT(A3_CACHE) | BITFIELD_BIT(A3_LU);
   /* A branch's compare, the shuffles, the ballots and the reductions */
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_QUAD_PREFIX:
      return (agx_g15_latency() & AGX_G15_LAT_LASTUSE)
                ? BITFIELD_BIT(A3_CACHE) | BITFIELD_BIT(A3_LU)
                : 0;
   /* A load's index (its base: a3_mem) */
   case AGX_OPCODE_DEVICE_LOAD:
      return (agx_g15_latency() & AGX_G15_LAT_LASTUSE) ? BITFIELD_BIT(A3_LU)
                                                       : 0;
   /* A spill to a stack register, as Apple's `mov stN, ^rM` */
   case AGX_OPCODE_STACK_STORE:
      return I->g15_st && (agx_g15_latency() & AGX_G15_LAT_LASTUSE)
                ? BITFIELD_BIT(A3_LU)
                : 0;
   /* Apple's encoder takes no last use on a derivative's source (its trees'
    * f29 == 0): the other lanes of the quad read it */
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
      return BITFIELD_BIT(A3_CACHE);
   default:
      return 0;
   }
}

static void a3_pack_instr(struct util_dynarray *emission,
                          struct util_dynarray *fixups, const agx_instr *I,
                          unsigned scratch_B, uint32_t hints,
                          struct a3_emitted *emitted, jmp_buf *trial);

/* An instruction the packer splits reads a source more than once (iter's
 * channels its coordinates), so a last use there frees it before the last
 * read: such an instruction is packed again without them. */
static struct a3_emitted
a3_pack_hinted(struct util_dynarray *emission, struct util_dynarray *fixups,
               const agx_instr *I, unsigned scratch_B, jmp_buf *trial)
{
   uint32_t hints = a3_hints(I);
   unsigned start = emission->size;
   struct a3_emitted emitted = {0};

   a3_pack_instr(emission, fixups, I, scratch_B, hints, &emitted, trial);

   /* (a spill's words are registers of their own, and a branch's compare alone
    * reads registers) */
   bool once = I->op == AGX_OPCODE_STACK_STORE ||
               I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP ||
               I->op == AGX_OPCODE_WHILE_ICMP ||
               I->op == AGX_OPCODE_WHILE_FCMP ||
               I->op == AGX_OPCODE_BREAK_IF_ICMP ||
               I->op == AGX_OPCODE_BREAK_IF_FCMP;

   if (emitted.n > 1 && (hints & BITFIELD_BIT(A3_LU)) && !once) {
      emission->size = start;
      emitted = (struct a3_emitted){0};
      a3_pack_instr(emission, fixups, I, scratch_B,
                    hints & ~BITFIELD_BIT(A3_LU), &emitted, trial);
   }

   return emitted;
}

/* AGX_G15_LAT=batch: a load and a texture read each say whether another of
 * their kind follows close behind (a load's q0 is 1 then, a texture's q2 is 0),
 * read as "more to come": a run is issued as one. By Apple's compiler, over the
 * main programs of 2,699 of D3DMetal's Cyberpunk 2077 shaders, in the order of
 * the code, past the ends of blocks too and every instruction counted: with up
 * to 9 between two textures the first says so 7,028 times of 7,030, with 12 or
 * more and no wait between twice of 435 (the edge is at 10); with up to 3
 * between two loads 22,230 times of 22,236.
 */
static void
agx3_mark_run(struct agx3_runs *runs, struct util_dynarray *emission,
              const agx_instr *I, const struct a3_emitted *e)
{
   static const unsigned reach[] = {[AGX3_RUN_LOAD] = 3, [AGX3_RUN_TEX] = 9};
   unsigned kind =
      I->op == AGX_OPCODE_DEVICE_LOAD ? AGX3_RUN_LOAD : AGX3_RUN_TEX;

   for (unsigned k = 0; k < ARRAY_SIZE(runs->run); ++k) {
      struct agx3_run *run = &runs->run[k];

      if (!e->reads || k != kind) {
         run->since += e->n;
         continue;
      }

      if (run->open && run->since + e->read_n <= reach[k]) {
         uint8_t *last = (uint8_t *)emission->data + run->last;

         if (k == AGX3_RUN_LOAD)
            last[20 / 8] |= BITFIELD_BIT(20 % 8);
         else
            last[31 / 8] &= ~BITFIELD_BIT(31 % 8);
      }

      run->open = true;
      run->last = e->read;
      run->since = e->n - e->read_n - 1;
   }
}

/* runs: the reads before I in the program, or NULL for an instruction alone */
void
agx3_pack_instr(struct util_dynarray *emission, struct util_dynarray *fixups,
                const agx_instr *I, unsigned scratch_B, struct agx3_runs *runs)
{
   struct a3_emitted e = a3_pack_hinted(emission, fixups, I, scratch_B, NULL);

   if (runs && (agx_g15_latency() & AGX_G15_LAT_BATCH))
      agx3_mark_run(runs, emission, I, &e);
}

/* Whether I packs with a wait for the load groups mask in its first
 * encoding */
static bool
a3_takes_wait(const agx_instr *I, unsigned mask, unsigned scratch_B)
{
   agx_instr J = *I;
   struct util_dynarray emission, fixups;
   jmp_buf trial;
   volatile bool ok = false;

   J.g15_wait = mask;
   util_dynarray_init(&emission, NULL);
   util_dynarray_init(&fixups, NULL);

   if (!setjmp(trial))
      ok = a3_pack_hinted(&emission, &fixups, &J, scratch_B, &trial).n > 0;

   util_dynarray_fini(&emission);
   util_dynarray_fini(&fixups);
   return ok;
}

/* The instructions I packs into as it is, 0 if it does not pack
 * (agx_opt_uniform_dest_g15's trial of a uniform destination) */
unsigned
agx3_packed_count(const agx_instr *I)
{
   struct util_dynarray emission, fixups;
   jmp_buf trial;
   volatile unsigned n = 0;

   util_dynarray_init(&emission, NULL);
   util_dynarray_init(&fixups, NULL);

   if (!setjmp(trial))
      n = a3_pack_hinted(&emission, &fixups, I, 0, &trial).n;

   util_dynarray_fini(&emission);
   util_dynarray_fini(&fixups);
   return n;
}

/* The group a synchronous instruction waits for at once, or -1: ldcf, ldtg
 * and a tile load deliver in A3_SYNC_G, get_sr in group 0 */
static int
a3_sync_group(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_LDCF:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_SCS_LOAD:
      return A3_SYNC_G;
   case AGX_OPCODE_GET_SR:
   case AGX_OPCODE_GET_SR_COVERAGE:
   case AGX_OPCODE_GET_SR_BARRIER:
      return 0;
   default:
      return -1;
   }
}

/* Whether an instruction reads or writes a register in the set (of 16-bit
 * halves) */
static bool
a3_touches(const agx_instr *I, const BITSET_WORD *regs)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(regs, I->src[s].value,
                            agx_index_size_16(I->src[s])))
         return true;
   }

   /* a texture's or image write's movs to its crs from elsewhere
    * (nocollect): the copy that read the register is gone */
   for (unsigned k = 0; k < AGX_G15_CR_SLOTS; ++k) {
      agx_index S = I->g15_cr_src[k];
      if (S.type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(regs, S.value, agx_index_size_16(S)))
         return true;
   }

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(regs, I->dest[d].value,
                            agx_index_size_16(I->dest[d])))
         return true;
   }

   return false;
}

/* A fragment program's tile loads (lldcol) are not waited for at once, as
 * Apple's are not (Grim Dawn's small blending programs, 27.2.1: each waited
 * 6-58 instructions on, at its first reader): a load delivers in A3_SYNC_G,
 * and its block waits for that group before the first instruction that reads
 * or writes a register a pending load writes, before a tile store or a fence's
 * release (the words are read before a later fragment may write them), and at
 * its logical end. A wait is for the whole group, so the first reader waits
 * for every load issued before it: with the loads issued together
 * (agx_nir_hoist_tile_loads_g15), about one load's latency. The loads are
 * marked g15_nosync, their waits placed.
 *
 * AGX_G15_LAT=tg: a threadgroup memory load (ldtg) in any stage too, as
 * Apple's compute code waits for its ldtg at the first reader (Cyberpunk
 * 2077's kernels, 27.2: a median 16 instructions on), with a wait before a
 * threadgroup store or atomic and a barrier as well, which order threadgroup
 * memory against the loads. A fence on threadgroup memory alone has no
 * instruction: the IR's tg_fence stands for it (agx_compile.c), a barrier to
 * the scheduler, waited for here when loads are pending, then removed.
 *
 * AGX_G15_LAT=scswait: a load of the ray unit's SCS memory (ldscs) as well, as
 * D3DMetal's any-hit program for Cyberpunk 2077 (9180bd2c, 27.2.1) issues its
 * own back to back. What writes SCS memory or hands the ray to the unit waits
 * for the loads before it.
 */
static bool
a3_scs_order(const agx_instr *I)
{
   return I->op == AGX_OPCODE_SCS_STORE || I->op == AGX_OPCODE_SCS_RELEASE ||
          agx_opcodes_info[I->op].schedule_class == AGX_SCHEDULE_CLASS_BARRIER;
}

static bool
a3_tg_order(const agx_instr *I)
{
   return I->op == AGX_OPCODE_LOCAL_STORE || I->op == AGX_OPCODE_LOCAL_ATOMIC ||
          agx_opcodes_info[I->op].schedule_class == AGX_SCHEDULE_CLASS_BARRIER;
}

void
agx3_wait_tile_loads(agx_context *ctx)
{
   bool frag = ctx->stage == MESA_SHADER_FRAGMENT;
   bool tg = agx_g15_latency() & AGX_G15_LAT_TG;

   bool scswait = agx_g15_latency() & AGX_G15_LAT_SCSWAIT;

   if ((!frag && !tg && !scswait) || (agx_compiler_debug & AGX_DBG_WAIT))
      return;

   BITSET_DECLARE(pending, AGX_NUM_REGS);

   agx_foreach_block(ctx, block) {
      bool any = false, any_tg = false, any_scs = false;
      BITSET_ZERO(pending);

      agx_foreach_instr_in_block_safe(block, I) {
         if (instr_after_logical_end(I))
            break;

         if (any &&
             (I->op == AGX_OPCODE_ST_TILE || I->op == AGX_OPCODE_SIGNAL_PIX ||
              (any_tg && a3_tg_order(I)) ||
              (any_scs && a3_scs_order(I)) || a3_touches(I, pending))) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_wait(&b, A3_SYNC_G);
            BITSET_ZERO(pending);
            any = any_tg = any_scs = false;
         }

         if (I->op == AGX_OPCODE_TG_FENCE) {
            agx_remove_instruction(I);
            continue;
         }

         bool tile = frag && I->op == AGX_OPCODE_LD_TILE;
         bool local = tg && I->op == AGX_OPCODE_LOCAL_LOAD;
         bool scs = scswait && I->op == AGX_OPCODE_SCS_LOAD;

         if ((tile || local || scs) && !agx_is_null(I->dest[0])) {
            assert(I->dest[0].type == AGX_INDEX_REGISTER);
            I->g15_nosync = true;
            BITSET_SET_COUNT(pending, I->dest[0].value,
                             agx_index_size_16(I->dest[0]));
            any = true;
            any_tg |= local;
            any_scs |= scs;
         }
      }

      if (any) {
         agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));
         agx_wait(&b, A3_SYNC_G);
      }
   }
}

/* AGX_G15_LAT=srwait: a get_sr is not waited for at once, as Apple's are not
 * (Cyberpunk 2077's compute main 9643e8b8, 27.2: each waited for at its first
 * reader, three issued back to back at 0x4742): it delivers in group 0 (the
 * field a3 packs), and its block waits for group 0 before the first
 * instruction that reads or writes a register a pending get_sr writes, before
 * a ninth get_sr (a slot's 8, as agx_insert_waits takes them) and at its
 * logical end. A wait on group 0 also covers what else delivers there (a cr's
 * ALU write, a store): waiting more is safe. The get_srs are marked
 * g15_nosync, their waits placed. Mesa's compute programs read their system
 * values at the start, each waited for before the next (bd9701fe: six get_srs,
 * six wait instructions).
 */
void
agx3_wait_srs(agx_context *ctx)
{
   if (!(agx_g15_latency() & AGX_G15_LAT_SRWAIT) ||
       (agx_compiler_debug & AGX_DBG_WAIT))
      return;

   BITSET_DECLARE(pending, AGX_NUM_REGS);

   agx_foreach_block(ctx, block) {
      unsigned n = 0;
      BITSET_ZERO(pending);

      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;

         bool sr = I->op == AGX_OPCODE_GET_SR && !agx_is_null(I->dest[0]);

         if (n && ((sr && n >= 8) || a3_touches(I, pending))) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_wait(&b, 0);
            BITSET_ZERO(pending);
            n = 0;
         }

         if (sr) {
            assert(I->dest[0].type == AGX_INDEX_REGISTER);
            I->g15_nosync = true;
            BITSET_SET_COUNT(pending, I->dest[0].value,
                             agx_index_size_16(I->dest[0]));
            n++;
         }
      }

      if (n) {
         agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));
         agx_wait(&b, 0);
      }
   }
}

/* Fold each wait into the next instruction of its block where that one has
 * a wait field, as Apple's B1 code does (its only waits of their own come
 * before an else or a pop_exec, which have none): the instruction waits
 * before it issues, as after the wait; and the waits the synchronous
 * instructions end with, but those whose waits are placed (g15_nosync
 * already: agx3_wait_tile_loads). B0 needs a wait and three nops before such
 * an instruction (not done). */
void
agx3_fold_waits(agx_context *ctx)
{
   if (agx_compiler_debug & AGX_DBG_WAITS)
      return;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block_safe(block, I) {
         int sync = a3_sync_group(I);

         if ((I->op != AGX_OPCODE_WAIT && sync < 0) ||
             (sync >= 0 && I->g15_nosync) ||
             I->link.next == &block->instructions)
            continue;

         agx_instr *next = list_first_entry(&I->link, agx_instr, link);
         unsigned g = sync >= 0 ? sync : I->scoreboard;
         unsigned mask = next->g15_wait | BITFIELD_BIT(g);

         /* A wait merged into this one goes on with it */
         if (I->op == AGX_OPCODE_WAIT)
            mask |= I->g15_wait;

         /* AGX_G15_LAT=groups: a run of waits is one wait with a mask (the
          * wait instruction's field is a mask of groups, as a3_wait_mask
          * sets), whatever follows it; the merged groups ride in the
          * next wait's g15_wait */
         if (next->op == AGX_OPCODE_WAIT) {
            if (!(agx_g15_latency() & AGX_G15_LAT_GROUPS))
               continue;

            next->g15_wait = (mask & ~BITFIELD_BIT(next->scoreboard)) &
                             BITFIELD_MASK(A3_GROUPS);
         } else if (util_bitcount(mask) > 1 ||
                    !a3_takes_wait(next, mask, ctx->scratch_size_B)) {
            /* An instruction's own wait field names one group: Apple's code
             * never names two there, and a cmpsel's long form given groups 3
             * and 4 read its 16-bit sources before their loads delivered
             * (dEQP-VK spirv_assembly.type's i16 compares, max and clamp;
             * 2026-12-01). A merged wait stays a wait instruction. */
            continue;
         } else {
            next->g15_wait = mask;
         }


         if (sync >= 0)
            I->g15_nosync = true;
         else
            agx_remove_instruction(I);
      }
   }
}

/* The halves of the stack registers a spill or fill names, [*lo, *hi) */
static void
a3_st_halves(const agx_instr *I, unsigned *lo, unsigned *hi)
{
   bool store = I->op == AGX_OPCODE_STACK_STORE;
   unsigned step = I->format == AGX_FORMAT_I32 ? 2 : 1;

   *lo = I->src[store ? 1 : 0].value / 2;
   *hi = *lo + step * util_last_bit(I->mask);
}

/* A fill through the stack registers reading halves that a spill may still
 * be writing waits for A3_SPILL_G, and that wait ends every spill before it.
 * cur holds the halves with a write in flight; with mark, the fills that
 * must wait are marked. */
static void
a3_st_step(agx_instr *I, BITSET_WORD *cur, unsigned n, bool mark)
{
   unsigned lo, hi;

   if (!I->g15_st)
      return;

   a3_st_halves(I, &lo, &hi);
   assert(hi <= n);

   if (I->op == AGX_OPCODE_STACK_STORE) {
      BITSET_SET_RANGE(cur, lo, hi - 1);
   } else if (BITSET_TEST_RANGE(cur, lo, hi - 1)) {
      if (mark)
         I->g15_st_wait = true;

      memset(cur, 0, BITSET_WORDS(n) * sizeof(BITSET_WORD));
   }
}

/* AGX_G15_SPILL=st: which fills wait for the spills. A spill's write to a
 * stack register is asynchronous, in A3_SPILL_G; a fill waits for the group
 * only where a spill to one of its halves reaches it, on some path, with no
 * such wait between (a forward dataflow over the blocks to a fixed point: a
 * half is in flight at a block's start if it is at a predecessor's end). A
 * fill of halves no spill wrote since the last such wait does not wait. */
void
agx3_wait_spills(agx_context *ctx)
{
   unsigned n = 0;

   agx_foreach_instr_global(ctx, I) {
      if (I->g15_st) {
         unsigned lo, hi;
         a3_st_halves(I, &lo, &hi);
         n = MAX2(n, hi);
      }
   }

   if (!n)
      return;

   unsigned words = BITSET_WORDS(n);
   size_t size = words * sizeof(BITSET_WORD);
   BITSET_WORD *out = rzalloc_array(ctx, BITSET_WORD, words * ctx->num_blocks);
   BITSET_WORD *cur = ralloc_array(ctx, BITSET_WORD, words);
   bool progress, mark = false;

   do {
      progress = false;

      agx_foreach_block(ctx, block) {
         memset(cur, 0, size);

         agx_foreach_predecessor(block, pred) {
            for (unsigned w = 0; w < words; ++w)
               cur[w] |= out[(*pred)->index * words + w];
         }

         agx_foreach_instr_in_block(block, I)
            a3_st_step(I, cur, n, mark);

         /* What was in flight at a block's end stays so. With more in flight a
          * fill waits, which ends every spill, so with the sets replaced
          * they may change for ever. Kept, they only grow, and hold what
          * is in flight with the fills that are marked.
          */
         BITSET_WORD *o = &out[block->index * words];
         for (unsigned w = 0; w < words && !mark; ++w) {
            progress |= (cur[w] & ~o[w]) != 0;
            o[w] |= cur[w];
         }
      }

      /* At the fixed point, once more to mark the fills */
      if (!progress && !mark) {
         mark = true;
         progress = true;
      } else if (mark) {
         progress = false;
      }
   } while (progress);

   ralloc_free(cur);
   ralloc_free(out);
}

/* The groups an instruction waits for before it issues: its own wait field,
 * and a wait instruction's group with those merged into it */
static unsigned
a3_waited(const agx_instr *I)
{
   return I->g15_wait |
          (I->op == AGX_OPCODE_WAIT ? BITFIELD_BIT(I->scoreboard) : 0);
}

/* One instruction's effect on the fills in flight: cur holds, for each half
 * of the stack registers, the groups of the fills reading it that no wait
 * has ended. A spill to a half with a fill in flight must wait for that
 * fill's groups first (with mark, it does); a wait ends its groups'. */
static void
a3_fill_step(agx_context *ctx, agx_instr *I, uint8_t *cur, unsigned n,
             bool mark)
{
   unsigned waited = a3_waited(I), lo, hi;

   if (I->g15_st && I->op == AGX_OPCODE_STACK_STORE) {
      a3_st_halves(I, &lo, &hi);
      assert(hi <= n);

      unsigned m = 0;
      for (unsigned h = lo; h < hi; ++h)
         m |= cur[h];

      m &= ~waited;
      if (m) {
         if (mark) {
            if (!I->g15_wait && util_bitcount(m) == 1 &&
                a3_takes_wait(I, m, ctx->scratch_size_B)) {
               I->g15_wait = m;
            } else {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               u_foreach_bit(g, m)
                  agx_wait(&b, g);
            }
         }

         waited |= m;
      }
   }

   if (waited) {
      for (unsigned h = 0; h < n; ++h)
         cur[h] &= ~waited;
   }

   if (I->g15_st && I->op == AGX_OPCODE_STACK_LOAD) {
      a3_st_halves(I, &lo, &hi);
      assert(hi <= n && I->scoreboard < A3_GROUPS);

      for (unsigned h = lo; h < hi; ++h)
         cur[h] |= BITFIELD_BIT(I->scoreboard);
   }
}

/* AGX_G15_SPILL=st: a spill waits for the fills of its halves still in
 * flight. A get_stack reads its stack register when it executes, after it
 * issues, so a spill to that register right after it could land first and
 * the fill return the new value: Apple's compiler waits for the fill's group
 * before such a spill in 47,452 of D3DMetal's 47,509 Cyberpunk 2077 pairs
 * (the rest 125 instructions apart or more), and Mesa's allocator hands a
 * fill's slot to the next spill at once (a parallel copy's swap of two
 * slots: `get_stack 3, 3, r3, st89` then `mov st89, ^r2`). A forward
 * dataflow over the blocks, as agx3_wait_spills, to a fixed point: a fill is
 * in flight at a block's start if it is at a predecessor's end; the sets
 * only grow, so the rounds end, and once more the spills that must wait are
 * given the wait, in their own field where it packs, else wait
 * instructions. */
void
agx3_wait_fills(agx_context *ctx)
{
   unsigned n = 0;
   bool any_fill = false;

   agx_foreach_instr_global(ctx, I) {
      if (I->g15_st) {
         unsigned lo, hi;
         a3_st_halves(I, &lo, &hi);
         n = MAX2(n, hi);
         any_fill |= I->op == AGX_OPCODE_STACK_LOAD;
      }
   }

   if (!n || !any_fill || !(agx_g15_spill() & AGX_G15_SPILL_WAR))
      return;

   uint8_t *out = rzalloc_array(ctx, uint8_t, n * ctx->num_blocks);
   uint8_t *cur = ralloc_array(ctx, uint8_t, n);
   bool progress, mark = false;

   do {
      progress = false;

      agx_foreach_block(ctx, block) {
         memset(cur, 0, n);

         agx_foreach_predecessor(block, pred) {
            for (unsigned h = 0; h < n; ++h)
               cur[h] |= out[(*pred)->index * n + h];
         }

         agx_foreach_instr_in_block_safe(block, I)
            a3_fill_step(ctx, I, cur, n, mark);

         uint8_t *o = &out[block->index * n];
         for (unsigned h = 0; h < n && !mark; ++h) {
            progress |= (cur[h] & ~o[h]) != 0;
            o[h] |= cur[h];
         }
      }

      if (!progress && !mark) {
         mark = true;
         progress = true;
      } else if (mark) {
         progress = false;
      }
   } while (progress);

   ralloc_free(cur);
   ralloc_free(out);
}

/* Once, whichever thread compiles first: the others wait for the options */
static void
a3_init(void)
{
   assert(!strcmp(agx3_kind_names[A3_CR], "cr"));
   assert(!strcmp(agx3_kind_names[A3_CF], "cf"));
   assert(!strcmp(agx3_kind_names[A3_SS], "ss"));
   a3_survey_on = debug_get_bool_option("AGX3_SURVEY", false);
   a3_debug = debug_get_bool_option("AGX3_DEBUG", false);
   if (a3_survey_on)
      atexit(a3_survey_print);
}

static void
a3_pack_instr(struct util_dynarray *emission, struct util_dynarray *fixups,
              const agx_instr *I, unsigned scratch_B, uint32_t hints,
              struct a3_emitted *emitted, jmp_buf *trial)
{
   struct a3 a = {.I = I,
                  .scratch_B = scratch_B,
                  .hints = hints,
                  .emitted = emitted,
                  .trial = trial};

   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, a3_init);

   if (a3_survey_on && setjmp(a3_survey_jmp))
      return;

   switch (I->op) {
   case AGX_OPCODE_MOV_IMM:
      a3_mov_imm(&a, I, emission);
      return;

   case AGX_OPCODE_GET_SR:
   case AGX_OPCODE_GET_SR_COVERAGE:
   case AGX_OPCODE_GET_SR_BARRIER:
      /* G15 delivers the value in wait group g (Apple's code waits on it
       * at the first use); the IR expects G13's synchronous get_sr. */
      a3_begin(&a, I, AGX3_GET_SR, T_GET_SR);
      a3_set(&a, GET_SR_G, 0);
      a3_set(&a, GET_SR_DST, a3_reg(&a, GET_SR_DST, I->dest[0], 0, 0, 0));
      a3_set(&a, GET_SR_SR, a3_sr(&a, I->sr));
      a3_emit(&a, emission);

      if (!I->g15_nosync)
         a3_wait(&a, I, 0, emission);
      return;

   case AGX_OPCODE_IADD:
      a3_iadd_op(&a, I, emission);
      return;

   case AGX_OPCODE_IMAD: {
      agx_index srcs[3] = {I->src[0], I->src[1], I->src[2]};
      bool sub = srcs[2].neg;
      srcs[2].neg = false;

      if (I->shift)
         a3_fail(&a, "imad with a shift");

      a3_alu(&a, I, sub ? &a3_imsub : &a3_imadd, srcs, emission);
      return;
   }

   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR: {
      const struct a3_alu *d = I->op == AGX_OPCODE_BFI     ? &a3_bfi
                               : I->op == AGX_OPCODE_BFEIL ? &a3_bfeil
                                                           : &a3_extr;
      a3_begin(&a, I, d->instr, d->tmpl);
      a3_set(&a, 0, a3_dst(&a, 0, I));
      for (unsigned i = 0; i < 3; i++)
         a3_set(&a, d->srcs[i], a3_src(&a, d->srcs[i], I->src[i], true));
      a3_set(&a, BFI_MASK, I->bfi_mask);
      a3_vt(&a, VT);
      a3_emit(&a, emission);
      return;
   }

   case AGX_OPCODE_ASR:
      /* asr widens a 16-bit value before it shifts, as the compares do, so
       * the value is an extended source: without sx, 0xea00 >> 8 is 0x00ea
       * and every 8- and 16-bit sign extension (i2i16 is bfi then asr) came
       * out unsigned. The shift amount has no sx bit.
       */
      a3_begin(&a, I, a3_asr.instr, a3_asr.tmpl);
      a3_set(&a, 0, a3_dst(&a, 0, I));
      a3_set(&a, 2, a3_ext_src(&a, 2, I->src[0]));
      a3_set(&a, 3, a3_src(&a, 3, I->src[1], true));
      if (I->saturate)
         a3_fail(&a, "saturate not supported");
      a3_vt(&a, a3_asr.vt);
      a3_emit(&a, emission);
      return;

   case AGX_OPCODE_INTL:
      a3_alu(&a, I, &a3_shfl, I->src, emission);
      return;

   case AGX_OPCODE_BITREV:
      a3_alu(&a, I, &a3_bitrev, I->src, emission);
      return;

   case AGX_OPCODE_POPCOUNT:
      a3_alu(&a, I, &a3_popcount, I->src, emission);
      return;

   case AGX_OPCODE_FFS:
      a3_alu(&a, I, &a3_ffs, I->src, emission);
      return;

   case AGX_OPCODE_BITOP:
      a3_bitop(&a, I, emission);
      return;

   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
      a3_cmpsel(&a, I, emission);
      return;

   case AGX_OPCODE_CONVERT:
      a3_convert(&a, I, emission);
      return;

   case AGX_OPCODE_PACK_UNORM:
      a3_pack_unorm(&a, I, emission);
      return;

   case AGX_OPCODE_UNPACK_UNORM:
      a3_unpack_unorm(&a, I, emission);
      return;

   case AGX_OPCODE_UNPACK_FLOAT:
      a3_unpack_float(&a, I, emission);
      return;

   case AGX_OPCODE_PACK_FLOAT:
      a3_pack_float(&a, I, emission);
      return;

   case AGX_OPCODE_FADD:
      a3_alu_forms(&a, I, a3_fadd, ARRAY_SIZE(a3_fadd), emission);
      return;

   case AGX_OPCODE_FMUL:
      a3_alu_forms(&a, I, a3_fmul, ARRAY_SIZE(a3_fmul), emission);
      return;

   case AGX_OPCODE_FFMA:
      a3_alu_forms(&a, I, a3_ffma, ARRAY_SIZE(a3_ffma), emission);
      return;

   case AGX_OPCODE_HADD:
      a3_alu_forms(&a, I, a3_hadd, ARRAY_SIZE(a3_hadd), emission);
      return;

   case AGX_OPCODE_HMUL:
      a3_alu_forms(&a, I, a3_hmul, ARRAY_SIZE(a3_hmul), emission);
      return;

   case AGX_OPCODE_HFMA:
      a3_alu_forms(&a, I, a3_hfma, ARRAY_SIZE(a3_hfma), emission);
      return;

   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_2: {
      struct a3_alu d = {a3_funop(I->op), T_FUNOP, {2}, VT, -1, -1, false};
      a3_alu(&a, I, &d, I->src, emission);
      return;
   }

   /* The unary form; bit 11 ends the quad's helper lanes (agx3_end_helpers) */
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY: {
      struct a3_alu d = {a3_funop(I->op), T_FUNOP, {2}, VT, -1, -1, false};
      a3_alu_set(&a, I, &d, I->src);
      a3_set(&a, a3_op_at_bit(&a, 11), I->g15_end_helpers);
      a3_emit(&a, emission);
      return;
   }

   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_DEVICE_STORE:
      a3_mem(&a, I, emission);
      return;

   case AGX_OPCODE_UNIFORM_STORE:
      a3_uniform_store(&a, I, emission);
      return;

   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
      a3_local_mem(&a, I, emission);
      return;

   case AGX_OPCODE_LOCAL_ATOMIC:
      a3_local_atomic(&a, I, emission);
      return;

   case AGX_OPCODE_SCS_LOAD:
   case AGX_OPCODE_SCS_STORE:
   case AGX_OPCODE_SCS_RELEASE:
      a3_scs_mem(&a, I, emission);
      return;

   case AGX_OPCODE_INTERSECT_RAY:
      a3_intersect_ray(&a, I, emission);
      return;

   case AGX_OPCODE_CONTINUE_RAY:
      a3_continue_ray(&a, I, emission);
      return;

   case AGX_OPCODE_UPDATE_BVH:
      a3_update_bvh(&a, I, emission);
      return;

   case AGX_OPCODE_RAY_BARRIER:
      if (I->imm >> 12)
         a3_fail(&a, "ray_barrier flags out of range");
      a3_ray_barrier(&a, I, I->imm, emission);
      return;

   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
      a3_stack_mem(&a, I, emission);
      return;

   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      a3_texture(&a, I, emission);
      return;

   case AGX_OPCODE_ATOMIC:
      a3_atomic(&a, I, emission);
      return;

   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_MEMORY_BARRIER:
   case AGX_OPCODE_MEMORY_BARRIER_2:
   case AGX_OPCODE_MEMORY_BARRIER_3:
   case AGX_OPCODE_UNKNOWN_BARRIER_1:
   case AGX_OPCODE_UNKNOWN_BARRIER_2:
   case AGX_OPCODE_DEVICE_BARRIER_1:
   case AGX_OPCODE_DEVICE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_1:
   case AGX_OPCODE_IMAGE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_3:
   case AGX_OPCODE_IMAGE_BARRIER_4:
   case AGX_OPCODE_FLUSH_MEMORY_TO_TEXTURE:
      a3_barrier(&a, I, emission);
      return;

   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
      a3_ballot(&a, I, emission);
      return;

   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_QUAD_PREFIX:
      a3_reduce(&a, I, emission);
      return;

   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN: {
      /* The lane operand is a 16-bit register or an immediate: a 32-bit
       * lane is read through its low half */
      agx_index srcs[2] = {I->src[0], I->src[1]};
      if (srcs[1].type != AGX_INDEX_IMMEDIATE)
         srcs[1].size = AGX_SIZE_16;

      struct a3_alu d = {
         a3_shuffle(I->op), T_SHUFFLE, {2, 3}, VT, -1, -1, true};
      a3_alu(&a, I, &d, srcs, emission);
      return;
   }

   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_IF_FCMP:
      a3_cf_cmp(&a, I, AGX3_IF, T_IF, emission);
      return;

   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
      a3_cf_cmp(&a, I, AGX3_ELSE, T_ELSE, emission);
      return;

   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
      a3_cf_cmp(&a, I, AGX3_WHILE, T_WHILE, emission);
      return;

   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
      a3_cf_cmp(&a, I, AGX3_BREAK, T_BREAK, emission);
      return;

   case AGX_OPCODE_BREAK:
      a3_exec(&a, I, AGX3_BREAK, T_BREAK, CC_ALWAYS, I->nest, emission);
      return;

   /* Bit 11 ends the quad's helper lanes (agx3_end_helpers) */
   case AGX_OPCODE_POP_EXEC:
      a3_begin(&a, I, AGX3_POP_EXEC, T_POP_EXEC);
      a3_set(&a, 0, I->nest);
      a3_set(&a, a3_op_at_bit(&a, 11), I->g15_end_helpers);
      a3_emit(&a, emission);
      return;

   case AGX_OPCODE_JMP_EXEC_ANY:
      a3_jmp(&a, I, AGX3_JMP_EXEC_ANY, emission, fixups);
      return;

   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
      a3_jmp(&a, I, AGX3_JMP_EXEC_NONE, emission, fixups);
      return;

   case AGX_OPCODE_ALLOCATE_UVB:
      a3_allocate_uvb(&a, I, emission);
      return;

   case AGX_OPCODE_UVB_STORE:
      a3_uvb_store(&a, I, emission);
      return;

   case AGX_OPCODE_ST_CHILD_COUNT:
      a3_st_child_count(&a, I, emission);
      return;

   case AGX_OPCODE_YIELD:
      a3_begin(&a, I, AGX3_YIELD, T_YIELD);
      a3_set(&a, YIELD_AMOUNT, a3_src9(&a, YIELD_AMOUNT, I->src[0]));
      a3_emit(&a, emission);
      return;

   case AGX_OPCODE_WAIT:
      /* g15_wait: the waits agx3_fold_waits merged into this one */
      a3_begin(&a, I, AGX3_WAIT, T_WAIT);
      a3_set(&a, WAIT_MASK, BITFIELD_BIT(I->scoreboard) | I->g15_wait);
      a3_emit(&a, emission);
      return;

   case AGX_OPCODE_ST_VARY:
      a3_st_vary(&a, I, emission);
      return;

   case AGX_OPCODE_NO_VARYINGS:
      /* G15's st_var has no last flag to replace (not verified) */
      return;

   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_ST_TILE:
      a3_tile(&a, I, emission);
      return;

   case AGX_OPCODE_WAIT_PIX:
   case AGX_OPCODE_SIGNAL_PIX:
      a3_pix(&a, I, emission);
      return;

   case AGX_OPCODE_LDCF:
      a3_ldcf(&a, I, emission);
      return;

   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
      a3_iter(&a, I, emission);
      return;

   case AGX_OPCODE_ITRCOORDS:
      a3_itrcoords(&a, I, emission);
      return;

   case AGX_OPCODE_RCP_CF:
      a3_rcp_cf(&a, I, emission);
      return;

   case AGX_OPCODE_FMUL_CF:
      a3_fmul_cf(&a, I, emission);
      return;

   case AGX_OPCODE_ZS_EMIT:
      a3_zs_emit(&a, I, emission);
      return;

   case AGX_OPCODE_SAMPLE_MASK:
      a3_sample_mask(&a, I, emission);
      return;

   case AGX_OPCODE_BLOCK_IMAGE_STORE:
      a3_block_image_store(&a, I, emission);
      return;

   case AGX_OPCODE_IMAGE_WRITE:
      a3_image_write(&a, I, emission);
      return;

   case AGX_OPCODE_STOP:
      a3_begin(&a, I, AGX3_STOP, T_STOP);
      a3_emit(&a, emission);
      return;

   case AGX_OPCODE_EXPORT:
   case AGX_OPCODE_TG_FENCE:
      /* A zero-byte pseudo-op, as on G13; a tg_fence only when
       * agx3_wait_tile_loads did not run (AGX_MESA_DEBUG=wait) */
      return;

   default:
      a3_fail(&a, "opcode not supported");
   }
}

/*
 * Building blocks for the G15 entry program (lib/agx_esl.c), through the
 * same packer: registers and uniforms are 32-bit, numbered as rN/uN.
 */

/* The drivers build an entry program for every USC word list they emit, from
 * every thread recording, and the packer checks each instruction it packs, so
 * the building blocks keep their encodings by their operands. An entry never
 * changes once its key is published, so a hit takes no lock: a mutex here made
 * 1.6 M futex calls a second under nine threads recording. Key 0 is empty, the
 * first key to a slot keeps it, and a key that finds no slot is packed. */
#define A3_MEMO_BITS    12
#define A3_MEMO_PROBES  4
#define A3_MEMO_CLAIMED UINT64_MAX

enum a3_memo_tag {
   A3_MEMO_MOV_IMM = 1,
   A3_MEMO_LOAD,
   A3_MEMO_WAIT,
   A3_MEMO_UNIFORM_STORE,
   A3_MEMO_STOP,
   A3_MEMO_SIGNAL_PIX,
};

static struct {
   uint64_t key;
   uint8_t length;
   uint8_t code[AGX3_MAX_BYTES];
} a3_memo[1 << A3_MEMO_BITS];

static unsigned
a3_memo_slot(uint64_t key)
{
   return (key * 0x9e3779b97f4a7c15ull) >> (64 - A3_MEMO_BITS);
}

static uint64_t
a3_memo_key(enum a3_memo_tag tag, uint64_t operands)
{
   assert(operands < BITFIELD64_BIT(56));
   return ((uint64_t)tag << 56) | operands;
}

static void
a3_memo_pack(struct util_dynarray *out, uint64_t key, const agx_instr *I)
{
   unsigned slot = a3_memo_slot(key);
   unsigned mask = ARRAY_SIZE(a3_memo) - 1;

   for (unsigned i = 0; i < A3_MEMO_PROBES; ++i) {
      unsigned s = (slot + i) & mask;
      uint64_t found = p_atomic_read(&a3_memo[s].key);

      if (found == key) {
         memcpy(util_dynarray_grow_bytes(out, 1, a3_memo[s].length),
                a3_memo[s].code, a3_memo[s].length);
         return;
      }

      if (found == 0)
         break;
   }

   size_t at = out->size;
   agx3_pack_instr(out, NULL, I, 0, NULL);
   size_t length = out->size - at;

   if (length > AGX3_MAX_BYTES)
      return;

   for (unsigned i = 0; i < A3_MEMO_PROBES; ++i) {
      unsigned s = (slot + i) & mask;

      if (p_atomic_cmpxchg(&a3_memo[s].key, 0, A3_MEMO_CLAIMED) == 0) {
         a3_memo[s].length = length;
         memcpy(a3_memo[s].code, (uint8_t *)out->data + at, length);
         p_atomic_set(&a3_memo[s].key, key);
         return;
      }
   }
}

/* mov_imm's immediate is a plain operand: the memo keeps the encoding with 0,
 * and the immediate is deposited into its fields */
void
agx3_emit_mov_imm(struct util_dynarray *out, unsigned reg, uint32_t imm)
{
   agx_instr I = {.op = AGX_OPCODE_MOV_IMM, .imm = 0};
   agx_index dst = agx_register(2 * reg, AGX_SIZE_32);
   I.dest = &dst;

   size_t at = out->size;
   assert(reg < 128);
   a3_memo_pack(out, a3_memo_key(A3_MEMO_MOV_IMM, reg), &I);

   uint8_t *code = (uint8_t *)out->data + at;
   uint64_t word;

   /* The immediate's fields are all in the first 8 bytes */
   memcpy(&word, code, sizeof(word));

   word |= agx3_mov_imm_bits(imm);
   memcpy(code, &word, sizeof(word));

#ifndef NDEBUG
   uint64_t ops[A3_MAX_OPS];
   unsigned length = out->size - at;

   agx3_unpack(code, agx3_spec(AGX3_MOV_IMM32), length, ops);
   assert(ops[MOV_IMM_IMM] == imm);
#endif
}

/* mov_imm's immediate fields, as agx3_emit_mov_imm deposits them, for a GPU
 * writer of its code (Honeykrisp's G15 multi-draw stubs): bits vpos up of the
 * immediate, size of them, go to bit start of the first 8 bytes. Returns the
 * field count, at most max. */
unsigned
agx3_mov_imm_fields(uint8_t *start, uint8_t *size, uint8_t *vpos, unsigned max)
{
   const struct agx3_pack_spec *spec = agx3_spec(AGX3_MOV_IMM32);
   unsigned n = 0;

   for (unsigned f = spec->op_start[MOV_IMM_IMM];
        f < spec->op_start[MOV_IMM_IMM + 1]; f++) {
      const struct agx3_field *field = &spec->fields[f];

      assert(field->start + field->size <= 64 && n < max);
      start[n] = field->start;
      size[n] = field->size;
      vpos[n] = field->vpos;
      n++;
   }

   return n;
}

void
agx3_emit_load(struct util_dynarray *out, unsigned slot, unsigned dst,
               unsigned base, unsigned index16, unsigned count)
{
   agx_index d = agx_register(2 * dst, AGX_SIZE_32);
   agx_index srcs[2] = {
      agx_register(2 * base, AGX_SIZE_64),
      agx_immediate(index16),
   };
   agx_instr I = {
      .op = AGX_OPCODE_DEVICE_LOAD,
      .format = AGX_FORMAT_I32,
      .mask = BITFIELD_MASK(count),
      .shift = 2, /* the index counts 16 B: lsl 4 for i32 */
      .scoreboard = slot,
      .dest = &d,
      .src = srcs,
   };

   assert(slot < 8 && dst < 128 && base < 128 && index16 < (1 << 16) &&
          count <= 4);
   a3_memo_pack(
      out,
      a3_memo_key(A3_MEMO_LOAD, slot | (dst << 3) | (base << 10) |
                                   (index16 << 17) | ((uint64_t)count << 33)),
      &I);
}

void
agx3_emit_wait(struct util_dynarray *out, unsigned slot)
{
   agx_instr I = {.op = AGX_OPCODE_WAIT, .scoreboard = slot};
   a3_memo_pack(out, a3_memo_key(A3_MEMO_WAIT, slot), &I);
}

void
agx3_emit_uniform_store(struct util_dynarray *out, unsigned uniform,
                        unsigned src)
{
   agx_index srcs[2] = {
      agx_register(2 * src, AGX_SIZE_32),
      agx_immediate(2 * uniform),
   };
   agx_instr I = {.op = AGX_OPCODE_UNIFORM_STORE, .src = srcs};

   assert(uniform < (1 << 16) && src < 128);
   a3_memo_pack(out, a3_memo_key(A3_MEMO_UNIFORM_STORE, src | (uniform << 7)),
                &I);
}

void
agx3_emit_stop(struct util_dynarray *out)
{
   agx_instr I = {.op = AGX_OPCODE_STOP};
   a3_memo_pack(out, a3_memo_key(A3_MEMO_STOP, 0), &I);
}

/* An absolute branch to va, Metal's entry program's to its constant-calculation
 * program (0f 00 54 ..: the target's bits 47:1 and bit 0 set in bits 24-71, as
 * in the 2026-11-20 capture's `b 0x1000000de40`, AGXMetalG15X_M1_272
 * 0x24bf26ff0); the relative form (bit 0 clear) is agx3_fixup_branches'. Every
 * draw's entry program with a long preamble has one: it is packed once, with
 * target 0, and the target deposited as mov_imm's immediate is. */
static uint8_t a3_branch_code[AGX3_MAX_BYTES];
static unsigned a3_branch_length;
static util_once_flag a3_branch_once = UTIL_ONCE_FLAG_INIT;

static void
a3_branch_pack(void)
{
   struct util_dynarray tmp;
   util_dynarray_init(&tmp, NULL);

   struct a3 a = {0};
   agx_instr I = {.op = AGX_OPCODE_JMP_EXEC_ANY};
   a3_begin(&a, &I, AGX3_JMP_EXEC_ANY, T_JMP);
   a3_set(&a, JMP_TARGET, 0);
   a3_emit(&a, &tmp);

   assert(tmp.size >= 9 && tmp.size <= AGX3_MAX_BYTES);
   memcpy(a3_branch_code, tmp.data, tmp.size);
   a3_branch_length = tmp.size;
   util_dynarray_fini(&tmp);
}

void
agx3_emit_branch_abs(struct util_dynarray *out, uint64_t va)
{
   assert(!(va & 1) && va < BITFIELD64_BIT(48));
   util_call_once(&a3_branch_once, a3_branch_pack);

   uint8_t *p = util_dynarray_grow_bytes(out, 1, a3_branch_length);
   memcpy(p, a3_branch_code, a3_branch_length);

   uint64_t v = va | 1;
   for (unsigned i = 0; i < 6; i++)
      p[3 + i] = v >> (8 * i);
}

void
agx3_emit_signal_pix(struct util_dynarray *out, unsigned mask)
{
   agx_instr I = {.op = AGX_OPCODE_SIGNAL_PIX, .writeout = mask};
   a3_memo_pack(out, a3_memo_key(A3_MEMO_SIGNAL_PIX, mask), &I);
}

/* The entry program's setup instructions, which no IR instruction packs:
 * their operands straight into AGX3.xml's fields */
static void
a3_emit_ops(struct util_dynarray *out, enum agx3_instr instr,
            const uint64_t *ops)
{
   const struct agx3_pack_spec *spec = agx3_spec(instr);
   uint8_t *code = util_dynarray_grow(out, uint8_t, spec->lengths[0]);

   assert(spec->nlengths == 1);
   agx3_pack(code, spec, spec->lengths[0], ops);
}

void
agx3_emit_speclm(struct util_dynarray *out, unsigned samples, unsigned stride,
                 unsigned shape, bool imageblock, unsigned threadgroup_64B)
{
   uint64_t ops[A3_MAX_OPS] = {
      [SPECLM_SAMPLES] = samples,
      [SPECLM_STRIDE] = stride,
      [SPECLM_SHAPE] = shape,
      [SPECLM_IMAGEBLOCK] = imageblock,
      [SPECLM_THREADGROUP] = threadgroup_64B != 0,
      [SPECLM_SIZE] = threadgroup_64B,
   };

   assert(samples < 4 && stride < 32 && shape < 256 &&
          threadgroup_64B < (1 << 10));
   a3_emit_ops(out, AGX3_SPECLM, ops);
}

void
agx3_emit_ldshdr(struct util_dynarray *out, uint64_t va, unsigned size_class)
{
   uint64_t ops[A3_MAX_OPS] = {
      [LDSHDR_VA] = va >> 6,
      [LDSHDR_SIZE] = size_class,
   };

   assert((va & 63) == 0 && va < BITFIELD64_BIT(48) && size_class < 4);
   a3_emit_ops(out, AGX3_LDSHDR, ops);
}

void
agx3_emit_spectpr(struct util_dynarray *out, unsigned crs, unsigned stack_words)
{
   uint64_t ops[A3_MAX_OPS] = {
      [SPECTPR_CR] = crs,
      [SPECTPR_STACK] = stack_words,
      [SPECTPR_STACK2] = stack_words,
   };

   assert(crs < (1 << 11) && stack_words < (1 << 16));
   a3_emit_ops(out, AGX3_SPECTPR, ops);
}

/*
 * The sample loop of agx_fast_link, G13's sample_loop_header and
 * sample_loop_footer in G15 instructions: r1l (AGX_ABI_FIN_SAMPLE_MASK) holds
 * the sample bit the loop body shades. The loop is the IR's top-level loop
 * (emit_loop): no push before it, a break on a condition code (G15 packs the
 * IR's break_if as break, agx_opt_break_if's nest 1), jmp_exec_any back to the
 * body and pop_exec 1 after it.
 */
void
agx3_emit_sample_loop_header(struct util_dynarray *out)
{
   agx_index r1l = agx_register(2, AGX_SIZE_16);
   agx_instr I = {.op = AGX_OPCODE_MOV_IMM, .imm = 1};
   I.dest = &r1l;
   agx3_pack_instr(out, NULL, &I, 0, NULL);
}

/* The footer at program offset footer_offset; the loop body starts at
 * loop_begin. nr_samples > 1. */
void
agx3_emit_sample_loop_footer(struct util_dynarray *out, unsigned nr_samples,
                             unsigned footer_offset, unsigned loop_begin)
{
   agx_index r1l = agx_register(2, AGX_SIZE_16);

   /* r1l <<= 1 */
   {
      agx_index srcs[2] = {agx_zero(), r1l};
      agx_instr I = {.op = AGX_OPCODE_IADD, .shift = 1};
      I.dest = &r1l;
      I.src = srcs;
      agx3_pack_instr(out, NULL, &I, 0, NULL);
   }

   /* Break the threads past the last sample: !(r1l < 1 << nr_samples) */
   {
      agx_index srcs[2] = {r1l, agx_immediate(1 << nr_samples)};
      agx_instr I = {
         .op = AGX_OPCODE_BREAK_IF_ICMP,
         .icond = AGX_ICOND_ULT,
         .invert_cond = true,
         .nest = 1,
      };
      I.src = srcs;
      agx3_pack_instr(out, NULL, &I, 0, NULL);
   }

   /* jmp_exec_any to the loop body, patched as agx3_fixup_branches does */
   {
      struct a3 a = {0};
      agx_instr I = {.op = AGX_OPCODE_JMP_EXEC_ANY};
      unsigned at = out->size;

      a3_begin(&a, &I, AGX3_JMP_EXEC_ANY, T_JMP);
      a3_set(&a, JMP_TARGET, 0);
      a3_emit(&a, out);

      uint8_t *p = (uint8_t *)out->data + at;
      int64_t bytes = (int64_t)loop_begin - (int64_t)(footer_offset + at);
      uint64_t v = ((uint64_t)(bytes >> 1) & BITFIELD64_MASK(47)) << 1;
      for (unsigned i = 0; i < 6; i++)
         p[3 + i] = v >> (8 * i);
   }

   {
      agx_instr I = {.op = AGX_OPCODE_POP_EXEC, .nest = 1};
      agx3_pack_instr(out, NULL, &I, 0, NULL);
   }
}

/* The offset of the first stop in the size bytes of instructions at code, -1
 * if none comes before the end or an instruction that does not decode */
int
agx3_stop_offset(const uint8_t *code, size_t size)
{
   for (size_t at = 0; at + 4 <= size;) {
      const uint8_t *p = code + at;
      if (p[0] == 0x0e && p[1] == 0 && p[2] == 0 && p[3] == 0)
         return at;

      unsigned len = agx3_instr_length(p, size - at);
      if (!len)
         return -1;

      at += len;
   }

   return -1;
}

/* The length of the AGX3 instruction in the size bytes at code, 0 if none
 * matches within them */
unsigned
agx3_instr_length(const uint8_t *code, size_t size)
{
   uint64_t raw[3] = {0};
   for (unsigned i = 0; i < MIN2(size, AGX3_MAX_BYTES); i++)
      raw[i / 8] |= (uint64_t)code[i] << (8 * (i % 8));

   if (!size)
      return 0;

   for (unsigned k = agx3_byte0_start[code[0]];
        k < agx3_byte0_start[code[0] + 1]; k++) {
      const struct agx3_pack_spec *spec = agx3_spec(agx3_byte0_instrs[k]);
      unsigned length = spec->lengths[0];

      if (spec->has_length) {
         unsigned idx =
            (raw[spec->length_bit / 64] >> (spec->length_bit % 64)) &
            (spec->nlengths - 1);
         length = spec->lengths[idx];
      }

      uint64_t r[3] = {raw[0], raw[1], raw[2]};
      if (length * 8 < 64) {
         r[0] &= BITFIELD64_MASK(length * 8);
         r[1] = r[2] = 0;
      } else if (length * 8 < 128) {
         r[1] &= BITFIELD64_MASK(length * 8 - 64);
         r[2] = 0;
      }

      if (length <= size && (r[0] & spec->exact[0]) == spec->value[0] &&
          (r[1] & spec->exact[1]) == spec->value[1] &&
          (r[2] & spec->exact[2]) == spec->value[2])
         return length;
   }

   return 0;
}
