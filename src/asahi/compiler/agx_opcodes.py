"""
Copyright 2021 Alyssa Rosenzweig
# SPDX-License-Identifier: MIT
"""

opcodes = {}
immediates = {}
enums = {}

VARIABLE = ~0

class Opcode(object):
   def __init__(self, name, dests, srcs, imms, is_float, can_eliminate,
                can_reorder, schedule_class, encoding):
      self.name = name
      self.dests = dests if dests != VARIABLE else 0
      self.srcs = srcs if srcs != VARIABLE else 0
      self.variable_srcs = (srcs == VARIABLE)
      self.variable_dests = (dests == VARIABLE)
      self.imms = imms
      self.is_float = is_float
      self.can_eliminate = can_eliminate
      self.can_reorder = can_reorder
      self.schedule_class = schedule_class
      self.encoding = encoding

class Immediate(object):
   def __init__(self, name, ctype):
      self.name = name
      self.ctype = ctype

class Encoding(object):
   def __init__(self, description):
      (exact, length_short, length_long) = description

      # Convenience
      if length_long is None:
         length_long = length_short

      self.exact = exact
      self.length_short = length_short
      self.extensible = length_short != length_long

      if self.extensible:
         assert(length_long == length_short + (4 if length_short > 8 else 2))

def op(name, encoding, dests = 1, srcs = 0, imms = [], is_float = False,
        can_eliminate = True, can_reorder = True, schedule_class = "none"):
   encoding = Encoding(encoding) if encoding is not None else None

   opcodes[name] = Opcode(name, dests, srcs, imms, is_float, can_eliminate,
                          can_reorder, schedule_class,  encoding)

def immediate(name, ctype = "uint32_t"):
   imm = Immediate(name, ctype)
   immediates[name] = imm
   return imm

def enum(name, value_dict):
   enums[name] = value_dict
   return immediate(name, "enum agx_" + name)

L = (1 << 15)
_ = None

FORMAT = immediate("format", "enum agx_format")
IMM = immediate("imm", "uint64_t")
WRITEOUT = immediate("writeout")
INDEX = immediate("index")
COMPONENT = immediate("component")
CHANNELS = immediate("channels")
TRUTH_TABLE = immediate("truth_table")
ROUND = immediate("round", "enum agx_round")
SHIFT = immediate("shift")
MASK = immediate("mask")
BFI_MASK = immediate("bfi_mask")
LOD_MODE = immediate("lod_mode", "enum agx_lod_mode")
PIXEL_OFFSET = immediate("pixel_offset")
STACK_SIZE = immediate("stack_size", 'int16_t')
EXPLICIT_COORDS = immediate("explicit_coords", "bool")

DIM = enum("dim", {
    0: '1d',
    1: '1d_array',
    2: '2d',
    3: '2d_array',
    4: '2d_ms',
    5: '3d',
    6: 'cube',
    7: 'cube_array',
    8: '2d_ms_array',
})

GATHER = enum("gather", {
	0b000: "none",
	0b001: "r",
	0b011: "g",
	0b101: "b",
	0b111: "a",
})

OFFSET = immediate("offset", "bool")
SHADOW = immediate("shadow", "bool")
SPARSE = immediate("sparse", "bool")
QUERY_LOD = immediate("query_lod", "bool")
COHERENT = immediate("coherent", "bool")
SCOREBOARD = immediate("scoreboard")
PERSPECTIVE = immediate("perspective", "bool")
ICOND = immediate("icond", "enum agx_icond")
FCOND = immediate("fcond", "enum agx_fcond")
NEST = immediate("nest")
INVERT_COND = immediate("invert_cond")
NEST = immediate("nest")
TARGET = immediate("target", "agx_block *")
ZS = immediate("zs")
SR = enum("sr", {
   0:  'threadgroup_position_in_grid.x',
   1:  'threadgroup_position_in_grid.y',
   2:  'threadgroup_position_in_grid.z',
   4:  'threads_per_threadgroup.x',
   5:  'threads_per_threadgroup.y',
   6:  'threads_per_threadgroup.z',
   8:  'dispatch_threads_per_threadgroup.x',
   9:  'dispatch_threads_per_threadgroup.y',
   10: 'dispatch_threads_per_threadgroup.z',
   14: 'samples_log2',
   20: 'core_id',
   21: 'vm_slot',
   48: 'thread_position_in_threadgroup.x',
   49: 'thread_position_in_threadgroup.y',
   50: 'thread_position_in_threadgroup.z',
   51: 'thread_index_in_threadgroup',
   52: 'thread_index_in_subgroup',
   53: 'subgroup_index_in_threadgroup',
   56: 'active_thread_index_in_quad',
   57: 'total_active_threads_in_quad',
   58: 'active_thread_index_in_subgroup',
   59: 'total_active_threads_in_subgroup',
   60: 'coverage_mask',
   62: 'backfacing',
   63: 'is_active_thread',
   80: 'thread_position_in_grid.x',
   81: 'thread_position_in_grid.y',
   82: 'thread_position_in_grid.z',
   124: 'input_sample_mask',
   144: 'helper_op',
   146: 'helper_arg_l',
   147: 'helper_arg_h',
   # G15's ray unit (spec agx-g15c ray-tracing.md, SCS memory): in a driver
   # program, its token (SR_TOKENID) and the ray (SR_RAYPOINTER, 11:0 the
   # ray's slot); in the issuing thread, its slot (SR_VRID_SET)
   104: 'ray_token',
   105: 'ray_pointer',
   106: 'ray_slot',

   # G15 only (the numbers are not hardware encodings): its vertex and
   # instance IDs are special registers, where G13 preloads r5 and r6
   256: 'vertex_id',
   257: 'instance_id',
   # the tile's layer, which Apple's end-of-tile program reads for its
   # layered block writes (G13 reads threadgroup_position_in_grid.z)
   258: 'layer_id',
   # a vertex shader fed by the hardware tessellator: the patch and the
   # domain coordinates (Apple's post-tessellation vertex functions)
   259: 'patch_id',
   260: 'tess_u',
   261: 'tess_v',
   # the mesh stage's per-primitive data, bits 31:0 and 47:32 (sr98, sr99)
   262: 'mesh_primdata_lo',
   263: 'mesh_primdata_hi',
})

ATOMIC_OPC = enum("atomic_opc", {
	0: 'add',
	1: 'sub',
	2: 'xchg',
	3: 'cmpxchg',
	4: 'umin',
	5: 'imin',
	6: 'umax',
	7: 'imax',
	8: 'and',
	9: 'or',
	10: 'xor',
	# G15's device memory only
	11: 'fadd',
})

INTERPOLATION = enum("interpolation", {
    0: 'center',
    1: 'sample',
    2: 'centroid',
    # We translate sample -> sample_register at pack time for simplicity
    3: 'sample_register',
    # G15: at the coordinates in the second source (itrcoords' result)
    4: 'coords',
})

SIMD_OP = enum("simd_op", {
    0b00000: 'and',
    0b00001: 'fadd',
    0b00010: 'or',
    0b00011: 'fmul',
    0b00100: 'xor',
    0b00101: 'fmin',
    0b00111: 'fmax',
    0b10000: 'iadd',
    0b10100: 'smin',
    0b10110: 'smax',
    0b11100: 'umin',
    0b11110: 'umax',
})

FUNOP = lambda x: (x << 28)
FUNOP_MASK = FUNOP((1 << 14) - 1)

def funop(name, opcode, schedule_class = "none"):
   op(name, (0x0A | (opcode << 28), 4, 6),
      srcs = 1, is_float = True, schedule_class = schedule_class)

def iunop(name, opcode):
    assert(opcode < 4)
    op(name, (0x3E | (opcode << 26), 6, _), srcs = 1)

# Listing of opcodes
funop("floor",     0b000000)
funop("srsqrt",    0b000001)
funop("dfdx",      0b000100, schedule_class = "coverage")
funop("dfdy",      0b000110, schedule_class = "coverage")
funop("rcp",       0b001000)
funop("rsqrt",     0b001001)
funop("sin_pt_1",  0b001010)
funop("log2",      0b001100)
funop("exp2",      0b001101)
funop("sin_pt_2",  0b001110)
funop("ceil",      0b010000)
funop("trunc",     0b100000)
funop("roundeven", 0b110000)

iunop("bitrev",    0b01)
iunop("popcount",  0b10)
iunop("ffs",       0b11)

op("fadd", encoding = (0x2A, 4, 6), srcs = 2, is_float = True)
op("ffma", encoding = (0x3A, 6, 8), srcs = 3, is_float = True)
op("fmul", encoding = (0x1A, 4, 6), srcs = 2, is_float = True)
op("hadd", encoding = (0x26, 4, 6), srcs = 2, is_float = True)
op("hfma", encoding = (0x36, 6, 8), srcs = 3, is_float = True)
op("hmul", encoding = (0x16, 4, 6), srcs = 2, is_float = True)
op("mov_imm", encoding = (0x62, 6, 8), imms = [IMM])
op("iadd", encoding = (0x0E, 8, _), srcs = 2, imms = [SHIFT])
op("imad", encoding = (0x1E, 8, _), srcs = 3, imms = [SHIFT])
op("bfi", encoding = (0x2E, 8, _), srcs = 3, imms = [BFI_MASK])
op("bfeil", encoding = (0x2E | L, 8, _), srcs = 3, imms = [BFI_MASK])
op("extr", encoding = (0x2E | (0x1 << 26), 8, _), srcs = 3, imms = [BFI_MASK])
op("asr", encoding = (0x2E | L | (0x1 << 26), 8, _), srcs = 2)
op("icmpsel", encoding = (0x12, 8, 10), srcs = 4, imms = [ICOND])
op("fcmpsel", encoding = (0x02, 8, 10), srcs = 4, imms = [FCOND])

def subgroup_op(name, opc):
    exact      = 0b01101111 | L | (opc << 29)
    op(name, encoding = (exact, 6, _), srcs = 1, imms = [SIMD_OP])

subgroup_op("quad_reduce", 0x0)
subgroup_op("simd_reduce", 0x1)
subgroup_op("quad_prefix", 0x2)
subgroup_op("simd_prefix", 0x3)

for window, w_bit in [('quad_', 0), ('', 1)]:
    for s, shuffle in enumerate(['', '_xor', '_up', '_down']):
        op(f"{window}shuffle{shuffle}",
            encoding = (0b01101111 | (w_bit << 26) | (s << 38), 6, _),
            srcs = 2)

    # Pseudo-instruction ballotting a boolean
    op(f"{window}ballot", _, srcs = 1)

    for T, T_bit, cond in [('f', 0, FCOND), ('i', 1, ICOND)]:
        op(f"{T}cmp_{window}ballot",
           encoding = (0b0100010 | (T_bit << 4) | (w_bit << 48), 8, _),
           srcs = 2, imms = [cond, INVERT_COND])

# Pseudo-instructions for compares returning 1/0
op("icmp", _, srcs = 2, imms = [ICOND, INVERT_COND])
op("fcmp", _, srcs = 2, imms = [FCOND, INVERT_COND])

# sources are coordinates, LOD, texture bindless base (zero for texture state
# registers), texture, sampler, shadow/offset, and on G15 the sampler table's
# base (a 64-bit uniform; null on G13, which has sampler state registers)
op("texture_sample",
      encoding = (0x31, 8, 10), # XXX WRONG SIZE
      srcs = 7, imms = [DIM, LOD_MODE, MASK, SCOREBOARD, OFFSET, SHADOW,
                        QUERY_LOD, GATHER, SPARSE])
for memory, can_reorder in [("texture", True), ("image", False)]:
    coherency = [COHERENT] if not can_reorder else []
    op(f"{memory}_load", encoding = (0x71, 8, 10), # XXX WRONG SIZE
       srcs = 7, imms = [DIM, LOD_MODE, MASK, SCOREBOARD, OFFSET, SPARSE] + coherency,
       can_reorder = can_reorder,
       schedule_class = "none" if can_reorder else "load")

# sources are base, index
op("device_load",
      encoding = (0x05, 6, 8),
      srcs = 2, imms = [FORMAT, MASK, SHIFT, SCOREBOARD, COHERENT], can_reorder = False,
      schedule_class = "load")

# sources are base (relative to workgroup memory), index
op("local_load",
      encoding = (0b1101001, 6, 8),
      srcs = 2, imms = [FORMAT, MASK], can_reorder = False,
      schedule_class = "load")

# sources are value, base, index
# TODO: Consider permitting the short form
op("device_store",
      encoding = (0x45 | (1 << 47), 8, _),
      dests = 0, srcs = 3, imms = [FORMAT, MASK, SHIFT, SCOREBOARD, COHERENT], can_eliminate = False,
      schedule_class = "store")

# sources are value, base, index
op("local_store",
      encoding = (0b0101001, 6, 8),
      dests = 0, srcs = 3, imms = [FORMAT, MASK],
      can_eliminate=False, schedule_class = "store")

# sources are value, index
# TODO: Consider permitting the short form
op("uniform_store",
      encoding = ((0b111 << 27) | 0b1000101 | (1 << 47), 8, _),
      dests = 0, srcs = 2, imms = [MASK], can_eliminate = False)

# sources are base, offset
for kind, bit in [("tex", 1 << 6), ("sampler", 0)]:
    op(f"{kind}_state_store", encoding = (0b10101101 | bit | (1 << 20), 8, _),
          dests = 0, srcs = 2, imms = [IMM, SCOREBOARD], can_eliminate = False,
          schedule_class = "store")

# sources are value, base, index
op("atomic",
      encoding = (0x15 | (1 << 26) | (1 << 31) | (5 << 44), 8, _),
      dests = 1, srcs = 3, imms = [ATOMIC_OPC, SCOREBOARD],
      can_eliminate = False, schedule_class = "atomic")

# XXX: stop hardcoding the long form
op("local_atomic",
      encoding = (0x19 | (1 << 15) | (1 << 36) | (1 << 47), 10, _),
      dests = 1, srcs = 3, imms = [ATOMIC_OPC], schedule_class = "atomic",
      can_eliminate = False)

op("wait", (0x38, 2, _), dests = 0,
      can_eliminate = False, imms = [SCOREBOARD], schedule_class = "invalid")

for (suffix, schedule_class) in [("", "none"), ("_coverage", "coverage"), ("_barrier", "barrier")]:
    op(f"get_sr{suffix}", (0x72, 4, _), dests = 1, imms = [SR],
       schedule_class = schedule_class, can_reorder = schedule_class == "none")

op("sample_mask", (0x7fc1, 6, _), dests = 0, srcs = 2,
    can_eliminate = False, schedule_class = "coverage")

# Sources: sample mask, combined depth/stencil
op("zs_emit", (0x41, 4, _), dests = 0, srcs = 2,
              can_eliminate = False, imms = [ZS], schedule_class = "coverage")

# Sources: sample mask, explicit coords (if present)
op("ld_tile", (0x49, 8, _), dests = 1, srcs = 2,
        imms = [FORMAT, MASK, PIXEL_OFFSET, EXPLICIT_COORDS], can_reorder = False,
        schedule_class = "coverage")

# Sources: value, sample mask, explicit coords (if present)
op("st_tile", (0x09, 8, _), dests = 0, srcs = 3,
      can_eliminate = False, imms = [FORMAT, MASK, PIXEL_OFFSET, EXPLICIT_COORDS],
      schedule_class = "coverage")

for (name, exact) in [("any", 0xC000), ("none", 0xC020), ("none_after", 0xC020)]:
   op("jmp_exec_" + name, (exact, 6, _), dests = 0, srcs = 0,
         can_eliminate = False, schedule_class = "invalid", imms = [TARGET])

# TODO: model implicit r0l destinations
op("pop_exec", (0x52 | (0x3 << 9), 6, _),
      dests = 0, srcs = 0, can_eliminate = False, schedule_class = "invalid",
      imms = [NEST])

for is_float in [False, True]:
   mod_mask = 0 if is_float else (0x3 << 26) | (0x3 << 38)

   for (cf, cf_op) in [("if", 0), ("else", 1), ("while", 2)]:
      name = "{}_{}cmp".format(cf, "f" if is_float else "i")
      exact = 0x42 | (0x0 if is_float else 0x10) | (cf_op << 9)
      imms = [NEST, FCOND if is_float else ICOND, INVERT_COND, TARGET]

      op(name, (exact, 6, _), dests = 0, srcs = 2, can_eliminate = False,
            imms = imms, is_float = is_float,
            schedule_class = "preload" if cf == "else" else "invalid")

op("bitop", (0x7E, 6, _), srcs = 2, imms = [TRUTH_TABLE])
op("intl", (0x3E, 6, _), srcs = 2, imms = [])
op("convert", (0x3E | L, 6, _), srcs = 2, imms = [ROUND]) 

# G15: two float channels to 8-bit unorm in a 16-bit result, the first in the
# low byte (Apple's fltnorm, pack rg8unorm, before its tile stores). The mode
# is the instruction's bits 77:79; srgb_linear encodes the first channel as
# sRGB and leaves the second linear (an sRGB target's blue and alpha).
PACK_MODE = enum("pack_mode", {
   1: 'rg8unorm_srgb',
   2: 'rg16snorm',
   3: 'rg8snorm',
   4: 'rg16unorm',
   5: 'rg8unorm_srgb_linear',
   6: 'rg8unorm',
})
op("pack_unorm", _, srcs = 2, imms = [PACK_MODE])

# G15: the reverse (Apple's normflt, unpack rg8unorm, after its tile loads):
# the two bytes of a 16-bit source to two 16-bit floats, the halves of the
# 32-bit result, or two 32-bit floats, a 64-bit pair, in the same modes; the
# 16-bit modes (rg16snorm, rg16unorm) take the two halves of a 32-bit source
# to a 64-bit pair
op("unpack_unorm", _, srcs = 1, imms = [PACK_MODE])

# G15: a packed float format's 32-bit word to its channels (unpack_float, the
# mode the instruction's bits 49:50 and 58, which its destination's case
# repeats): four 32-bit floats from a 10:10:10:2 normalized word, three from
# an 11:11:10 float word, as Apple's vertex code (unpack
# rgb10a2_unorm_to_float, r16_r17_r18_r19, ^r12)
UNPACK_FLOAT_MODE = enum("unpack_float_mode", {
   1: 'rgb10a2_unorm_to_float',
   3: 'rg11b10f_to_float',
})
op("unpack_float", _, srcs = 1, imms = [UNPACK_FLOAT_MODE])

# G15: the reverse (pack_float, the mode the instruction's bits 107:108):
# four float channels to a 10:10:10:2 normalized word, three (and a fourth
# source the hardware ignores) to an 11:11:10 float word
PACK_FLOAT_MODE = enum("pack_float_mode", {
   1: 'rg11b10f',
   2: 'rgb10a2_unorm',
})
op("pack_float", _, srcs = 4, imms = [PACK_FLOAT_MODE])

# Sources are the coeffient register and the sample index (if applicable).
# perspective is G15's flag on the iteration of W's coefficients, which its
# compiler follows with a reciprocal (G13 has iterproj instead).
op("iter", (0x21, 8, _), srcs = 2, imms = [CHANNELS, INTERPOLATION, PERSPECTIVE])

# Sources are the coeffient register for the varying, the coefficient register
# for W, and the sample index (if applicable)
op("iterproj", (0x21, 8, _), srcs = 3, imms = [CHANNELS, INTERPOLATION])

# G15: the interpolation coordinates (a 32-bit register) of a sample by its
# index or of the centroid, from a 32-bit register (agx_pack3.c)
op("itrcoords", _, srcs = 1, imms = [INTERPOLATION])

# G15's perspective projection (Apple's): the reciprocal of W's flagged
# iteration, and a varying's iteration times it. Sources are the iteration and
# W's coefficient register; then the iteration, the reciprocal, W's
# coefficient register and the varying's.
op("rcp_cf", _, srcs = 2)
op("fmul_cf", _, srcs = 4)

op("ldcf", (0xA1, 8, _), srcs = 1, imms = [CHANNELS])

# G15's ray tracing (agx_pack3.c). SCS memory, the ray's, its record's and the
# driver's: B + (C << SHIFT) + IMM, B and C a register, uniform or immediate.
# Sources are base, index (and the value first for a store); scs_release frees
# the 16-byte chunks MASK names, a lane each.
op("scs_load", _, srcs = 2, imms = [FORMAT, MASK, SHIFT, IMM],
   can_reorder = False, schedule_class = "load")
op("scs_store", _, dests = 0, srcs = 3, imms = [FORMAT, MASK, SHIFT, IMM],
   can_eliminate = False, schedule_class = "store")
op("scs_release", _, dests = 0, srcs = 2, imms = [MASK, SHIFT, IMM],
   can_eliminate = False, schedule_class = "store")

# Sources are the table of acceleration structures (64-bit), the index in it,
# C, D, and cr4096's and cr4097's values; IMM is the 13-bit field. The ray and
# the result are in SCS memory.
op("intersect_ray", _, dests = 0, srcs = 6, imms = [IMM],
   can_eliminate = False, can_reorder = False, schedule_class = "barrier")

# Resumes the unit's traversal; the source is cr2's value (the slot)
op("continue_ray", _, dests = 0, srcs = 1, imms = [IMM],
   can_eliminate = False, can_reorder = False, schedule_class = "barrier")

# In an instance leaf's driver program: the walk goes on in the bottom level,
# entry src[1] (a 32-bit register or a 16-bit immediate) of the BVH heap
# src[0] (a 64-bit register pair)
op("update_bvh", _, dests = 0, srcs = 2,
   can_eliminate = False, can_reorder = False, schedule_class = "barrier")

# The barrier Metal's ray queries put before intersect_ray and the release
# (IMM 2376) and before continue_ray (2312); the flags' meaning is not known
op("ray_barrier", _, dests = 0, imms = [IMM],
   can_eliminate = False, can_reorder = False, schedule_class = "barrier")
op("st_vary", None, dests = 0, srcs = 2, can_eliminate = False)
op("no_varyings", (0x80000051, 4, _), dests = 0, can_eliminate = False)
op("stop", (0x88, 2, _), dests = 0, can_eliminate = False,
   schedule_class = "invalid")
op("trap", (0x08, 2, _), dests = 0, can_eliminate = False,
   schedule_class = "invalid")

# These are modelled as total barriers since they can guard global memory
# access too, and even need to be properly ordered with loads.
op("wait_pix", (0x48, 4, _), dests = 0, imms = [WRITEOUT],
   can_eliminate = False, schedule_class = "barrier")
op("signal_pix", (0x58, 4, _), dests = 0, imms = [WRITEOUT],
   can_eliminate = False, schedule_class = "barrier")

# Sources are the data vector, the coordinate vector, the LOD, the bindless
# table if present (zero for texture state registers), and texture index.
op("image_write", (0xF1 | (1 << 23), 6, 8), dests = 0, srcs = 5, imms
   = [DIM, COHERENT], can_eliminate = False, schedule_class = "store")

# Sources are the image base, image index, the offset within shared memory, and
# the coordinates (or just the layer if implicit).
# TODO: Do we need the short encoding?
op("block_image_store", (0xB1, 10, _), dests = 0, srcs = 4,
   imms = [FORMAT, DIM, EXPLICIT_COORDS], can_eliminate = False, schedule_class = "store")

# Barriers
op("threadgroup_barrier", (0x0068, 2, _), dests = 0, srcs = 0,
   can_eliminate = False, schedule_class = "barrier")

# G15, AGX_G15_LAT=tg: a threadgroup memory fence (a barrier at workgroup scope
# or below on shared memory alone, which needs no instruction of its own): no
# memory access is scheduled across it, and the threadgroup loads issued before
# it are waited for there (agx3_wait_tile_loads, which removes it)
op("tg_fence", _, dests = 0, can_eliminate = False, can_reorder = False,
   schedule_class = "barrier")

def memory_barrier(name, a, b, c):
    op(name, (0xF5 | (a << 10) | (b << 8) | (c << 12), 2, _), dests = 0, srcs = 0,
       can_eliminate = False, schedule_class = "barrier")

memory_barrier("memory_barrier", 1, 2, 9)

# TODO: Not clear what these individually are. Some might be cache flushes?
memory_barrier("image_barrier_1", 2, 2, 10)
memory_barrier("image_barrier_2", 3, 2, 10)
memory_barrier("image_barrier_3", 2, 1, 10)
memory_barrier("image_barrier_4", 3, 1, 10)

memory_barrier("flush_memory_to_texture", 0, 0, 4)

memory_barrier("memory_barrier_2", 2, 2, 9)
memory_barrier("memory_barrier_3", 2, 1, 9)
memory_barrier("unknown_barrier_1", 0, 3, 3)
memory_barrier("unknown_barrier_2", 0, 3, 0)

# Seen with device-scope memory barriers. Again not clear what's what.
memory_barrier("device_barrier_1", 3, 1, 9)
memory_barrier("device_barrier_2", 3, 2, 9)

op("doorbell", (0x60020 | 0x28 << 32, 6, _), dests = 0,
      can_eliminate = False, can_reorder = False, imms = [IMM])

# G15's yield: the SIMD group gives its issue slot away for a while (agx_pack3)
op("yield", _, dests = 0, srcs = 1, can_eliminate = False, can_reorder = False)

# G15's mesh shading (agx_pack3): the vertex buffer's allocation for the
# primitive and vertex counts (16-bit), a move of 32 lanes of threadgroup
# memory into it (the source the 64-bit pair, the immediate its kind), and
# the object stage's child count (the mesh grid's component of the thread)
op("allocate_uvb", _, dests = 0, srcs = 2, can_eliminate = False,
   can_reorder = False, schedule_class = "barrier")
op("uvb_store", _, dests = 0, srcs = 1, imms = [IMM], can_eliminate = False,
   can_reorder = False, schedule_class = "barrier")
op("st_child_count", _, dests = 0, srcs = 1, can_eliminate = False,
   can_reorder = False, schedule_class = "barrier")

op("stack_unmap", (0x00075, 8, _), dests = 1, srcs = 0, can_eliminate = False, can_reorder = False, imms = [IMM])
op("stack_map",   (0x10075, 8, _), dests = 0, srcs = 1, can_eliminate = False, can_reorder = False, imms = [IMM])

op("stack_adjust", encoding = (0x10100b5, 8, _),
      dests = 0, srcs = 0, can_eliminate = False, can_reorder = False,
      imms = [STACK_SIZE], schedule_class = "store")

# source is offset
op("stack_load", encoding = (0x35, 6, 8),
      srcs = 1, imms = [FORMAT, MASK, SCOREBOARD], can_reorder = False,
      schedule_class = "load")

# sources are value and offset
op("stack_store", encoding = (0xb5, 6, 8),
      dests = 0, srcs = 2, imms = [FORMAT, MASK, SCOREBOARD],
      can_eliminate=False, schedule_class = "store")

# Convenient aliases.
op("mov", _, srcs = 1)
op("not", _, srcs = 1)
op("signext", _, srcs = 1)

op("collect", _, srcs = VARIABLE)
op("split", _, srcs = 1, dests = VARIABLE)
op("phi", _, srcs = VARIABLE, schedule_class = "preload")

# The srcs double as destinations. Only deals in registers. This is generated by
# parallel copy lowering and lowered soon after. We need this as a dedicated
# instruction only for RA validation.
op("swap", _, dests = 0, srcs = 2)

op("unit_test", _, dests = 0, srcs = 1, can_eliminate = False)

# Like mov, but takes a register and can only appear at the start. Guaranteed
# to be coalesced during RA, rather than lowered to a real move. 
op("preload", _, srcs = 1, schedule_class = "preload")

# Opposite of preload. Exports a scalar value to a particular register at the
# end of the shader part. Must only appear after the logical end of the exit
# block, this avoids special casing the source's liveness. Logically all exports
# happen in parallel at the end of the shader part.
op("export", _, dests = 0, srcs = 1, imms = [IMM], can_eliminate = False,
   schedule_class = "invalid")

# Pseudo-instructions to set the nesting counter. Lowers to r0l writes after RA.
op("begin_cf", _, dests = 0, can_eliminate = False)
op("break", _, dests = 0, imms = [NEST, TARGET], can_eliminate = False,
   schedule_class = "invalid")

for (name, is_float) in [("break_if_icmp", False), ("break_if_fcmp", True)]:
    op(name, _, dests = 0, srcs = 2,
       imms = [NEST, INVERT_COND, FCOND if is_float else ICOND, TARGET],
       can_eliminate = False, schedule_class = "invalid")
