#ifndef JITATTRIBUTES_H
#define JITATTRIBUTES_H

/// Index of slice of fortran can start from minus number, this information will
/// be carried across passes for shape specialization.
#define JIT_SLICE_SHIFT_ATTR_NAME "jit.slice_shift"

/// The specific value read from the literal pointer passed by OpenMP runtime.
#define JIT_LITERAL_VAL_ATTR_NAME "jit.literal_val"

#define JIT_SHAPE_ARG_ATTR_NAME "jit.shape_arg"

/// Lower bound and extent of each dim, read from the descriptor of an array.
/// e.g. {0, 6, -1, 5} for a(0:5,-1:3). DescriptorArgsPass uses and removes it.
#define JIT_ARRAY_BOUNDS_ATTR_NAME "jit.array_bounds"

/// A by-value argument the kernel never reads: its only use is returning it as
/// is (see MarkDeadArgsPass). The runtime erases it before compiling.
#define JIT_DEAD_ARG_ATTR_NAME "jit.dead_arg"

/// Used to mark which function is affine function and supposed to be raised by
/// Enzyme's Passes.
#define JIT_OUTLINE_AFFINE_FUNC_PREFIX "outlined_affinefor_"

/// Mark argument as aliasing so XLA can reuse the buffer when modifying.
/// XLA document only mentions the usage, the specific attribute is retrieved by
/// reading the code, meaning it could be changed along XLA's version change.
#define ALIASING_ATTRIBUTE "tf.aliasing_output"

#define JIT_ARGS_MAPPING_ATTR_NAME "jit.args_mapping"
#pragma clang deprecated(JIT_ARGS_MAPPING_ATTR_NAME, "avoid use this")

#endif
