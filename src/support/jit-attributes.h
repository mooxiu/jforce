#ifndef JITATTRIBUTES_H
#define JITATTRIBUTES_H

/// index of slice of fortran can start from minus number, this information will
/// be carried across passes for shape specialization.
#define JIT_SLICE_SHIFT_ATTR_NAME "jit.slice_shift"

#define JIT_LITERAL_VAL_ATTR_NAME "jit.literal_val"

#define JIT_ARGS_MAPPING_ATTR_NAME "jit.args_mapping"
#pragma clang deprecated(JIT_ARGS_MAPPING_ATTR_NAME, "avoid use this")

#define JIT_SHAPE_ARG_ATTR_NAME "jit.shape_arg"

#define JIT_OUTLINE_AFFINE_FUNC_PREFIX "outlined_affinefor_"

#define ALIASING_ATTRIBUTE "tf.aliasing_output"

#endif
