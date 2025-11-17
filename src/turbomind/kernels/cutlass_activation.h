#pragma once

#include "src/turbomind/core/core.h"

namespace turbomind {

// CUTLASS-based SiLU and Mul activation kernel
void CutlassSiluAndMul(Ref<Tensor> output, const Tensor& gate_up, cudaStream_t stream);

}  // namespace turbomind
