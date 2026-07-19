/* Copyright 2026 SGLang Team. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ===========================================================================*/

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpSize * kWarpsPerBlock;

template <typename scalar_t>
__global__ void mixed_rmsnorm_kernel(
    const scalar_t* input,
    const float* weight,
    scalar_t* output,
    int64_t rows,
    int64_t hidden_size,
    float eps) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t first_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

  if (hidden_size == 128) {
    for (int64_t row = first_row; row < rows; row += row_stride) {
      const int64_t first_column = lane * 4;
      const int64_t offset = row * hidden_size + first_column;
      float values[4];
      float sum_squares = 0.0f;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        values[index] = static_cast<float>(input[offset + index]);
        sum_squares = fmaf(values[index], values[index], sum_squares);
      }
#pragma unroll
      for (int shuffle_offset = kWarpSize / 2; shuffle_offset > 0; shuffle_offset /= 2) {
        sum_squares += __shfl_down_sync(0xffffffff, sum_squares, shuffle_offset);
      }
      const float inverse_rms =
          __shfl_sync(0xffffffff, rsqrtf(sum_squares / 128.0f + eps), 0);
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        output[offset + index] =
            static_cast<scalar_t>(weight[first_column + index] * (inverse_rms * values[index]));
      }
    }
    return;
  }

  for (int64_t row = first_row; row < rows; row += row_stride) {
    const int64_t row_offset = row * hidden_size;
    float sum_squares = 0.0f;
    for (int64_t column = lane; column < hidden_size; column += kWarpSize) {
      const float value = static_cast<float>(input[row_offset + column]);
      sum_squares = fmaf(value, value, sum_squares);
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      sum_squares += __shfl_down_sync(0xffffffff, sum_squares, offset);
    }
    const float inverse_rms =
        __shfl_sync(0xffffffff, rsqrtf(sum_squares / static_cast<float>(hidden_size) + eps), 0);
    for (int64_t column = lane; column < hidden_size; column += kWarpSize) {
      const float value = static_cast<float>(input[row_offset + column]);
      output[row_offset + column] = static_cast<scalar_t>(value * inverse_rms * weight[column]);
    }
  }
}

void check_tensor(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void mixed_rmsnorm_out(
    const at::Tensor& input,
    const at::Tensor& weight,
    double eps,
    at::Tensor& output) {
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16,
      "input must have dtype float16 or bfloat16");
  check_tensor(input, "input");
  check_tensor(weight, "weight");
  check_tensor(output, "output");
  TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must have dtype float32");
  TORCH_CHECK(output.scalar_type() == input.scalar_type(), "output dtype must match input dtype");
  TORCH_CHECK(input.device() == weight.device(), "input and weight must be on the same device");
  TORCH_CHECK(input.device() == output.device(), "input and output must be on the same device");
  TORCH_CHECK(input.dim() >= 2, "input must have at least two dimensions");
  TORCH_CHECK(input.sizes() == output.sizes(), "output must match input shape");
  TORCH_CHECK(weight.dim() == 1, "weight must be one-dimensional");
  TORCH_CHECK(input.size(-1) == weight.size(0), "weight size must match the hidden dimension");
  TORCH_CHECK(input.size(-1) > 0, "hidden dimension must be positive");
  TORCH_CHECK(input.size(-1) <= 1024, "hidden dimension must not exceed 1024");
  TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, "eps must be finite and non-negative");
  TORCH_CHECK(!output.is_alias_of(input), "output must not alias input");

  const int64_t hidden_size = input.size(-1);
  const int64_t rows = input.numel() / hidden_size;
  TORCH_CHECK(rows <= std::numeric_limits<uint32_t>::max(), "too many rows for CUDA launch");
  if (rows == 0) {
    return;
  }

  const at::cuda::CUDAGuard device_guard(input.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  const int64_t needed_blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int blocks = static_cast<int>(std::min<int64_t>(needed_blocks, 65'535));
  if (input.scalar_type() == at::kHalf) {
    mixed_rmsnorm_kernel<at::Half><<<blocks, kThreads, 0, stream>>>(
        input.data_ptr<at::Half>(),
        weight.data_ptr<float>(),
        output.data_ptr<at::Half>(),
        rows,
        hidden_size,
        static_cast<float>(eps));
  } else {
    mixed_rmsnorm_kernel<at::BFloat16><<<blocks, kThreads, 0, stream>>>(
        input.data_ptr<at::BFloat16>(),
        weight.data_ptr<float>(),
        output.data_ptr<at::BFloat16>(),
        rows,
        hidden_size,
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
