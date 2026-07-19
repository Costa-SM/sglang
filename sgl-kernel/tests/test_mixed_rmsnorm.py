import pytest
import sgl_kernel
import torch
from torch.nn import functional as F


def _run(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return sgl_kernel.mixed_rmsnorm(input, weight, eps)


def _reference(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(input.float(), (input.shape[-1],), weight, eps).to(input.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 64), (17, 128), (2, 3, 256), (9, 1024)])
def test_mixed_rmsnorm_matches_fp32_weight_reference(dtype, shape):
    generator = torch.Generator(device="cuda").manual_seed(15_071 + len(shape))
    input = torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
    weight = torch.randn(
        shape[-1], device="cuda", dtype=torch.float32, generator=generator
    )

    actual = _run(input, weight, 1e-5)
    expected = _reference(input, weight, 1e-5)

    if shape[-1] == 128:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)
    assert torch.isfinite(actual).all()


def test_mixed_rmsnorm_is_deterministic_at_width_128():
    generator = torch.Generator(device="cuda").manual_seed(128)
    input = torch.randn(
        (4096, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weight = torch.randn(128, device="cuda", dtype=torch.float32, generator=generator)

    first = _run(input, weight, 1e-5)
    second = _run(input, weight, 1e-5)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_mixed_rmsnorm_rejects_unsupported_contracts():
    input = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device="cuda", dtype=torch.float32)
    output = torch.empty_like(input)

    with pytest.raises(RuntimeError, match="float16 or bfloat16"):
        torch.ops.sgl_kernel.mixed_rmsnorm_out(input.float(), weight, 1e-5, output)
    with pytest.raises(RuntimeError, match="float32"):
        torch.ops.sgl_kernel.mixed_rmsnorm_out(input, weight.bfloat16(), 1e-5, output)
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops.sgl_kernel.mixed_rmsnorm_out(
            input[:, ::2], weight[::2].contiguous(), 1e-5, output[:, ::2]
        )
