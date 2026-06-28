"""Microscaling FP4 (MXFP4) quantization for expert weights.

Weights are quantized along the input dimension in blocks. Each block stores
its values as 4-bit E2M1 floats (two packed per byte) plus one shared scale.
dequant reconstructs the float weight."""

import torch

# E2M1: 3-bit magnitude (sign in the high bit). The 8 magnitudes:
_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_LUT = torch.cat([_MAG, -_MAG])          # 16 values, indexed by the 4-bit code
_MAX = 6.0


def quantize_mxfp4(w, block_size=32):
    """w: (out, in) float. Returns (packed uint8, scales) with `in` split into
    blocks of block_size (in must be divisible by block_size)."""
    out, inp = w.shape
    assert inp % block_size == 0
    wb = w.reshape(out, inp // block_size, block_size)
    scales = wb.abs().amax(dim=-1).clamp_min(1e-8) / _MAX        # per-block scale
    units = wb / scales[..., None]                              # in fp4 units
    # nearest E2M1 magnitude, keep sign
    mag = units.abs().unsqueeze(-1)
    code_mag = (mag - _MAG.to(w.device)).abs().argmin(dim=-1)   # 0..7
    codes = code_mag + (units < 0).to(torch.long) * 8           # add sign bit -> 0..15
    codes = codes.reshape(out, inp).to(torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, scales.to(torch.float32)


def dequant_mxfp4(packed, scales, block_size=32):
    """Inverse of quantize_mxfp4. Returns the reconstructed (out, in) float."""
    out = packed.shape[0]
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    codes = torch.stack([lo, hi], dim=-1).reshape(out, -1).long()   # interleave back
    vals = _LUT.to(packed.device)[codes]                            # (out, in)
    inp = vals.shape[1]
    vals = vals.reshape(out, inp // block_size, block_size)
    return (vals * scales[..., None]).reshape(out, inp)
