"""Independent PyTorch oracle for the experimental, finite-valued FP4 state pages."""
import torch


def fit(state, name):
    """Return the exact uint8 page and FP32 reconstruction of [B,H,K,V]."""
    if name not in ('nvfp4', 'mxfp4', 'mxfp4_mma'):
        raise ValueError(f'not an FP4 state format: {name}')
    g = 16 if name == 'nvfp4' else 32
    b, h, k, v = state.shape
    x = state.float().reshape(b, h, k, v // g, g).transpose(2, 3)
    target = x.abs().amax(-1, keepdim=True) / 6
    if g == 32:
        frac, exp = torch.frexp(target)
        exp = torch.where(target == 0, -126, exp - (frac == 0.5).int()).clamp(-126, 127)
        scale = torch.ldexp(torch.ones_like(target), exp)
        bits = (exp + 127).byte()
    else:
        stored = target.clamp(2**-9, 448).to(torch.float8_e4m3fn)
        bits, scale = stored.view(torch.uint8), stored.float()
    packed, values = _e2m1(x / scale)
    page = torch.cat((packed.reshape(b, -1), bits.reshape(b, -1)), dim=-1)
    return page, (values*scale).transpose(2, 3).reshape_as(state)


def _e2m1(z):
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=z.device)
    # Midpoint ties go to the even E2M1 mantissa, including the zero bin.
    mag = z.abs().clamp_max(6)
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for i, mid in enumerate((levels[:-1] + levels[1:]) / 2):
        code += (mag >= mid if i % 2 else mag > mid).byte()
    signed = code | (torch.signbit(z).byte() << 3)
    packed = signed[..., ::2] | (signed[..., 1::2] << 4)
    return packed, levels[code.long()].copysign(z)


def normalized_ls_impact(impact):
    # Multiplying all weights in a head by the same constant cannot change
    # its least-squares fit. Use an exact binary rescaling before squaring.
    _, exp = torch.frexp(impact.double().amax(-1, keepdim=True))
    return torch.ldexp(impact.double(), -exp).float()


def fit_dual_nvfp4(state, impact):
    """NVFP4 row-group absmax initialization, followed by Appendix C's weighted column fit."""
    b,h,k,v = state.shape
    x = state.float().reshape(b,h,k,v//16,16).transpose(2,3)
    w = normalized_ls_impact(impact)[None,:,None,:,None]
    r8 = (x.abs().amax(-1,keepdim=True)/6.).clamp(2**-9,448).to(torch.float8_e4m3fn)
    r = r8.float()
    u = x/r
    def stored(c):
        return c.clamp(2**-24,65504).half().float()
    _,level = _e2m1(u)
    z = r*level
    den = (w.square()*z.square()).sum(-2,keepdim=True)
    num = (w.square()*z*x).sum(-2,keepdim=True)
    c = stored(torch.where(den>0,num/torch.where(den>0,den,1.),1.))
    packed, level = _e2m1(u/c)
    page = torch.cat((packed.reshape(b,-1),r8.view(torch.uint8).reshape(b,-1)),dim=-1)
    return page,c.reshape(b,h,v).half(),(level*r*c).transpose(2,3).reshape_as(state)
