import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5  # this is the default for BatchNorm


def _group_norm(c_out, max_groups=8):
    """GroupNorm with the largest valid group count up to max_groups."""
    groups = next(
        g for g in range(min(c_out, max_groups), 0, -1)
        if c_out % g == 0
    )
    return nn.GroupNorm(groups, c_out)

# ---------------------------------------------------------------------------------
class Attn(nn.Module):
    def __init__(self, c_int, c_out, depth, b=False, twod=False):
        super(Attn, self).__init__()
        if twod:
            self.squeeze = nn.Sequential(
                Conv2(c_out, k=1, s=1, p=0, b=b),
            )
        else:
            self.squeeze = nn.Sequential(
                Conv3(c_out, k=(depth, 1, 1), s=1, p=0, b=b),
            )

        self.layer_sig = nn.Sequential(
            Conv2(c_int, k=1, s=1, p=0, b=b), 
        )
        self.gate_sig = nn.Sequential(
            Conv2(c_int, k=1, s=1, p=0, b=b),
        )
        self.relu = nn.GELU()
        # Raw 1x1 projection + sigmoid: no GELU/dropout before the gate.
        self.psi = nn.Sequential(
            nn.Conv2d(c_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.reset_gate_bias()

    def reset_gate_bias(self, value=2.0):
        nn.init.constant_(self.psi[0].bias, value)

    def forward(self, gate, layer):
        layer = self.squeeze(layer).squeeze(2)
        g = self.gate_sig(gate)
        l = self.layer_sig(layer)
        out = self.relu(l + g)
        return layer * self.psi(out)

# ---------------------------------------------------------------------------------
class Conv3(nn.Module):
    def __init__(self, c_out, k=3, s=1, p=1, d=1, b=False, drop_p=0.0, res=False, norm=False):
        super(Conv3, self).__init__()
        self.res = res
        layers = [
            nn.LazyConv3d(c_out, kernel_size=k, stride=s, padding=p, padding_mode='replicate', dilation=d, bias=b),
        ]
        if norm:
            layers.append(_group_norm(c_out))
        layers.extend([
            nn.GELU(),
            #nn.NORM?3d(eps=EPS, track_running_stats=False),
            nn.Dropout3d(p=drop_p)
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.res:
            return x + self.net(x)
        else:
            return self.net(x)

# ---------------------------------------------------------------------------------
class Conv2(nn.Module):
    def __init__(self, c_out, k=3, s=1, p=1, d=1, b=False, drop_p=0.0, res=False, norm=False):
        super(Conv2, self).__init__()
        self.res = res
        layers = [
            nn.LazyConv2d(c_out, kernel_size=k, stride=s, padding=p, padding_mode='replicate', dilation=d, bias=b),
        ]
        if norm:
            layers.append(_group_norm(c_out))
        layers.extend([
            nn.GELU(),
            #nn.NORM?2d(eps=EPS, track_running_stats=False),
            nn.Dropout2d(p=drop_p)
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.res:
            return x + self.net(x)
        else:
            return self.net(x)

# ---------------------------------------------------------------------------------
class TConv3(nn.Module):
    def __init__(self, c_out, k=3, s=1, p=1, op=0, b=False, drop_p=0.0):
        super(TConv3, self).__init__()
        self.p = p
        self.net = nn.Sequential(
            nn.LazyConvTranspose3d(c_out, kernel_size=k, stride=s, padding=p, output_padding=op, bias=b),
            nn.GELU(),
            #nn.NORM?3d(eps=EPS, track_running_stats=False),
            nn.Dropout3d(p=drop_p)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------------------------------
class TConv2(nn.Module):
    def __init__(self, c_out, k=3, s=1, p=1, op=0, b=False, drop_p=0.0):
        super(TConv2, self).__init__()
        self.net = nn.Sequential(
            nn.LazyConvTranspose2d(c_out, kernel_size=k, stride=s, padding=p, output_padding=op, bias=b),
            nn.GELU(),
            #nn.NORM?2d(eps=EPS, track_running_stats=False),
            nn.Dropout2d(p=drop_p)
        )
        

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------------------------------
class Upsample2(nn.Module):
    def __init__(self, c_out, k=3, s=1, p=1, b=False, drop_p=0.0):
        super(Upsample2, self).__init__()
        self.net = nn.Sequential(
            nn.LazyConv2d(c_out, kernel_size=k, stride=s, padding=p, padding_mode='replicate', bias=b),
            nn.GELU(),
            # addition of below to correct upsampling artifacts?
            nn.LazyConv2d(c_out, kernel_size=k, stride=s, padding=p, padding_mode='replicate', bias=b),
            nn.GELU(),
            nn.LazyConv2d(c_out, kernel_size=k, stride=s, padding=p, padding_mode='replicate', bias=b),
            nn.GELU(),
            #nn.NORM?2d(eps=EPS, track_running_stats=False),
            nn.Dropout2d(p=drop_p)
        )
        

    def forward(self, x, size):
        up = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        return self.net(up)

# ---------------------------------------------------------------------------------
class SelectionUnit2(nn.Module):
    def __init__(self, c_out):
        super(SelectionUnit2, self).__init__()
        self.net = nn.Sequential(
            nn.GELU(),
            nn.LazyConv2d(c_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        #NOTE: if wanting to see selection on these need to return output of net()
        return x * self.net(x)

# ---------------------------------------------------------------------------------
class SelectionUnit3(nn.Module):
    def __init__(self, c_out):
        super(SelectionUnit3, self).__init__()
        self.net = nn.Sequential(
            nn.GELU(),
            nn.LazyConv3d(c_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.net(x)

# ---------------------------------------------------------------------------------
class QuantileHead(nn.Module):
    """Monotone-by-construction multi-quantile output head.

    Channel k estimates the ``grid[k]`` quantile of the target (standardized
    log1p(precip) space; expm1 is monotone so fitted quantiles transfer to mm
    unchanged).  The anchor conv emits the lowest grid quantile and the
    remaining channels are cumulative softplus increments, so predicted
    quantile curves cannot cross.

    Biases are always on: ``set_levels`` (call after the Lazy dry-run, e.g.
    via ``Simple.init_quantile_levels``) places each channel at its empirical
    train-set quantile so training starts from per-quantile climatology.
    """
    def __init__(self, grid):
        super(QuantileHead, self).__init__()
        self.grid = list(grid)
        self.anchor = nn.LazyConv2d(1, kernel_size=1, stride=1, padding=0, bias=True)
        self.incr = nn.LazyConv2d(len(self.grid) - 1, kernel_size=1, stride=1, padding=0, bias=True)

    def set_levels(self, levels):
        """Init biases so channel k starts at ``levels[k]``; zero the head weights.

        ``levels`` are empirical train-set target quantiles in standardized
        log1p space (written by ``baselines.py`` to
        ``models/<name>/quantile_levels.json``).  Requires materialised
        parameters (run the Lazy dry-run first).

        Zero weights make the initial output exactly the per-quantile
        climatology field, and (unlike damped random weights) make the
        break-out into spatially-structured predictions deterministic: head
        weights grow from zero in the direction the pinball gradient wants,
        after which gradients flow into the trunk.  Damped-kaiming heads sit
        on a constant-field plateau where escape is a per-seed coin flip.
        """
        with torch.no_grad():
            lv = torch.as_tensor(list(levels), dtype=torch.float32,
                                 device=self.anchor.bias.device)
            gaps = (lv[1:] - lv[:-1]).clamp_min(1e-3)
            self.anchor.bias.copy_(lv[:1].to(self.anchor.bias.dtype))
            self.incr.bias.copy_(torch.log(torch.expm1(gaps)).to(self.incr.bias.dtype))
            self.anchor.weight.zero_()
            self.incr.weight.zero_()

    def forward(self, x):
        a = self.anchor(x)
        d = F.softplus(self.incr(x))
        return torch.cat([a, a + torch.cumsum(d, dim=1)], dim=1)
