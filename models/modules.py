import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from spikingjelly.activation_based import neuron, functional

""" ---------------------------------- """
"""   Proposed modules in this paper   """
# Spatio-Temporal Activity Enhancement Representation Method
class STAE(nn.Module):
    def __init__(self, in_dim=1, out_dim=32, tau=2.0, step=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.step = step

        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(out_dim),
            neuron.LIFNode(tau=tau, detach_reset=True)
        )

        self.pool1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            neuron.LIFNode(tau=tau, detach_reset=True)
        )

        self.pool2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=4, padding=2),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            neuron.LIFNode(tau=tau, detach_reset=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(),
        )

        self.temporal_attn = nn.Sequential(
            nn.Conv3d(out_dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.out_proj = nn.Conv2d(out_dim, in_dim, kernel_size=1)

    def forward(self, ev, map):
        B, C, H, W = ev.shape
        map = rearrange(map, 'B (D C) H W -> D B C H W', C=self.in_dim)
        T, _, _, _, _ = map.shape
        self.step = T

        map1_spike, map2_spike, map3_spike = [], [], []

        for t in range(self.step):
            x = map[t]
            m1 = self.stem(x)
            m2 = self.pool1(m1)
            m2 = F.interpolate(m2, size=m1.shape[-2:], mode='bilinear', align_corners=False)
            m3 = self.pool2(m1)
            m3 = F.interpolate(m3, size=m1.shape[-2:], mode='bilinear', align_corners=False)

            map1_spike.append(m1)
            map2_spike.append(m2)
            map3_spike.append(m3)

        map1 = torch.stack(map1_spike, dim=2)  # [B, C, T, H, W]
        map2 = torch.stack(map2_spike, dim=2)
        map3 = torch.stack(map3_spike, dim=2)
        fused_map = map1 + map2 + map3

        attn_mask = self.temporal_attn(fused_map)  # [B, 1, T, H, W]
        weighted_map = (fused_map * attn_mask).sum(dim=2) / (attn_mask.sum(dim=2) + 1e-6)

        fused = self.fusion(weighted_map)

        mask = self.out_proj(fused)  # [B, in_dim, h, w]
        mask = F.interpolate(mask, size=(H, W), mode='bilinear', align_corners=False)
        mask = torch.sigmoid(mask)

        functional.reset_net(self)

        return ev * mask + ev

# four stage encoder
class Four_Stage_Encoder(nn.Module):
    def __init__(self, dim=[32, 64]):
        super().__init__()
        self.dim_ev, self.dim_img = dim

        self.sigmoid = nn.Sigmoid()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fused_dim = self.dim_ev + self.dim_img
        self.fc = nn.Sequential(
            nn.Conv2d(self.fused_dim, self.fused_dim // 16, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(self.fused_dim // 16, self.fused_dim, 1, bias=False)
        )

        self.conv = nn.Conv2d(4, 2, 7, padding=3, bias=False)
        self.gamma_ev = nn.Parameter(torch.zeros(self.dim_ev, 1, 1))
        self.gamma_img = nn.Parameter(torch.zeros(self.dim_img, 1, 1))

        if self.dim_ev != self.dim_img:
            self.proj = nn.Conv2d(self.dim_ev, self.dim_img, kernel_size=1, bias=False)

        self.norm_ev = LayerNorm(normalized_shape=self.dim_img, data_format='channels_first')
        self.norm_img = LayerNorm(normalized_shape=self.dim_img, data_format='channels_first')
        self.i2e = MSCF (in_channels_x=self.dim_img, in_channels_y=self.dim_img, key_channels=self.dim_img, head_count=4)
        self.e2i = MSCF (in_channels_x=self.dim_img, in_channels_y=self.dim_img, key_channels=self.dim_img, head_count=4)

        self.gate = nn.Sequential(
            nn.Conv2d(self.dim_img * 2, self.dim_img * 2 // 16, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.dim_img * 2 // 16, 2, kernel_size=1, bias=False),
            nn.Softmax(dim=1)
        )

        self.norm_ffn = LayerNorm(normalized_shape=self.dim_img, data_format='channels_first')
        self.ffn = FFN(in_features=self.dim_img, hidden_features=self.dim_img // 4)

    def forward(self, ev, img):
        B, C, H, W = ev.shape

        mm = torch.cat([ev, img], dim=1)
        ca = self.sigmoid(self.fc(self.avg_pool(mm)) + self.fc(self.max_pool(mm)))
        ev_rec = ev * ca[:, :C, :, :]
        img_rec = img * ca[:, C:C+self.dim_img, :, :]

        sa = torch.cat([
            torch.mean(ev_rec, dim=1, keepdim=True),
            torch.max(ev_rec, dim=1, keepdim=True)[0],
            torch.mean(img_rec, dim=1, keepdim=True),
            torch.max(img_rec, dim=1, keepdim=True)[0]
        ], dim=1)
        sa = self.sigmoid(self.conv(sa))

        ev_rec = ev_rec * sa[:, 0:1, :, :] * self.gamma_ev + ev
        img_rec = img_rec * sa[:, 1:2, :, :] * self.gamma_img + img
        ev_out, img_out = ev_rec, img_rec

        if self.dim_ev != self.dim_img:
            ev_rec_p = self.proj(ev_rec)
        else:
            ev_rec_p = ev_rec

        ev_f = self.norm_ev(ev_rec_p)
        img_f = self.norm_img(img_rec)

        ev_f = self.i2e(ev_f, img_f) + ev_rec_p
        img_f = self.e2i(img_f, ev_f) + img_rec

        out = self.gate(torch.cat([ev_f, img_f], dim=1))
        out = ev_rec_p * out[:, 0:1, :, :] + img_rec * out[:, 1:2, :, :]
        out = self.ffn(self.norm_ffn(out)) + out

        return out, ev_out, img_out

# Multi-Scale Contextual Fusion Module
class MSCF (nn.Module):
    def __init__(self, in_channels_x, in_channels_y, key_channels, head_count=4, window_sizes=[4, 8, 12]):
        super().__init__()
        self.key_channels = key_channels
        self.head_count = head_count
        self.window_sizes = window_sizes
        self.window_area_max = max([ws ** 2 for ws in window_sizes])

        self.query_conv = nn.Conv2d(in_channels_x, key_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels_y, key_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels_y, key_channels, kernel_size=1)
        self.reproject = nn.Conv2d(key_channels, in_channels_x, kernel_size=1)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * max(window_sizes) - 1) ** 2, head_count)
        )

        self.relative_position_index_dict = {}

        self.ffn = nn.Sequential(
            nn.Conv2d(in_channels_x, in_channels_x * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels_x * 4, in_channels_x, kernel_size=1)
        )

        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_channels_x + in_channels_y, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        B, _, H, W = x.shape
        outputs = []
        for window_size in self.window_sizes:
            out = self.swin_block(x, y, window_size, shift=True)
            outputs.append(out)

        attn_out = sum(outputs) / len(outputs)

        gate = self.gate_conv(torch.cat([x, y], dim=1))
        fused = attn_out * gate + x * (1 - gate)
        out = self.reproject(fused)
        out = out + self.ffn(out)
        return out

    def swin_block(self, x, y, window_size, shift=False):
        B, _, H, W = x.shape
        pad_h = (window_size - H % window_size) % window_size
        pad_w = (window_size - W % window_size) % window_size
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        y = F.pad(y, (0, pad_w, 0, pad_h), mode='reflect')
        Hp, Wp = x.shape[2], x.shape[3]

        if shift:
            shift_size = window_size // 2
            x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(2, 3))
            y = torch.roll(y, shifts=(-shift_size, -shift_size), dims=(2, 3))

        Q = self.query_conv(x)
        K = self.key_conv(y)
        V = self.value_conv(y)

        Q = self.window_partition(Q, window_size)
        K = self.window_partition(K, window_size)
        V = self.window_partition(V, window_size)

        scale = (self.key_channels // self.head_count) ** -0.5
        attn = (Q @ K.transpose(-2, -1)) * scale

        N = window_size * window_size
        if window_size not in self.relative_position_index_dict:
            coords = torch.arange(window_size)
            coords = torch.stack(torch.meshgrid(coords, coords, indexing='ij'))  # [2, window_size, window_size]
            coords_flatten = coords.flatten(1)  # [2, N]
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, N, N]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords += window_size - 1  # shift to >= 0
            relative_coords[:, :, 0] *= 2 * window_size - 1
            relative_position_index = relative_coords.sum(-1)  # [N, N]
            self.relative_position_index_dict[window_size] = relative_position_index

        relative_position_index = self.relative_position_index_dict[window_size].to(x.device)
        relative_position_bias = self.relative_position_bias_table[relative_position_index.view(-1)]
        relative_position_bias = relative_position_bias.view(N, N, self.head_count).permute(2, 0, 1)  # [head, N, N]
        attn = attn + relative_position_bias.unsqueeze(0)  # [1, head, N, N]

        attn = F.softmax(attn, dim=-1)
        out = attn @ V

        out = out.reshape(-1, self.key_channels, window_size, window_size)
        out = self.window_reverse(out, Hp, Wp, window_size)

        if shift:
            shift_size = window_size // 2
            out = torch.roll(out, shifts=(shift_size, shift_size), dims=(2, 3))

        return out[:, :, :H, :W]

    def window_partition(self, x, window_size):
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // window_size, window_size, W // window_size, window_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(-1, C, window_size * window_size).transpose(1, 2)
        x = x.reshape(-1, self.head_count, window_size * window_size, self.key_channels // self.head_count)
        return x

    def window_reverse(self, x, H, W, window_size):
        B = x.shape[0] // ((H // window_size) * (W // window_size))
        x = x.reshape(B, H // window_size, W // window_size, self.key_channels, window_size, window_size)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.reshape(B, self.key_channels, H, W)
        return x

class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU(inplace=True), drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features)
        self.act = act_layer
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
