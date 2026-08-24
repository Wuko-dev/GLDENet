import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)
    
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class LS_ConvMix(nn.Module):
    def __init__(self, dim, large_kernel=7, small_kernel=3, groups=4):
        super().__init__()
        self.dim = dim
        self.sk = small_kernel
        self.groups = groups
        
        self.lkp_dw = nn.Conv2d(dim, dim, kernel_size=large_kernel, padding=large_kernel//2, groups=dim)
        self.lkp_pw = nn.Conv2d(dim, groups * (small_kernel ** 2), 1)
        
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        w = self.lkp_pw(self.lkp_dw(x))  # 大卷积提取特征，生成小卷积核
        w = rearrange(w, 'b (g k) h w -> b g k (h w)', g=self.groups, k=self.sk**2)
        w = F.softmax(w, dim=2)
        
        v = self.v_proj(x)
        v_unf = F.unfold(v, kernel_size=self.sk, padding=self.sk//2)
        v_unf = rearrange(v_unf, 'b (g c k) n -> b g c k n', g=self.groups, k=self.sk**2)
        
        out = (w.unsqueeze(2) * v_unf).sum(dim=3)
        out = rearrange(out, 'b g c (h w) -> b (g c) h w', h=H, w=W)
        return self.out_proj(out)

class GDSA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1)        
        self.ls_convmix = LS_ConvMix(c, large_kernel=7, small_kernel=3, groups=4)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv2 = nn.Conv2d(c, c, 1, bias=False)
        
    def forward(self, inp):
        x = self.ls_convmix(inp)
        x = x * self.sca(x)
        gate = torch.tanh(self.conv1(inp))
        x = gate * x
        out = self.conv2(x)

        return out

class FeatureWiseAffine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.channel_scale = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        self.spatial_scale = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.Conv2d(dim, 1, 1, bias=False),
        )
        self.conv_out = nn.Conv2d(dim, dim, 1, bias=False)

        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x):
        c_attn = self.channel_scale(x)           # (B, C, 1, 1)
        s_attn = self.spatial_scale(x)           # (B, 1, H, W)

        modulation = self.alpha * c_attn + self.beta * s_attn
        x = self.conv_out(x * modulation)
        return x
    
class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2):
        super().__init__()
        dim = c * DW_Expand
        self.norm1 = LayerNorm2d(c)
        
        self.affine = FeatureWiseAffine(c)
        self.gdsa = GDSA(c)
        self.norm2 = LayerNorm2d(c)

        self.norm3 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dim, 1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.sg = SimpleGate()
        self.conv3 = nn.Conv2d(dim//2, c, 1, bias=True)

        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):

        ## channel and spatial modulation
        x = self.norm1(inp)
        x = self.affine(x)
        y = inp + x
        
        ## GDSA
        x = self.norm2(y)
        x = self.gdsa(x)
        z = y + x 

        ## FFN / MLP
        x = self.norm3(z) ### 相比较v1版本这里更改为z
        x = self.conv2(self.conv1(x))
        x = self.sg(x)
        x = self.conv3(x)

        return z + self.beta * x



class Enhance_model(nn.Module):
    def __init__(self, img_channel=3, width=40, middle_blk_num=1, 
                 enc_blk_nums=[1,1,4], dec_blk_nums=[1,1,2], drop_out_rate=0.):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, stride=1, bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.encfea = nn.ModuleList()

        chan = width
        for n in enc_blk_nums:
            self.encoders.append(nn.ModuleList([NAFBlock(c=chan) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chan, chan*2, 2, 2))
            chan *= 2

        self.middle_blks = nn.ModuleList([NAFBlock(c=chan) for _ in range(middle_blk_num)])

        for n in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan*2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.ModuleList([NAFBlock(c=chan) for _ in range(n)]))

        self.padder_size = 2 ** len(enc_blk_nums)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, stride=1, bias=True)
        self.beta = nn.Parameter(torch.zeros((1, img_channel, 1, 1)), requires_grad=True)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp_pad = self.check_image_size(inp)
        x = self.intro(inp_pad)
        encs = []

        # Encoder
        for encoder_block, down in zip(self.encoders, self.downs):
            for blk in encoder_block:
                x = blk(x)
            encs.append(x)
            x = down(x)

        # Middle
        for blk in self.middle_blks:
            x = blk(x)

        # Decoder
        for decoder_blocks, up, skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            _, _, h, w = x.shape
            x = x + skip  # skip connection
            for blk in decoder_blocks:
                x = blk(x)

        x = self.ending(x)
        x = x + inp_pad
        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x

if __name__ == '__main__':
    from ptflops import get_model_complexity_info
    
    img_channel = 3
    width = 40
    enc_blks = [1, 1, 4]
    middle_blk_num = 1
    dec_blks = [1, 1, 2]
    inp_shape = (3, 256, 256)
    
    net = Enhance_model(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
                        enc_blk_nums=enc_blks, dec_blk_nums=dec_blks).to('cuda')
    
    torch.cuda.synchronize()
    net.eval()

    with torch.no_grad():
        dummy = torch.randn(1, *inp_shape).to('cuda')
        output = net(dummy)
        print(f"Input shape:   {dummy.shape}")
        print(f"Output shape:  {output.shape}")
    
    macs, params = get_model_complexity_info(
        net,
        inp_shape,
        as_strings=False,
        verbose=False,
        print_per_layer_stat=False
    )
    print(f"\nParams: {params/2**20:.3f} M")
    print(f"FLOPs:   {macs/2**30:.3f} G")