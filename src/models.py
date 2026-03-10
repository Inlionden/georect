import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class MultiLayerViTEncoder(nn.Module):
    """Multi-layer ViT encoder with hierarchical feature extraction.
    FIX: feeds 512×512 natively (32×32 tokens) instead of downscaling to 224."""

    def __init__(self, model_name="vit_base_patch16_224", pretrained=True, tap_layers=[3, 6, 9, 12]):
        super().__init__()
        # Create ViT at 512 resolution — timm interpolates pos embeddings automatically
        self.model = timm.create_model(model_name, pretrained=pretrained,
                                        num_classes=0, img_size=512)
        self.embed_dim = self.model.embed_dim  # 768
        self.patch_size = 16
        self.tap_layers = tap_layers
        self.num_taps = len(tap_layers)
        self._features = {}

        # Enable gradient checkpointing to save VRAM
        try:
            self.model.set_grad_checkpointing(enable=True)
        except AttributeError:
            pass  # older timm version

        # Register hooks on tap layers
        for idx in self.tap_layers:
            layer_idx = idx - 1  # tap_layers are 1-indexed
            self.model.blocks[layer_idx].register_forward_hook(self._get_hook(idx))

    def _get_hook(self, idx):
        def hook(module, input, output):
            self._features[idx] = output
        return hook

    def forward(self, x):
        B = x.shape[0]

        # ── ImageNet normalization (CRITICAL — ViT was pretrained on this) ──
        mean = IMAGENET_MEAN.to(x.device)
        std  = IMAGENET_STD.to(x.device)
        x_norm = (x - mean) / std

        # ── Forward through ViT at native 512×512 (NO downscale) ──
        self._features = {}
        _ = self.model.forward_features(x_norm)

        # 512 / 16 = 32×32 patch tokens
        h = w = x.shape[-1] // self.patch_size  # 32

        features = []
        for idx in self.tap_layers:
            feat = self._features[idx][:, 1:, :]  # remove CLS token
            feat = feat.transpose(1, 2).reshape(B, self.embed_dim, h, w)
            features.append(feat)
        return features  # list of [B, 768, 32, 32]


class HierarchicalFusion(nn.Module):
    """Fuse multi-layer ViT features."""

    def __init__(self, embed_dim=768, num_layers=4, out_ch=256):
        super().__init__()
        total_ch = embed_dim * num_layers

        self.fusion = nn.Sequential(
            nn.Conv2d(total_ch, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        self.attention = nn.Sequential(
            nn.Conv2d(out_ch, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, features):
        x = torch.cat(features, dim=1)
        fused = self.fusion(x)
        attn = self.attention(fused)
        return fused * attn


class ASPPBottleneck(nn.Module):
    """Atrous Spatial Pyramid Pooling."""

    def __init__(self, in_ch=256, out_ch=256, rates=[6, 12, 18]):
        super().__init__()

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        self.atrous = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ) for r in rates
        ])

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (2 + len(rates)), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        h, w = x.shape[2:]
        feats = [self.conv1x1(x)]
        feats.extend([layer(x) for layer in self.atrous])

        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, (h, w), mode='bilinear', align_corners=False)
        feats.append(global_feat)

        return self.project(torch.cat(feats, dim=1))


class EdgeBranch(nn.Module):
    """CNN-based edge detection branch."""

    def __init__(self, in_ch=3, out_ch=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, 1, 1)
        )

    def forward(self, x):
        return self.net(x)


class GatedEdgeAttention(nn.Module):
    """Gated Edge Attention mechanism."""

    def __init__(self, edge_ch=32, context_ch=256):
        super().__init__()

        self.gate_conv = nn.Sequential(
            nn.Conv2d(context_ch, edge_ch, 1),
            nn.BatchNorm2d(edge_ch),
            nn.Sigmoid()
        )

        self.refine = nn.Sequential(
            nn.Conv2d(edge_ch, edge_ch, 3, padding=1),
            nn.BatchNorm2d(edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(edge_ch, edge_ch, 3, padding=1),
            nn.BatchNorm2d(edge_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, edge_feat, context_feat):
        context_resized = F.interpolate(
            context_feat,
            size=edge_feat.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        gate = self.gate_conv(context_resized)
        gated = edge_feat * gate
        refined = self.refine(gated)
        return refined, gate


class EdgeGuidedDecoder(nn.Module):
    """Progressive decoder with multi-scale edge guidance.
    FIX: sizes updated for 32×32 ViT output → 512×512 final.
    32 → 64 → 128 → 256 → 512 (four 2× upsamples, no final interpolate)."""

    def __init__(self, in_ch=256, edge_ch=32):
        super().__init__()

        # 32→64
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(in_ch, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        # 64→128
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # 128→256
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # 256→512
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        # Edge fusion at 128×128, 256×256, 512×512
        self.fusion_128 = nn.Sequential(
            nn.Conv2d(64 + edge_ch, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.fusion_256 = nn.Sequential(
            nn.Conv2d(32 + edge_ch, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.fusion_512 = nn.Sequential(
            nn.Conv2d(16 + edge_ch, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.out_conv = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, x, edge_feat):
        # x: [B, 256, 32, 32]
        x = self.up1(x)    # → [B, 128, 64, 64]
        x = self.up2(x)    # → [B, 64, 128, 128]

        # Fusion at 128×128
        edge_128 = F.interpolate(edge_feat, x.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, edge_128], dim=1)
        x = self.fusion_128(x)

        x = self.up3(x)    # → [B, 32, 256, 256]

        # Fusion at 256×256
        edge_256 = F.interpolate(edge_feat, x.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, edge_256], dim=1)
        x = self.fusion_256(x)

        x = self.up4(x)    # → [B, 16, 512, 512]

        # Fusion at 512×512
        edge_512 = F.interpolate(edge_feat, x.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, edge_512], dim=1)
        x = self.fusion_512(x)

        out = self.out_conv(x)  # → [B, 1, 512, 512]
        return out


class EdgeUNetViT(nn.Module):
    """Complete Edge-Guided UNet with ViT Encoder."""

    def __init__(self, use_edge=True):
        super().__init__()
        self.use_edge = use_edge

        self.encoder = MultiLayerViTEncoder(tap_layers=[3, 6, 9, 12])
        self.fusion = HierarchicalFusion(embed_dim=768, num_layers=4, out_ch=256)
        self.aspp = ASPPBottleneck(in_ch=256, out_ch=256)

        if use_edge:
            self.edge_branch = EdgeBranch(in_ch=3, out_ch=32)
            self.edge_gate = GatedEdgeAttention(edge_ch=32, context_ch=256)
        else:
            self.edge_branch = None
            self.edge_gate = None

        self.decoder = EdgeGuidedDecoder(in_ch=256, edge_ch=32)
        self._init_weights()

    def _init_weights(self):
        """Initialize only non-pretrained layers (skip ViT encoder)."""
        for name, m in self.named_modules():
            if 'encoder.model' in name:
                continue  # Don't touch pretrained ViT weights
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B, C, H, W = x.shape

        # Context path (ViT encoder + fusion + ASPP)
        multi_scale_feats = self.encoder(x)        # list of [B, 768, 32, 32]
        fused_context = self.fusion(multi_scale_feats)  # [B, 256, 32, 32]
        rich_context = self.aspp(fused_context)         # [B, 256, 32, 32]

        # Edge path
        if self.use_edge and self.edge_branch is not None:
            raw_edge = self.edge_branch(x)             # [B, 1, 512, 512]
            edge_feat = raw_edge.repeat(1, 32, 1, 1)   # [B, 32, 512, 512]
            gated_edge, gate_map = self.edge_gate(edge_feat, rich_context)
        else:
            gated_edge = torch.zeros(B, 32, H, W, device=x.device)
            gate_map = None

        # Decode: 32×32 → 512×512
        mask_logits = self.decoder(rich_context, gated_edge)

        return mask_logits, gated_edge, gate_map

# auto-commit
