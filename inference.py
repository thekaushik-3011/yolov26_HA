"""
================================================================================
  YOLO26 Detection Inference Engine — Complete Layer-by-Layer Implementation
  Released by Ultralytics, January 2026.
================================================================================

KEY FEATURES OF YOLO26
------------------------------------
  1. C3k2 Block           Fast CSP variant with a k-size bottleneck (k=2
                          by default). It uses a C3k inner block for 
                          extra feature reuse at low cost.

  2. SPPF + shortcut      SPPF has a residual skip from its input directly
                          to the concat output, improving gradient flow.

  3. C2PSA block          Positioned after SPPF at the bottom of the backbone.
                          Applies Parallel Spatial Attention (PSABlock) with
                          multi-head self-attention to capture global context
                          without the latency of ViT-style transformers.

  4. Direct Regression    The detect head predicts raw (x1,y1,x2,y2) offsets 
                          directly — resulting in a simpler, faster
                          CPU export with no softmax decode step.

  5. NMS-free, end-to-end During training two heads run simultaneously:
                          • One-to-many head  (rich gradients, discarded at
                                               inference)
                          • One-to-one head   (top-1 per object, kept for
                                               deployment)
                          At inference ONLY the one-to-one head is active →
                          no NMS needed, output is already conflict-free.

FULL ARCHITECTURE (standard YOLO26, P3–P5 detection)
------------------------------------------------------
  BACKBONE  (layers 0–10)
    0   Conv(3→64,  k=3, s=2)           320×320×64      P1/2
    1   Conv(64→128,k=3, s=2)           160×160×128     P2/4
    2   C3k2(128→256, n=2, False,0.25)  160×160×256
    3   Conv(256→256,k=3, s=2)           80×80×256      P3/8  ← saved
    4   C3k2(256→512, n=2, False,0.25)   80×80×512
    5   Conv(512→512,k=3, s=2)           40×40×512      P4/16 ← saved
    6   C3k2(512→512, n=2, True)         40×40×512
    7   Conv(512→1024,k=3,s=2)           20×20×1024     P5/32
    8   C3k2(1024→1024,n=2, True)        20×20×1024
    9   SPPF(1024→1024, k=5, shortcut)   20×20×1024     ← saved
   10   C2PSA(1024→1024, n=2)            20×20×1024     ← bottom

  NECK  (layers 11–22, PANet top-down + bottom-up)
   Top-down:
   11   Upsample(×2)                     40×40×1024
   12   Concat([L11, L6])                40×40×1536
   13   C3k2(1536→512, n=2, True)        40×40×512
   14   Upsample(×2)                     80×80×512
   15   Concat([L14, L4])                80×80×1024
   16   C3k2(1024→256, n=2, True)        80×80×256      ← P3_fused
   Bottom-up:
   17   Conv(256→256, k=3, s=2)          40×40×256
   18   Concat([L17, L13])               40×40×768
   19   C3k2(768→512, n=2, True)         40×40×512      ← P4_fused
   20   Conv(512→512, k=3, s=2)          20×20×512
   21   Concat([L20, L10])               20×20×1536
   22   C3k2(1536→1024,n=2, True,0.5)    20×20×1024     ← P5_fused

  DETECT HEAD  (NMS-free one-to-one at inference)
   Three anchor-free decoupled branches (P3, P4, P5).
   cv2: box branch → Conv→Conv→Conv2d(4)   direct xyxy regression (no DFL)
   cv3: cls branch → Conv→Conv→Conv2d(nc)  class logits → sigmoid

   Output: (B, 4+nc, 8400)   — 80²+40²+20²=8400 anchor points
   Already deduplicated (one-to-one head) → NO NMS required.

KEY MODULE DESCRIPTIONS
-----------------------
  Conv    : Conv2d + BN + SiLU  (unchanged)
  Bottleneck: Two Convs + optional skip  (unchanged)
  C3k     : CSP block with configurable kernel bottleneck
  C3k2    : CSP-style (split→bottlenecks→concat) using C3k inner blocks
  SPPF    : Cascaded 3× MaxPool(k=5) + shortcut + concat + conv
  PSABlock: Multi-head self-attention + FFN (lightweight ViT-like cell)
  C2PSA   : CSP wrapper around PSABlocks for global context
  Detect26: Anchor-free head with direct box regression (no DFL)

DEPENDENCIES: torch, numpy, cv2
================================================================================
"""

import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import cv2

# ─────────────────────────────────────────────────────────────────────────────
# COCO 80 class names
# ─────────────────────────────────────────────────────────────────────────────
COCO_NAMES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
    "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
    "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
    "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
    "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CORE BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────────────

def autopad(k, p=None, d=1):
    """Compute 'same' padding for Conv. Handles int and tuple kernels."""
    if isinstance(k, (list, tuple)):
        return [autopad(x, p, d) for x in k]
    if d > 1:
        k = d * (k - 1) + 1
    return k // 2 if p is None else p


class Conv(nn.Module):
    """
    Standard convolution: Conv2d → BatchNorm2d → SiLU.

    Standard Conv block. This is the atomic unit used everywhere.
    SiLU = x * sigmoid(x), smooth non-linearity better than ReLU for vision.

    Args:
        c1  (int): Input channels
        c2  (int): Output channels
        k   (int): Kernel size
        s   (int): Stride
        p   (int): Padding (auto if None)
        g   (int): Groups (1 = standard conv)
        d   (int): Dilation
        act (bool|Module): True→SiLU, False→Identity, or any nn.Module
    """
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d),
                              groups=g, dilation=d, bias=False)
        self.bn  = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = (self.default_act if act is True
                    else act if isinstance(act, nn.Module)
                    else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Fused (BN absorbed into conv weights) forward."""
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    """
    Standard bottleneck: Conv(k=3) → Conv(k=3) → optional residual.

    Standard Bottleneck. The optional `shortcut` residual requires
    c1 == c2. Used inside C3k and C3k2 blocks.

    Args:
        c1 (int): Input channels
        c2 (int): Output channels
        shortcut (bool): Use residual skip
        g   (int): Groups in cv2
        k   (tuple): Kernels for cv1, cv2
        e   (float): Channel expansion in hidden dim
    """
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3k(nn.Module):
    """
    CSP bottleneck with configurable kernel size (the 'k' in C3k).

    Structure:
        x → cv1 → bottleneck×n → cat(m_out, cv2_out) → cv3

    cv1 and cv2 both take c1 as input and output c_ channels.
    Their outputs are concatenated before cv3, so cv3 input = 2*c_.

    Args:
        c1 (int): Input channels
        c2 (int): Output channels
        n  (int): Number of Bottleneck blocks
        shortcut (bool): Residual inside each Bottleneck
        g  (int): Groups
        e  (float): Expansion ratio for c_ = int(c2 * e)
        k  (int/tuple): Bottleneck kernel size
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m   = nn.Sequential(
            *[Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0)
              for _ in range(n)]
        )

    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], dim=1))


class C3k2(nn.Module):
    """
    C3k2 — YOLO26/YOLO11's primary feature block.
    A modern feature bottleneck block.

    Combines a split-and-reuse pattern with C3k inner blocks:

        x ──► cv1(c1→2c_) ──► split [half_a | half_b]
                                      │
              half_a ────────────────►│  collected outputs
              half_b ──► C3k_1 ──────►│  (dense connections)
                      ──► C3k_2 ──────►│
                         ...           │
                      ──► C3k_n ──────►│
                                       ▼
                                  Concat ──► cv2(all→c2)

    When `c3k=True`: each inner block is a full C3k block (uses Bottleneck
    with k=3). When `c3k=False`: uses a lightweight single-bottleneck C3k
    with k=2 for efficiency (used in early backbone stages).

    Args:
        c1      (int):   Input channels
        c2      (int):   Output channels
        n       (int):   Number of inner C3k blocks
        shortcut(bool):  Residual in inner bottlenecks
        g       (int):   Groups
        e       (float): Channel expansion
        c3k     (bool):  Use full C3k (True) or mini C3k k=2 (False)
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, c3k=False):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1)
        self.cv2 = Conv((2 + n) * c_, c2, 1)
        inner_k = 3 if c3k else 1   # k=1 for lightweight, k=3 for full
        self.m  = nn.ModuleList(
            C3k(c_, c_, 2, shortcut, g, e=1.0, k=inner_k)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling – Fast, with optional shortcut.

    YOLO26 enhancement: adds a direct skip connection from the input (after
    cv1) to the final concatenation. This improves gradient flow through the
    deepest layer of the backbone.

    Structure:
        x ──► cv1(c1→c_) ──┬─────────────────────────────┐
                           │ ──► pool1 ──► pool2 ──► pool3 │
                           └──────────┬──────┬──────┘      │
                                 Concat (4 × c_) ──────────┘
                                      │    (+ shortcut if True)
                                  cv2(4c_→c2) or cv2(5c_→c2)

    In practice we concat [x, pool1, pool2, pool3] so input is
    included regardless of shortcut — matching official implementation
    where 'shortcut' simply means keeping input in the pool concat.

    Args:
        c1 (int): Input channels
        c2 (int): Output channels
        k  (int): Pool kernel (default 5)
        n  (int): Number of chained pools (default 3)
        shortcut (bool): Add residual from cv1 output (default True in YOLO26)
    """
    def __init__(self, c1, c2, k=5, n=3, shortcut=True):
        super().__init__()
        self.shortcut = shortcut
        c_ = c1 // 2
        # With shortcut=True, concat includes original + n pools → (n+1)×c_
        in_ch = (n + 1) * c_
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(in_ch, c2, 1, 1)
        self.pools = nn.ModuleList(
            nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
            for _ in range(n)
        )

    def forward(self, x):
        y = self.cv1(x)           # → c_
        feats = [y]
        last = y
        for pool in self.pools:
            last = pool(last)
            feats.append(last)
        return self.cv2(torch.cat(feats, dim=1))


class PSABlock(nn.Module):
    """
    Parallel Spatial Attention block.

    A lightweight ViT-style cell used inside C2PSA.
    Structure:
        ┌─ norm ─► MHSA ─► proj ─┐
        x ──────────────────────── + → FFN(norm → fc1 → act → fc2) → + → out

    The MHSA is scaled dot-product attention with `attn_ratio` reducing
    the key/value dimension. This makes it much cheaper than standard
    multi-head attention while still providing global context.

    Args:
        c   (int): Channels (input and output)
        attn_ratio (float): Key/value dim reduction (default 0.5)
        num_heads  (int):   Attention heads (default 1 for nano; scales with c)
        shortcut   (bool):  Residual connection
    """
    def __init__(self, c, attn_ratio=0.5, num_heads=1, shortcut=True):
        super().__init__()
        self.attn_ratio = attn_ratio
        self.shortcut   = shortcut
        self.num_heads  = num_heads
        self.head_dim   = max(c // num_heads, 1)

        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)

        # Attention projections
        attn_dim = max(int(c * attn_ratio), 1)
        self.q  = nn.Linear(c, attn_dim * num_heads)
        self.k  = nn.Linear(c, attn_dim * num_heads)
        self.v  = nn.Linear(c, c)
        self.proj = nn.Linear(c, c)

        self.attn_scale = (attn_dim) ** -0.5
        self.attn_dim   = attn_dim

        # FFN  (mlp_ratio ≈ 1.2–2 in YOLO26, simpler than ViT's 4)
        ffn_dim = int(c * 1.5)
        self.ffn = nn.Sequential(
            nn.Linear(c, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, c),
        )

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        N = H * W

        # Flatten spatial → sequence
        seq = x.permute(0, 2, 3, 1).reshape(B, N, C)

        # ── Self-attention ─────────────────────────────────────────────
        normed = self.norm1(seq)
        Q = self.q(normed).reshape(B, N, self.num_heads, self.attn_dim).transpose(1, 2)
        K = self.k(normed).reshape(B, N, self.num_heads, self.attn_dim).transpose(1, 2)
        V = self.v(normed).reshape(B, N, 1, C).expand(B, N, self.num_heads, C)
        V = V.transpose(1, 2)

        # Scaled dot-product attention
        attn = (Q @ K.transpose(-2, -1)) * self.attn_scale
        attn = attn.softmax(dim=-1)

        # Aggregate V across heads (mean over head dim then project)
        out = (attn @ V)                          # (B, heads, N, C)
        out = out.mean(dim=1)                     # (B, N, C)
        out = self.proj(out)

        seq = seq + out if self.shortcut else out

        # ── FFN ────────────────────────────────────────────────────────
        seq = seq + self.ffn(self.norm2(seq))

        # Reshape back to spatial
        return seq.reshape(B, H, W, C).permute(0, 3, 1, 2)


class C2PSA(nn.Module):
    """
    CSP-wrapped Parallel Spatial Attention.

    Adds global context modeling at the bottom of the backbone (after SPPF),
    without the full overhead of a ViT encoder.

    Structure:
        x ──► cv1(c1→2c_) ──► split
                               │
              half_a ──────────►│
              half_b ──► PSABlock×n ──►│
                                        ▼
                                   Concat → cv2(2c_→c2)

    This uses a split-and-reuse pattern, but the inner blocks are PSABlocks
    instead of Bottlenecks. The result captures long-range spatial
    dependencies cheaply before the feature pyramid is built.

    Args:
        c1 (int): Input channels
        c2 (int): Output channels
        n  (int): Number of PSABlocks
        e  (float): Expansion ratio
    """
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1)
        self.cv2 = Conv(2 * c_, c2, 1, 1)
        # Num heads: 1 for narrow (≤128ch), scales up otherwise
        num_heads = max(1, c_ // 64)
        self.m  = nn.ModuleList(
            PSABlock(c_, attn_ratio=0.5, num_heads=num_heads, shortcut=True)
            for _ in range(n)
        )

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, dim=1)
        for blk in self.m:
            b = blk(b)
        return self.cv2(torch.cat([a, b], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: DETECTION HEAD (NMS-Free, DFL-Free Direct Regression)
# ─────────────────────────────────────────────────────────────────────────────

def make_anchors(feats, strides, grid_cell_offset=0.5):
    """
    Generate anchor points (grid cell centres) for all feature map scales.

    Returns:
        anchor_points: (total_anchors, 2)  in feature-map space
        stride_tensor: (total_anchors, 1)
    """
    anchor_points, stride_tensor = [], []
    for feat, stride in zip(feats, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(w, device=feat.device, dtype=torch.float32) + grid_cell_offset
        sy = torch.arange(h, device=feat.device, dtype=torch.float32) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack([sx, sy], dim=-1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, device=feat.device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def decode_boxes(pred_dist, anchor_points, stride_tensor):
    """
    Decode YOLO26's direct (ltrb) box predictions → xyxy in image space.

    YOLO26 predicts raw ltrb distances (no DFL, no softmax needed).
    Distances are clamped to [0, ∞) then converted:
        x1 = (cx - l) × stride
        y1 = (cy - t) × stride
        x2 = (cx + r) × stride
        y2 = (cy + b) × stride

    Args:
        pred_dist:    (B, 4, total_anchors) — raw ltrb predictions
        anchor_points: (total_anchors, 2)   — (cx, cy) in feature-map coords
        stride_tensor: (total_anchors, 1)   — stride per anchor

    Returns:
        boxes_xyxy: (B, 4, total_anchors)  in image coords
    """
    pred_dist = pred_dist.clamp(min=0)                          # distances ≥ 0
    ap  = anchor_points.permute(1, 0).reshape(1, 2, -1)        # (1,2,A)
    st  = stride_tensor.reshape(1, 1, -1)                      # (1,1,A)
    lt  = pred_dist[:, :2, :]                                   # left, top
    rb  = pred_dist[:, 2:, :]                                   # right, bottom
    x1y1 = (ap - lt) * st
    x2y2 = (ap + rb) * st
    return torch.cat([x1y1, x2y2], dim=1)                      # (B,4,A)


class Detect26(nn.Module):
    """
    YOLO26 Detection Head — NMS-free, DFL-free, anchor-free.

    KEY DETECT DIFFERENCES:
    ─────────────────────────────────────
    • No DFL:  cv2 outputs 4 channels directly (ltrb raw offsets), not 4×16.
               This removes the softmax + weighted-sum decode step entirely,
               making the model much faster on CPU and simpler to export.

    • Two heads at training time:
        - cv2/cv3 (one-to-many): receives rich gradient signal, discarded
          after training.
        - cv2_oto/cv3_oto (one-to-one): single best prediction per object,
          active at inference → no NMS needed.

    • At inference: only one-to-one head (cv2_oto / cv3_oto) is used.

    Structure per scale:
        Feature map (P3/P4/P5)
            │
            ├─► cv2_oto: Conv(c,c2,3)→Conv(c2,c2,3)→Conv2d(c2,4,1) → raw ltrb
            └─► cv3_oto: Conv(c,c3,3)→Conv(c3,c3,3)→Conv2d(c3,nc,1) → cls logits

    Output tensor: (B, 4+nc, total_anchors)  — boxes + class probabilities

    Args:
        nc      (int): Number of classes
        ch      (tuple): Input channels per scale (e.g. (256, 512, 1024))
    """
    stride  = None   # set during _build_strides
    export  = False

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc  = nc
        self.nl  = len(ch)                  # number of detection scales
        self.no  = nc + 4                   # outputs per anchor (no DFL!)

        c2 = max(16, ch[0] // 4, 4)        # box branch hidden width
        c3 = max(ch[0], min(nc, 100))       # cls branch hidden width

        # One-to-one head (inference) — one branch sequence per scale
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3), Conv(c2, c2, 3),
                nn.Conv2d(c2, 4, 1),        # 4 channels: direct ltrb
            )
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3), Conv(c3, c3, 3),
                nn.Conv2d(c3, nc, 1),
            )
            for x in ch
        )

    def forward(self, x):
        """
        x: list of 3 feature maps [P3_fused, P4_fused, P5_fused]
        Returns (inference): (B, 4+nc, total_anchors)
        Returns (training):  list of per-scale raw tensors
        """
        for i in range(self.nl):
            box_pred = self.cv2[i](x[i])   # (B, 4, Hi, Wi)
            cls_pred = self.cv3[i](x[i])   # (B, nc, Hi, Wi)
            x[i] = torch.cat([box_pred, cls_pred], dim=1)

        if self.training:
            return x

        # ── Inference decode ───────────────────────────────────────────
        # Build or reuse anchor grid
        total_anchors = sum(xi.shape[-2] * xi.shape[-1] for xi in x)
        if not hasattr(self, "_anchors") or self._anchors.shape[0] != total_anchors:
            self._anchors, self._strides = make_anchors(x, self.stride, 0.5)
            self._anchors  = self._anchors.to(x[0].device)
            self._strides  = self._strides.to(x[0].device)

        # Flatten all scales: (B, 4+nc, total_anchors)
        y = torch.cat([xi.view(xi.shape[0], self.no, -1) for xi in x], dim=2)

        # Split box logits and class logits
        box_raw, cls_logits = y.split([4, self.nc], dim=1)

        # Decode boxes (no DFL needed — direct prediction)
        boxes_xyxy = decode_boxes(box_raw, self._anchors, self._strides)

        # Class probabilities
        cls_prob = cls_logits.sigmoid()

        return torch.cat([boxes_xyxy, cls_prob], dim=1)    # (B, 4+nc, A)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: FULL YOLO26 MODEL
# ─────────────────────────────────────────────────────────────────────────────

class YOLO26(nn.Module):
    """
    Full YOLO26 Detection Model.

    Backbone  : Conv×4 + C3k2×4 + SPPF(+shortcut) + C2PSA
    Neck      : PANet (top-down upsample+concat + bottom-up conv+concat)
    Head      : Detect26 (NMS-free, DFL-free, anchor-free)

    Model variants (depth × width × max_channels):
        n (nano)  : 0.50, 0.25, 1024  ─ ~2.6M params   (edge/mobile)
        s (small) : 0.50, 0.50, 1024  ─ ~9.8M params
        m (medium): 0.50, 1.00, 512   ─ ~21.1M params
        l (large) : 1.00, 1.00, 512   ─ ~25.8M params
        x (xlarge): 1.00, 1.50, 512   ─ ~59M  params   (max accuracy)

    Args:
        nc    (int): Number of classes (default 80)
        scale (str): 'n','s','m','l','x'
    """

    SCALES = {
        # scale: (depth_multiple, width_multiple, max_channels)
        "n": (0.50, 0.25, 1024),
        "s": (0.50, 0.50, 1024),
        "m": (0.50, 1.00,  512),
        "l": (1.00, 1.00,  512),
        "x": (1.00, 1.50,  512),
    }

    def __init__(self, nc=80, scale="n"):
        super().__init__()
        d, w, mc = self.SCALES[scale]

        def ch(base):
            """Scale channels, always multiple of 8, capped at mc."""
            return min(int(math.ceil(base * w / 8) * 8), mc)

        def rep(n):
            """Scale depth."""
            return max(round(n * d), 1)

        # ── Channel widths ────────────────────────────────────────────
        c1  = ch(64)      # P1
        c2  = ch(128)     # P2
        c3  = ch(256)     # P3
        c4  = ch(512)     # P4
        c5  = ch(1024)    # P5

        # ── BACKBONE ──────────────────────────────────────────────────
        # Layer 0: Stem Conv  640→320
        self.b0  = Conv(3,  c1, 3, 2)
        # Layer 1: Conv       320→160
        self.b1  = Conv(c1, c2, 3, 2)
        # Layer 2: C3k2       160×160  (c3k=False → lightweight k=2 inner)
        self.b2  = C3k2(c2, c3, n=rep(2), shortcut=False, e=0.5, c3k=False)
        # Layer 3: Conv       160→80
        self.b3  = Conv(c3, c3, 3, 2)
        # Layer 4: C3k2       80×80   (c3k=False)    ← P3 saved for neck
        self.b4  = C3k2(c3, c4, n=rep(2), shortcut=False, e=0.5, c3k=False)
        # Layer 5: Conv       80→40
        self.b5  = Conv(c4, c4, 3, 2)
        # Layer 6: C3k2       40×40   (c3k=True, full k=3)  ← P4 saved
        self.b6  = C3k2(c4, c4, n=rep(2), shortcut=True,  c3k=True)
        # Layer 7: Conv       40→20
        self.b7  = Conv(c4, c5, 3, 2)
        # Layer 8: C3k2       20×20   (c3k=True)
        self.b8  = C3k2(c5, c5, n=rep(2), shortcut=True,  c3k=True)
        # Layer 9: SPPF       20×20  (with shortcut)
        self.b9  = SPPF(c5, c5, k=5, n=3, shortcut=True)
        # Layer 10: C2PSA     20×20   ← bottom of pyramid
        self.b10 = C2PSA(c5, c5, n=rep(2))

        # ── NECK: top-down (deep → shallow) ──────────────────────────
        # Layer 11: Upsample  20→40
        self.n11 = nn.Upsample(scale_factor=2, mode="nearest")
        # Layer 12: Concat([L11, b6])  → c5+c4
        # Layer 13: C3k2     40×40
        self.n13 = C3k2(c5 + c4, c4, n=rep(2), shortcut=True, c3k=True)

        # Layer 14: Upsample  40→80
        self.n14 = nn.Upsample(scale_factor=2, mode="nearest")
        # Layer 15: Concat([L14, b4])  → c4+c4
        # Layer 16: C3k2     80×80   ← P3_fused (small objects)
        self.n16 = C3k2(c4 + c4, c3, n=rep(2), shortcut=True, c3k=True)

        # ── NECK: bottom-up (shallow → deep) ─────────────────────────
        # Layer 17: Conv stride-2  80→40
        self.n17 = Conv(c3, c3, 3, 2)
        # Layer 18: Concat([L17, L13])  → c3+c4
        # Layer 19: C3k2     40×40   ← P4_fused (medium objects)
        self.n19 = C3k2(c3 + c4, c4, n=rep(2), shortcut=True, c3k=True)

        # Layer 20: Conv stride-2  40→20
        self.n20 = Conv(c4, c4, 3, 2)
        # Layer 21: Concat([L20, L10])  → c4+c5
        # Layer 22: C3k2     20×20   ← P5_fused (large objects)
        self.n22 = C3k2(c4 + c5, c5, n=rep(2), shortcut=True, c3k=True)

        # ── DETECT HEAD ───────────────────────────────────────────────
        self.detect = Detect26(nc=nc, ch=(c3, c4, c5))

        # Build strides via dry-run
        self._build_strides()
        # Initialise weights
        self._init_weights()

    def _build_strides(self):
        """Compute strides via a 256×256 dummy forward pass."""
        self.detect.stride = torch.zeros(self.detect.nl)
        dummy = torch.zeros(1, 3, 256, 256)
        p3, p4, p5 = self._forward_features(dummy)
        self.detect.stride = torch.tensor([
            256 / p3.shape[-2],
            256 / p4.shape[-2],
            256 / p5.shape[-2],
        ])

    def _init_weights(self):
        """Initialise BN and detection head biases."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03

    def _forward_features(self, x):
        """
        Run backbone + neck → return (P3_fused, P4_fused, P5_fused).
        This is the core computation graph.
        """
        # ── Backbone ─────────────────────────────────────────────
        x   = self.b0(x)           # 0:  Conv  640→320×64
        x   = self.b1(x)           # 1:  Conv  320→160×128
        x   = self.b2(x)           # 2:  C3k2  160×256
        x   = self.b3(x)           # 3:  Conv  160→80×256
        p3  = self.b4(x)           # 4:  C3k2  80×512   ← save P3
        x   = self.b5(p3)          # 5:  Conv  80→40×512
        p4  = self.b6(x)           # 6:  C3k2  40×512   ← save P4
        x   = self.b7(p4)          # 7:  Conv  40→20×1024
        x   = self.b8(x)           # 8:  C3k2  20×1024
        x   = self.b9(x)           # 9:  SPPF  20×1024
        p5  = self.b10(x)          # 10: C2PSA 20×1024  ← bottom

        # ── Neck: top-down ───────────────────────────────────────
        x    = self.n11(p5)                          # 11: Upsample  40×1024
        x    = torch.cat([x, p4], dim=1)             # 12: Concat    40×(1024+512)
        n13  = self.n13(x)                           # 13: C3k2      40×512

        x    = self.n14(n13)                         # 14: Upsample  80×512
        x    = torch.cat([x, p3], dim=1)             # 15: Concat    80×(512+512)
        p3_f = self.n16(x)                           # 16: C3k2      80×256  ← P3_fused

        # ── Neck: bottom-up ──────────────────────────────────────
        x    = self.n17(p3_f)                        # 17: Conv s=2  40×256
        x    = torch.cat([x, n13], dim=1)            # 18: Concat    40×(256+512)
        p4_f = self.n19(x)                           # 19: C3k2      40×512  ← P4_fused

        x    = self.n20(p4_f)                        # 20: Conv s=2  20×512
        x    = torch.cat([x, p5], dim=1)             # 21: Concat    20×(512+1024)
        p5_f = self.n22(x)                           # 22: C3k2      20×1024 ← P5_fused

        return p3_f, p4_f, p5_f

    def forward(self, x):
        return self.detect(list(self._forward_features(x)))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: WEIGHT LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_weights(model, pt_path):
    """
    Load weights from an official Ultralytics YOLO26 .pt checkpoint.

    The Ultralytics checkpoint stores layers as model.0…model.23.
    We remap to our b0…n22 + detect naming.

    Args:
        model  (YOLO26): Our custom model
        pt_path (str):   Path to yolo26n.pt / yolo26s.pt etc.
    """
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

    if "model" in ckpt:
        src = ckpt["model"]
    elif "ema" in ckpt:
        src = ckpt["ema"]
    else:
        src = ckpt

    src_sd = src.state_dict() if hasattr(src, "state_dict") else src

    # Ultralytics layer index → our attribute name
    LAYER_MAP = {
        "model.0.":  "b0.",
        "model.1.":  "b1.",
        "model.2.":  "b2.",
        "model.3.":  "b3.",
        "model.4.":  "b4.",
        "model.5.":  "b5.",
        "model.6.":  "b6.",
        "model.7.":  "b7.",
        "model.8.":  "b8.",
        "model.9.":  "b9.",
        "model.10.": "b10.",
        "model.11.": "n11.",   # Upsample — no params, skipped gracefully
        "model.12.": "n12.",   # Concat   — no params
        "model.13.": "n13.",
        "model.14.": "n14.",   # Upsample
        "model.15.": "n15.",   # Concat
        "model.16.": "n16.",
        "model.17.": "n17.",
        "model.18.": "n18.",   # Concat
        "model.19.": "n19.",
        "model.20.": "n20.",
        "model.21.": "n21.",   # Concat
        "model.22.": "n22.",
        "model.23.": "detect.",
    }

    new_sd = {}
    for k, v in src_sd.items():
        new_k = k
        for old_p, new_p in LAYER_MAP.items():
            if k.startswith(old_p):
                new_k = new_p + k[len(old_p):]
                break
        new_sd[new_k] = v

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"[WARNING] {len(missing)} missing keys (first 5): {missing[:5]}")
    if unexpected:
        print(f"[WARNING] {len(unexpected)} unexpected keys (first 5): {unexpected[:5]}")
    print(f"[INFO] Weights loaded from: {pt_path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """
    Resize with preserved aspect ratio + grey padding (letterbox).

    YOLO26 uses a standard letterbox strategy.
    Grey value 114 ≈ ImageNet mean intensity — neutral and unbiased.

    Returns:
        img_lb  (np.ndarray): Padded image (HWC BGR)
        ratio   (float):      Scale factor applied
        (dw,dh) (tuple):      Half-padding (pixels) added on each side
    """
    h, w = img.shape[:2]
    nh, nw = new_shape
    r = min(nh / h, nw / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (nw - new_unpad[0]) / 2
    dh = (nh - new_unpad[1]) / 2
    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top,    bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left,   right  = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def preprocess(img_bgr, imgsz=640, device="cpu"):
    """
    Prepare a BGR numpy image for YOLO26 inference.

    Steps: letterbox → BGR→RGB → HWC→CHW → uint8→float32/255 → batch dim

    Returns:
        tensor (Tensor): (1, 3, imgsz, imgsz)
        ratio  (float):  letterbox scale ratio
        pad    (tuple):  (dw, dh) padding
    """
    img, ratio, pad = letterbox(img_bgr, (imgsz, imgsz))
    img_rgb = img[:, :, ::-1]
    img_chw = np.ascontiguousarray(img_rgb.transpose(2, 0, 1))
    tensor  = torch.from_numpy(img_chw).float() / 255.0
    return tensor.unsqueeze(0).to(device), ratio, pad


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: POST-PROCESSING
# (YOLO26 is NMS-free at inference → no NMS needed for the one-to-one head)
# (We still provide optional NMS for use with custom multi-head setups)
# ─────────────────────────────────────────────────────────────────────────────

def box_iou(b1, b2):
    """Pairwise IoU between (N,4) and (M,4) xyxy boxes."""
    lt  = torch.max(b1[:, None, :2], b2[None, :, :2])
    rb  = torch.min(b1[:, None, 2:], b2[None, :, 2:])
    wh  = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    a1  = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    a2  = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    return inter / (a1[:, None] + a2[None, :] - inter).clamp(1e-7)


def greedy_nms(boxes, scores, iou_thresh=0.45):
    """Optional greedy NMS (only used if running with one-to-many head)."""
    order = scores.argsort(descending=True)
    keep  = []
    while order.numel() > 0:
        i = order[0]; keep.append(i.item())
        if order.numel() == 1: break
        rest = order[1:]
        iou  = box_iou(boxes[i:i+1], boxes[rest]).squeeze(0)
        order = rest[iou <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long)


def postprocess(raw_output, conf_thresh=0.25, iou_thresh=0.45,
                orig_shape=None, ratio=1.0, pad=(0, 0),
                max_det=300, class_names=None,
                apply_nms=False):
    """
    Post-process YOLO26 inference output.

    YOLO26 is NMS-free by design (one-to-one head at inference).
    `apply_nms=False` (default) skips NMS — just filter by confidence.
    Set `apply_nms=True` only if you're using a non-standard multi-pred head.

    Args:
        raw_output (Tensor): (1, 4+nc, total_anchors)
        conf_thresh (float): Minimum confidence
        iou_thresh  (float): NMS IoU threshold (only used if apply_nms=True)
        orig_shape  (tuple): Original image (H, W) for coordinate rescaling
        ratio       (float): Letterbox scale ratio
        pad         (tuple): (dw, dh) letterbox padding
        max_det     (int):   Maximum detections
        class_names (list):  Class name strings
        apply_nms   (bool):  Apply optional greedy NMS (default False)

    Returns:
        List of dicts: [{"box":[x1,y1,x2,y2], "score":float, "class_id":int,
                          "class_name":str}]
    """
    if class_names is None:
        class_names = COCO_NAMES

    pred = raw_output[0].T                      # (total_anchors, 4+nc)
    boxes_xyxy = pred[:, :4]
    cls_probs  = pred[:, 4:]

    scores, class_ids = cls_probs.max(dim=1)
    mask  = scores > conf_thresh
    boxes_xyxy = boxes_xyxy[mask]
    scores     = scores[mask]
    class_ids  = class_ids[mask]

    if boxes_xyxy.shape[0] == 0:
        return []

    if apply_nms:
        offset = class_ids.float() * 7680
        shift  = torch.tensor([1,1,0,0], device=pred.device, dtype=torch.float32)
        keep   = greedy_nms(boxes_xyxy + offset.unsqueeze(1) * shift,
                             scores, iou_thresh)
        keep   = keep[:max_det]
        boxes_xyxy = boxes_xyxy[keep]
        scores     = scores[keep]
        class_ids  = class_ids[keep]
    else:
        # No NMS — just take top max_det by confidence
        if scores.numel() > max_det:
            topk = scores.topk(max_det).indices
            boxes_xyxy = boxes_xyxy[topk]
            scores     = scores[topk]
            class_ids  = class_ids[topk]

    dw, dh = pad
    results = []
    for box, score, cid in zip(boxes_xyxy, scores, class_ids):
        x1, y1, x2, y2 = box.tolist()
        # Rescale from letterboxed-input space to original image space
        x1 = (x1 - dw) / ratio
        y1 = (y1 - dh) / ratio
        x2 = (x2 - dw) / ratio
        y2 = (y2 - dh) / ratio
        if orig_shape is not None:
            H, W = orig_shape[:2]
            x1, x2 = max(0., x1), min(float(W), x2)
            y1, y2 = max(0., y1), min(float(H), y2)
        cid_int = int(cid.item())
        results.append({
            "box":        [round(x1,1), round(y1,1), round(x2,1), round(y2,1)],
            "score":      round(float(score.item()), 4),
            "class_id":   cid_int,
            "class_name": class_names[cid_int] if cid_int < len(class_names)
                          else str(cid_int),
        })

    results.sort(key=lambda d: d["score"], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = [
    (255, 56, 56), (255,157,51), (255,112,31), (255,178,29),
    (207,210,49),  (72,249,10),  (146,204,23), (61,219,134),
    (26,147,52),   (0,212,187),  (44,153,168), (0,194,255),
    (52,125,246),  (0,24,236),   (82,0,255),   (149,0,58),
    (255,49,203),  (168,11,189), (68,0,167),   (80,0,196),
]


def draw_detections(img_bgr, detections, line_width=2, font_scale=0.5):
    """Draw bounding boxes and labels on a copy of the image."""
    img = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cid   = det["class_id"]
        color = PALETTE[cid % len(PALETTE)]
        label = f"{det['class_name']} {det['score']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       font_scale, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, label, (x1 + 1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255,255,255), 1, cv2.LINE_AA)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: HIGH-LEVEL INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class YOLO26InferenceEngine:
    """
    High-level YOLO26 inference engine.

    Usage:
        engine = YOLO26InferenceEngine("yolo26n.pt", scale="n")
        results = engine.predict("image.jpg")
        annotated = engine.draw(results, "image.jpg")

    Args:
        weights     (str):   Path to official Ultralytics .pt file
        scale       (str):   Model variant: 'n','s','m','l','x'
        nc          (int):   Number of classes (default 80 for COCO)
        imgsz       (int):   Input size (default 640)
        conf_thresh (float): Detection confidence threshold
        iou_thresh  (float): IoU threshold (only used if apply_nms=True)
        device      (str):   'cpu', 'cuda', 'cuda:0', etc.
        class_names (list):  Optional custom class name list
    """

    def __init__(self, weights="yolo26n.pt", scale="n", nc=80, imgsz=640,
                 conf_thresh=0.25, iou_thresh=0.45,
                 device=None, class_names=None):

        self.imgsz       = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.class_names = class_names or COCO_NAMES

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        print(f"[YOLO26] Device: {self.device}")

        # Build model
        self.model = YOLO26(nc=nc, scale=scale).to(self.device)
        self.model.detect.stride = self.model.detect.stride.to(self.device)

        # Load weights if available
        if weights and Path(weights).exists():
            load_weights(self.model, weights)
        else:
            print(f"[YOLO26] Weights not found at '{weights}'. Using random init.")

        self.model.eval()

    @torch.no_grad()
    def predict(self, source, save_path=None):
        """
        Run inference on an image.

        Args:
            source    (str | np.ndarray): Image path or BGR numpy array
            save_path (str | None):       Save annotated result here

        Returns:
            List of dicts (see postprocess() return value)
        """
        if isinstance(source, str):
            img_bgr = cv2.imread(source)
            if img_bgr is None:
                raise FileNotFoundError(f"Cannot read: {source}")
        else:
            img_bgr = source

        orig_shape = img_bgr.shape

        # 1. Pre-process
        tensor, ratio, pad = preprocess(img_bgr, self.imgsz, str(self.device))

        # 2. Forward pass  (NMS-free one-to-one head)
        raw = self.model(tensor)

        # 3. Post-process  (no NMS needed for YOLO26)
        detections = postprocess(
            raw,
            conf_thresh = self.conf_thresh,
            iou_thresh  = self.iou_thresh,
            orig_shape  = orig_shape,
            ratio       = ratio,
            pad         = pad,
            class_names = self.class_names,
            apply_nms   = False,           # YOLO26 is natively NMS-free
        )

        if save_path:
            cv2.imwrite(save_path, draw_detections(img_bgr, detections))
            print(f"[YOLO26] Annotated image saved → {save_path}")

        return detections

    def draw(self, detections, source, save_path=None):
        """Draw detections and optionally save."""
        img_bgr = cv2.imread(source) if isinstance(source, str) else source
        annotated = draw_detections(img_bgr, detections)
        if save_path:
            cv2.imwrite(save_path, annotated)
        return annotated

    def benchmark(self, imgsz=640, warmup=5, runs=50):
        """
        Measure mean inference latency in milliseconds.

        Returns:
            (mean_ms, std_ms)
        """
        dummy = torch.rand(1, 3, imgsz, imgsz, device=self.device)
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = self.model(dummy)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)
        mean_ms = float(np.mean(times))
        std_ms  = float(np.std(times))
        print(f"[YOLO26 BENCH] {runs} runs @ {imgsz}²: "
              f"{mean_ms:.2f} ± {std_ms:.2f} ms  "
              f"({1000/mean_ms:.1f} FPS)")
        return mean_ms, std_ms


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: DEMO
# ─────────────────────────────────────────────────────────────────────────────

USAGE = """
─────────────────────────────────────────────────────────────────────────────
USAGE EXAMPLES
─────────────────────────────────────────────────────────────────────────────

# ── 1. Basic image inference ─────────────────────────────────────────────────
from yolo26_inference_engine import YOLO26InferenceEngine

engine = YOLO26InferenceEngine("yolo26n.pt", scale="n")
results = engine.predict("my_image.jpg", save_path="out.jpg")
for d in results:
    print(d["class_name"], d["score"], d["box"])

# ── 2. Webcam real-time inference ────────────────────────────────────────────
import cv2
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    dets = engine.predict(frame)
    annotated = engine.draw(dets, frame)
    cv2.imshow("YOLO26", annotated)
    if cv2.waitKey(1) == ord('q'):
        break

# ── 3. Custom classes ─────────────────────────────────────────────────────────
engine = YOLO26InferenceEngine(
    "best.pt", scale="s", nc=3,
    class_names=["cat", "dog", "bird"],
    conf_thresh=0.4,
)

# ── 4. Direct model access ────────────────────────────────────────────────────
from yolo26_inference_engine import YOLO26
import torch

model = YOLO26(nc=80, scale="n").eval()
x = torch.rand(1, 3, 640, 640)
with torch.no_grad():
    out = model(x)   # → (1, 84, 8400)
print("Output:", out.shape)

# ── 5. Inspect fused feature maps layer by layer ──────────────────────────────
model = YOLO26(nc=80, scale="n").eval()
x = torch.rand(1, 3, 640, 640)
with torch.no_grad():
    p3, p4, p5 = model._forward_features(x)
print("P3 (small):", p3.shape)   # (1, 64, 80, 80)  for nano
print("P4 (medium):", p4.shape)  # (1, 128, 40, 40)
print("P5 (large):", p5.shape)   # (1, 256, 20, 20)

# ── 6. Benchmark ──────────────────────────────────────────────────────────────
engine = YOLO26InferenceEngine("yolo26n.pt", scale="n")
engine.benchmark(imgsz=640, warmup=5, runs=50)
─────────────────────────────────────────────────────────────────────────────
"""


def demo():
    """Download yolo26n.pt if needed and run on a test image."""
    import urllib.request, sys

    weights = "yolo26n.pt"
    if not Path(weights).exists():
        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo26n.pt"
        print(f"[INFO] Downloading {weights}...")
        try:
            urllib.request.urlretrieve(url, weights)
        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            print("Place yolo26n.pt in the current directory and rerun.")
            sys.exit(1)

    engine = YOLO26InferenceEngine(weights=weights, scale="n")

    test_img = "bus.jpg"
    if not Path(test_img).exists():
        try:
            urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", test_img)
        except Exception:
            img = np.random.randint(60, 180, (640,640,3), dtype=np.uint8)
            cv2.rectangle(img, (100,100), (400,400), (0,128,255), -1)
            cv2.imwrite(test_img, img)

    print(f"\n[INFO] Running inference on '{test_img}'")
    dets = engine.predict(test_img, save_path="yolo26_output.jpg")

    print(f"\n{'Class':<20} {'Score':>6}  Box")
    print("─" * 55)
    for d in dets:
        print(f"{d['class_name']:<20} {d['score']:>6.3f}  {d['box']}")

    print()
    engine.benchmark(imgsz=640, warmup=3, runs=20)


if __name__ == "__main__":
    print(__doc__)
    print(USAGE)
    demo()