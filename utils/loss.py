import torch.nn as nn
import torch.nn.functional as F
import torch


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=0, size_average=True, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()


# ──────────────────── Ablation losses ────────────────────

class BoundaryWeightedCE(nn.Module):
    """Ablation B: boundary-weighted CE without boundary head.

    Uses GT labels to generate boundary map, then upweights CE loss
    on boundary pixels.  No auxiliary branch needed — works with any model.
    """

    def __init__(self, num_classes, ignore_index=255, boundary_weight=3.0,
                 class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.boundary_weight = boundary_weight
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, inputs, targets):
        boundary_gt = generate_boundary_gt(targets, self.num_classes,
                                           self.ignore_index)
        weight_map = torch.ones_like(targets, dtype=torch.float32)
        weight_map[boundary_gt.squeeze(1) > 0.5] = self.boundary_weight
        weight_map[targets == self.ignore_index] = 0.0

        ce = F.cross_entropy(inputs, targets, weight=self.class_weights,
                             ignore_index=self.ignore_index, reduction='none')
        loss = (ce * weight_map).sum() / (weight_map.sum() + 1e-6)
        return loss


# ──────────────────── BSENet losses ────────────────────

# Sobel kernels for boundary detection
_SOBEL_X = torch.tensor([[-1, 0, 1],
                          [-2, 0, 2],
                          [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1, -2, -1],
                          [ 0,  0,  0],
                          [ 1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)


def generate_boundary_gt(mask, num_classes, ignore_index=255):
    """Generate boundary ground truth from a label mask using per-class Sobel edge detection.

    Per-class binarize -> detect edges -> union.

    Args:
        mask: (B, H, W) long tensor of class labels.
        num_classes: number of valid classes (excluding ignore).
        ignore_index: label value to ignore.

    Returns:
        boundary: (B, 1, H, W) float tensor, 1.0 = boundary pixel, 0.0 = non-boundary.
    """
    device = mask.device
    B, H, W = mask.shape
    sobel_x = _SOBEL_X.to(device)
    sobel_y = _SOBEL_Y.to(device)

    boundary = torch.zeros(B, 1, H, W, dtype=torch.float32, device=device)
    for c in range(num_classes):
        binary = (mask == c).float().unsqueeze(1)  # (B, 1, H, W)
        gx = F.conv2d(binary, sobel_x, padding=1)
        gy = F.conv2d(binary, sobel_y, padding=1)
        edge = ((gx.abs() + gy.abs()) > 0).float()
        boundary = torch.clamp(boundary + edge, max=1.0)
    return boundary


def soft_dice_loss(pred, target, weight_mask):
    """Compute soft Dice loss with a continuous weight mask.

    Args:
        pred: (B, 1, H, W) predicted probabilities (after sigmoid).
        target: (B, 1, H, W) binary ground truth.
        weight_mask: (B, 1, H, W) float tensor of per-pixel weights in [0, 1].
            Pixels with weight 0 are excluded. Accepts both bool and float.

    Returns:
        Scalar Dice loss.
    """
    if weight_mask.dim() == 3:
        weight_mask = weight_mask.unsqueeze(1)
    weight_mask = weight_mask.float()
    pred = pred * weight_mask
    target = target * weight_mask
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return 1.0 - dice


class BSELoss(nn.Module):
    """Boundary-guided compound loss for BSENet.

    L_total = L_seg + lambda_b * L_boundary

    L_seg: Boundary-weighted cross-entropy with optional class weights.
    L_boundary: Dice + BCE on boundary prediction (1/4 resolution).
    """

    def __init__(self, num_classes, ignore_index=255,
                 lambda_b=0.5, boundary_weight=3.0, class_weights=None):
        super(BSELoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.lambda_b = lambda_b
        self.boundary_weight = boundary_weight
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, seg_output, boundary_logit, target):
        """
        Args:
            seg_output: (B, C, H, W) segmentation logits at full resolution.
            boundary_logit: (B, 1, H_q, W_q) raw boundary logit at 1/4 resolution.
            target: (B, H, W) ground truth labels at full resolution.

        Returns:
            (total_loss, stats_dict) where stats_dict contains monitoring metrics.
        """
        bh, bw = boundary_logit.shape[-2:]
        stats = {}

        # Boundary GT at 1/4 resolution
        mask_quarter = F.interpolate(
            target.unsqueeze(1).float(), size=(bh, bw), mode='nearest'
        ).squeeze(1).long()
        boundary_gt = generate_boundary_gt(
            mask_quarter, self.num_classes, self.ignore_index)
        bnd_for_weight = F.interpolate(
            boundary_gt, size=target.shape[-2:], mode='nearest')

        # L_seg: boundary-weighted cross-entropy
        weight_map = torch.ones_like(target, dtype=torch.float32)
        weight_map[bnd_for_weight.squeeze(1) > 0.5] = self.boundary_weight
        weight_map[target == self.ignore_index] = 0.0

        ce_loss = F.cross_entropy(
            seg_output, target, weight=self.class_weights,
            ignore_index=self.ignore_index, reduction='none')
        L_seg = (ce_loss * weight_map).sum() / (weight_map.sum() + 1e-6)

        # L_boundary: Dice + BCE at 1/4 resolution
        valid_float = (mask_quarter != self.ignore_index).unsqueeze(1).float()

        bce = F.binary_cross_entropy_with_logits(
            boundary_logit, boundary_gt, reduction='none')
        L_bce = (bce * valid_float).sum() / (valid_float.sum() + 1e-6)

        boundary_prob = torch.sigmoid(boundary_logit)
        L_dice = soft_dice_loss(boundary_prob, boundary_gt, valid_float)

        L_boundary = L_bce + L_dice

        stats['L_seg'] = L_seg.item()
        stats['L_boundary'] = L_boundary.item()

        total_loss = L_seg + self.lambda_b * L_boundary
        return total_loss, stats


class BSELossV2(nn.Module):
    """BSENet v2 loss: L_coarse + lambda_b * L_boundary + lambda_r * L_refine + lambda_g * L_gate_reg

    L_refine uses soft uncertainty weighting on all valid pixels.
    """

    def __init__(self, num_classes, ignore_index=255,
                 lambda_b=0.5, lambda_r=1.0, lambda_g=0.1,
                 boundary_weight=3.0, class_weights=None,
                 refine_uncertainty_threshold=0.3):
        super(BSELossV2, self).__init__()
        self.base_loss = BSELoss(
            num_classes, ignore_index, lambda_b, boundary_weight, class_weights)
        self.lambda_r = lambda_r
        self.lambda_g = lambda_g
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.refine_uncertainty_threshold = refine_uncertainty_threshold

    def forward(self, refined_logits, boundary_logit, gate_prob, coarse_logits, target):
        """
        Args:
            refined_logits: (B, C, H, W) refined segmentation logits.
            boundary_logit: (B, 1, H_q, W_q) boundary logit at 1/4 resolution.
            gate_prob: (B, 1, H_q, W_q) gate activation at 1/4 resolution.
            coarse_logits: (B, C, H, W) coarse segmentation logits.
            target: (B, H, W) ground truth labels.

        Returns:
            (total_loss, stats_dict)
        """
        # L_coarse + lambda_b * L_boundary (using coarse logits)
        L_base, base_stats = self.base_loss(coarse_logits, boundary_logit, target)

        # L_refine: soft uncertainty-weighted CE on all valid pixels
        with torch.no_grad():
            p = F.softmax(coarse_logits.detach(), dim=1)
            sorted_p, _ = p.sort(dim=1, descending=True)
            pixel_margin = sorted_p[:, 0] - sorted_p[:, 1]  # (B, H, W)
            valid = (target != self.ignore_index)
            # weight: 1 for maximally uncertain, 0 for perfectly confident
            refine_weight = (1.0 - pixel_margin) * valid.float()  # (B, H, W)

        ce_refine = F.cross_entropy(
            refined_logits, target,
            ignore_index=self.ignore_index, reduction='none')
        L_refine = (ce_refine * refine_weight).sum() / (refine_weight.sum() + 1e-6)

        # L_gate_reg: soft sparsity — easy pixels penalize gate more
        bh, bw = gate_prob.shape[-2:]
        mask_q = F.interpolate(
            target.unsqueeze(1).float(), size=(bh, bw), mode='nearest'
        ).squeeze(1).long()
        valid_q = (mask_q != self.ignore_index).float()
        margin_q = F.interpolate(
            pixel_margin.unsqueeze(1), size=(bh, bw),
            mode='bilinear', align_corners=False).squeeze(1)
        # high margin (easy) -> strong penalty; low margin (hard) -> weak penalty
        gate_weight = margin_q * valid_q
        L_gate = (gate_prob.squeeze(1) * gate_weight).sum() / (gate_weight.sum() + 1e-6)

        total_loss = L_base + self.lambda_r * L_refine + self.lambda_g * L_gate

        # Stats
        stats = dict(base_stats)
        stats['L_refine'] = L_refine.item()
        stats['L_gate'] = L_gate.item()
        with torch.no_grad():
            stats['refine_weight_mean'] = refine_weight.sum().item() / max(valid.float().sum().item(), 1)
            gate_valid = gate_prob.squeeze(1) * valid_q
            stats['gate_mean'] = gate_valid.sum().item() / max(valid_q.sum().item(), 1)
            stats['gate_active_ratio'] = ((gate_prob.squeeze(1) > 0.5) * valid_q).sum().item() / max(valid_q.sum().item(), 1)

        return total_loss, stats
