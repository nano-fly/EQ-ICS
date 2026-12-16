import math
import torch
import torch.nn as nn

import torch.nn.functional as F

from utils.data import build_transform, downsample_mask, load_image, load_mask


class EQICS(nn.Module):
    """Frozen DINOv3 features with the complete RefDC/RefAP/TarFR pipeline."""

    head_top_k, head_fallback_mse = 2, 1.0
    spatial_block_size = 8

    def __init__(self, encoder, device="cuda", *, image_size=1024,
                 alpha=0.30, temperature=0.05, threshold=0.70, svd_components=500):
        super().__init__()
        if not isinstance(image_size, int) or image_size <= 0 or image_size % encoder.patch_size:
            raise ValueError("Image size must be a positive multiple of the encoder patch size.")
        if not all(math.isfinite(value) for value in (alpha, temperature, threshold)) or not (
                0 <= alpha <= 1 and temperature > 0 and 0 <= threshold <= 1):
            raise ValueError("Require finite alpha/threshold in [0,1] and positive temperature.")
        maximum_components = min(encoder.embed_dim - 1, (image_size // encoder.patch_size) ** 2)
        if not isinstance(svd_components, int) or not 0 <= svd_components <= maximum_components:
            raise ValueError(f"SVD components must be in [0,{maximum_components}]; "
                             "a full-channel basis erases all features.")
        self.image_size, self.svd_components = image_size, svd_components
        self.alpha, self.temperature, self.threshold = alpha, temperature, threshold
        self.encoder = encoder.to(device).requires_grad_(False)
        self.device = device
        self.transform = build_transform(self.image_size)
        self.positional_basis = self._build_positional_basis()
        self.encoder.eval()
        self.reset_state()

    def reset_state(self):
        self.reference_images = []
        self.reference_masks = []
        self.target_image = None
        self.target_size = None

    def set_reference(self, image, mask):
        image, _ = load_image(image, self.transform, self.device)
        self.reference_images.append(image)
        self.reference_masks.append(load_mask(mask, self.image_size, self.device))

    def set_target(self, image):
        self.target_image, self.target_size = load_image(image, self.transform, self.device)

    @torch.no_grad()
    def segment(self):
        if not self.reference_images or self.target_image is None:
            raise RuntimeError("Set reference images/masks and a target before segmentation.")
        references = torch.cat(self.reference_images, dim=0)
        masks = torch.cat(self.reference_masks, dim=0)
        images = torch.cat([references, self.target_image], dim=0).unsqueeze(0)

        # Capture the last-layer QKV from the same reference/query forward pass.
        captured = []
        hook = self.encoder.blocks[-1].attn.qkv.register_forward_hook(
            lambda module, inputs, output: captured.append(output.detach()))
        try:
            features = F.normalize(self._extract_features(images), p=2, dim=2)
            features = self._debias_features(features)[0]
        finally:
            hook.remove()
        reference_features, target_features = features[:-1], features[-1]
        height, width = target_features.shape[-2:]
        score = self._RefDC(reference_features, masks, target_features)
        score = self._RefAP(captured[0], masks, score, height, width)
 
        # One Min-Max normalization after propagation; constant maps become zero.
        lower, upper = score.float().min(), score.float().max()
        span = upper - lower
        score = torch.zeros_like(score) if span.item() <= 1e-6 else ((score - lower) / span).clamp(0, 1)
        mask = self._TarFR(score.reshape(height, width), target_features)
 
        prediction = F.interpolate(mask[None, None].float(), size=self.target_size,
                                   mode="bilinear", align_corners=False)[0, 0] > 0.5
        self.reset_state()
        return prediction

    # -------- RefDC: reference-target dual-branch contrast --------

    def _RefDC(self, reference_features, reference_masks, target_features):
        channels, height, width = target_features.shape
        occupancy = F.adaptive_avg_pool2d(reference_masks[:, None].float(), (height, width))[:, 0]
        prototype_regions, foreground_regions = [], []
        distant_background, pure_background, binary_background = [], [], []

        for index, features in enumerate(reference_features):
            features = features.reshape(channels, -1).T.float()
            binary_fg = downsample_mask(reference_masks[index:index + 1, None], height, width)
            prototype_regions.append(features[binary_fg.reshape(-1)])
            clean_fg = occupancy[index] >= 0.80
            if not clean_fg.any():
                clean_fg = binary_fg
            foreground_regions.append(features[clean_fg.reshape(-1)])

            neighborhood = F.max_pool2d(clean_fg.unsqueeze(0).unsqueeze(0).float(), 3, stride=1, padding=1).squeeze(0).squeeze(0) > 0
            clean_bg = occupancy[index] <= 0.10
            distant_background.append(features[(clean_bg & ~neighborhood).reshape(-1)])
            pure_background.append(features[clean_bg.reshape(-1)])
            binary_background.append(features[(~binary_fg).reshape(-1)])

        prototype_features = torch.cat(prototype_regions, dim=0)
        foreground = torch.cat(foreground_regions, dim=0)
        if prototype_features.shape[0] == 0 or foreground.shape[0] == 0:
            raise RuntimeError("No reference foreground patches were found.")
        background = torch.cat(distant_background, dim=0)
        if background.shape[0] == 0:
            background = torch.cat(pure_background, dim=0)
        if background.shape[0] == 0:
            background = torch.cat(binary_background, dim=0)
        if background.shape[0] == 0:
            background = foreground

        target = target_features.reshape(channels, -1).T.float()
        prototype = F.normalize(prototype_features.mean(dim=0), p=2, dim=0)
        prototype_score = target @ prototype
        foreground_score = (target @ foreground.T).max(dim=1).values
        background_score = (target @ background.T).max(dim=1).values
        confidence = torch.maximum(foreground_score, background_score).clamp_min(0)
        contrast = confidence * torch.tanh((foreground_score - background_score) / self.temperature)
        return (1 - self.alpha) * prototype_score + self.alpha * contrast


    # -------- RefAP: reference-guided attention propagation --------

    def _RefAP(self, qkv, reference_masks, score, height, width):
        head_count = self.encoder.blocks[-1].attn.num_heads
        losses = [[] for _ in range(head_count)]
        rows = torch.arange(height, device=score.device) // self.spatial_block_size
        columns = torch.arange(width, device=score.device) // self.spatial_block_size
        assignments = 2 * (rows[:, None] % 2) + columns[None, :] % 2

        for index, mask in enumerate(reference_masks):
            occupancy = F.adaptive_avg_pool2d(mask.unsqueeze(0).unsqueeze(0).float(), (height, width)).squeeze(0).squeeze(0)
            trusted_fg, trusted_bg = occupancy >= 0.80, occupancy <= 0.10
            folds = []
            for fold in range(4):
                validation = assignments == fold
                excluded = F.max_pool2d(validation[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
                input_fg, input_bg = trusted_fg & ~excluded, trusted_bg & ~excluded
                validation_fg, validation_bg = trusted_fg & validation, trusted_bg & validation
                if all(bool(region.any()) for region in (input_fg, input_bg, validation_fg, validation_bg)):
                    labels = input_fg.reshape(-1).float() - input_bg.reshape(-1).float()
                    folds.append((labels, validation_fg.reshape(-1), validation_bg.reshape(-1)))
            if not folds:
                continue

            # One shared attention matrix, with one label column per valid fold.
            labels_matrix = torch.stack([fold[0] for fold in folds], dim=1)
            validation_fg = torch.stack([fold[1] for fold in folds], dim=1).float()
            validation_bg = torch.stack([fold[2] for fold in folds], dim=1).float()
            foreground_counts = validation_fg.sum(dim=0)
            background_counts = validation_bg.sum(dim=0)
            query, key, scale = self._attention_qk(qkv[index:index + 1], height, width)
            head_losses = []
            for head in range(head_count):
                attention = torch.softmax((query[head].float() @ key[head].float().T) * scale, dim=-1)
                responses = attention @ labels_matrix
                foreground_mse = ((responses - 1.0).square() * validation_fg).sum(dim=0) / foreground_counts
                background_mse = ((responses + 1.0).square() * validation_bg).sum(dim=0) / background_counts
                head_losses.append((0.5 * (foreground_mse + background_mse)).mean())

            for head, loss in enumerate(head_losses):
                losses[head].append(loss.item()) 

        if not losses[0]:
            return score
        ranked = sorted(((head, sum(values) / len(values)) for head, values in enumerate(losses)),
                        key=lambda item: (item[1], item[0]))
        if ranked[0][1] >= self.head_fallback_mse:
            return score
        cutoff = ranked[min(self.head_top_k, head_count) - 1][1]
        selected = [head for head, loss in ranked if loss <= cutoff]

        query, key, scale = self._attention_qk(qkv[-1:], height, width)
        propagated = []
        for head in selected:
            indices = torch.tensor([head], device=query.device, dtype=torch.long)
            logits = (query.index_select(0, indices).float()
                      @ key.index_select(0, indices).float().transpose(-2, -1)) * scale
            attention = torch.softmax(logits, dim=-1)
            propagated.append((attention @ score[None, :, None]).squeeze(-1))
        return torch.cat(propagated, dim=0).mean(dim=0)

    def _attention_qk(self, qkv, height, width):
        attention = self.encoder.blocks[-1].attn
        head_dim = attention.qkv.in_features // attention.num_heads
        qkv = qkv.reshape(1, qkv.shape[1], 3, attention.num_heads, head_dim)
        query, key, _ = torch.unbind(qkv, dim=2)
        query, key = query.transpose(1, 2), key.transpose(1, 2)
        rope = self.encoder.rope_embed(H=height, W=width)
        query, key = attention.apply_rope(query, key, rope)
        prefix = query.shape[-2] - height * width
        return query[0, :, prefix:], key[0, :, prefix:], head_dim ** -0.5

    # -------- TarFR: target-similarity foreground recovery --------

    def _TarFR(self, score, target_features):
        initial_mask = score.reshape(-1) > self.threshold
        foreground_indices = torch.nonzero(initial_mask, as_tuple=False).flatten()
        background_indices = torch.nonzero(~initial_mask, as_tuple=False).flatten()
        if foreground_indices.numel() == 0 or background_indices.numel() <= 1:
            return initial_mask.reshape(score.shape).clone()

        features = F.normalize(target_features.reshape(target_features.shape[0], -1).T.float(), p=2, dim=1)
        foreground, background = features[foreground_indices], features[background_indices]
        foreground_mean = background @ foreground.mean(dim=0)
        background_similarity = background @ background.T
        diagonal = torch.arange(background.shape[0], device=features.device)
        background_similarity[diagonal, diagonal] = -torch.inf
        k = min(foreground.shape[0], background.shape[0] - 1)
        background_mean = background_similarity.topk(k, dim=1).values.mean(dim=1)

        mask = initial_mask.clone()
        mask[background_indices[foreground_mean > background_mean]] = True
        return mask.reshape(score.shape)


    # -------- Frozen DINO encoding and positional debiasing --------

    @torch.no_grad()
    def _extract_features(self, images):
        batch, sequence, channels, height, width = images.shape
        images = images.reshape(batch * sequence, channels, height, width)
        # The fixed RTX 3090 inference path uses encoder bfloat16 autocast.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            features = self.encoder.get_intermediate_layers(images, n=1, reshape=True)[0]
        return features.reshape(batch, sequence, *features.shape[1:])

    @torch.no_grad()
    def _build_positional_basis(self):
        from torchvision.transforms.functional import normalize

        image = normalize(torch.zeros(1, 3, self.image_size, self.image_size),
                          mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(self.device)
        features = self.encoder.get_intermediate_layers(image, n=1, reshape=True)[0]
        features = F.normalize(features, p=2, dim=1)
        matrix = features[0].reshape(features.shape[1], -1)
        matrix -= matrix.mean(dim=1, keepdim=True)
        left_vectors, _, _ = torch.linalg.svd(matrix, full_matrices=False)
        return left_vectors[:, :self.svd_components].contiguous()

    def _debias_features(self, features):
        batch, sequence, channels, height, width = features.shape
        flat = features.reshape(batch * sequence, channels, height * width)
        basis = self.positional_basis.to(device=flat.device, dtype=flat.dtype)
        debiased = flat - basis @ (basis.T @ flat)
        return F.normalize(debiased.reshape(batch, sequence, channels, height, width), p=2, dim=2)
