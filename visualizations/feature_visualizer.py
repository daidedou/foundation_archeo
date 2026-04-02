from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA


def _to_numpy(features) -> np.ndarray:
    if isinstance(features, torch.Tensor):
        return features.detach().cpu().numpy()
    return np.asarray(features)


def _compute_feature_norm(features) -> np.ndarray:
    features_np = _to_numpy(features)
    return np.linalg.norm(features_np, axis=-1)


def _compute_pca_colors(features, eps: float = 1e-8) -> np.ndarray:
    features_np = _to_numpy(features)
    height, width, channels = features_np.shape
    flattened = features_np.reshape(-1, channels)

    if flattened.shape[0] < 3:
        raise ValueError("Need at least 3 feature vectors to compute PCA colors")

    pca = PCA(n_components=3)
    transformed = pca.fit_transform(flattened)

    min_vals = transformed.min(axis=0, keepdims=True)
    max_vals = transformed.max(axis=0, keepdims=True)
    scaled = (transformed - min_vals) / np.maximum(max_vals - min_vals, eps)
    return scaled.reshape(height, width, 3)


def show_attention(image, attention, mask=None, alpha=0.6, cmap="Reds", return_pil=False):
    """
    Overlay attention map on image using a red heatmap.

    image: HxWx3 numpy array or PIL image
    attention: HxW numpy array
    mask: optional HxW mask
    alpha: overlay strength
    return_pil: if True returns PIL.Image instead of showing
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    alpha_channel = None
    if image.shape[-1] == 4:
        alpha_channel = image[..., 3]
        image = image[..., :3]

    if image.shape[-1] == 4:
        image = image[..., :3]

    image = image.astype(np.float32)
    attention = np.asarray(attention).astype(np.float32)

    amin, amax = attention.min(), attention.max()
    if amax > amin:
        attention = (attention - amin) / (amax - amin)
    else:
        attention = np.zeros_like(attention)

    if mask is None:
        mask = attention > 0
    mask = mask.astype(bool)

    masked_attention = attention[mask] if mask.any() else attention.reshape(-1)
    norm = mcolors.Normalize(
        vmin=np.percentile(masked_attention, 50),
        vmax=np.percentile(masked_attention, 95),
    )
    heatmap = getattr(cm, cmap)(norm(attention))[..., :3] * 255
    heatmap = heatmap.astype(np.float32)

    result = image.copy()
    result[mask] = (1 - alpha) * image[mask] + alpha * heatmap[mask]
    result = np.clip(result, 0, 255).astype(np.uint8)

    if alpha_channel is not None:
        result = np.dstack([result, alpha_channel])

    result = Image.fromarray(result)

    if return_pil:
        return result

    plt.imshow(result)
    return None


def _build_panels(
    patch_features,
    pixel_features,
    visualization_types: Sequence[str],
    which: str,
) -> List[Tuple[str, np.ndarray, Optional[str], str]]:
    panels: List[Tuple[str, np.ndarray, Optional[str], str]] = []

    if which not in {"all", "patch", "pixel"}:
        raise ValueError("which must be one of: 'all', 'patch', 'pixel'")

    use_patch = which in {"all", "patch"} and patch_features is not None
    use_pixel = which in {"all", "pixel"} and pixel_features is not None

    visualization_types = list(visualization_types)
    include_patch_norm = "patch_norms" in visualization_types
    include_pixel_norm = "pixel_norms" in visualization_types
    include_pca_colors = "pca_colors" in visualization_types
    include_patch_pca = "patch_pca" in visualization_types
    include_pixel_pca = "pixel_pca" in visualization_types

    if include_pca_colors:
        include_patch_pca = True
        include_pixel_pca = True

    if use_patch and include_patch_norm:
        panels.append(
            (
                "Patch feature norm",
                _compute_feature_norm(patch_features),
                "viridis",
                "nearest",
            )
        )
    if use_pixel and include_pixel_norm:
        panels.append(
            (
                "Pixel feature norm",
                _compute_feature_norm(pixel_features),
                "viridis",
                "none",
            )
        )
    if use_patch and include_patch_pca:
        panels.append(
            (
                "Patch PCA colors",
                _compute_pca_colors(patch_features),
                None,
                "nearest",
            )
        )
    if use_pixel and include_pixel_pca:
        panels.append(
            (
                "Pixel PCA colors",
                _compute_pca_colors(pixel_features),
                None,
                "none",
            )
        )

    return panels


def visualize_features(
    input_image=None,
    patch_features=None,
    pixel_features=None,
    visualization_types: Sequence[str] = ("pixel_norms", "pca_colors"),
    which: str = "all",
    figsize: Optional[Tuple[float, float]] = None,
):
    """
    Visualize local features with reusable controls.

    Parameters
    ----------
    input_image:
        Optional image shown as the first panel.
    patch_features:
        Patch-grid features with shape (H_patch, W_patch, C).
    pixel_features:
        Pixel-space features with shape (H, W, C).
    visualization_types:
        Any subset of:
        - "patch_norms"
        - "pixel_norms"
        - "patch_pca"
        - "pixel_pca"
        - "pca_colors"  # expands to both patch and pixel PCA colors
    which:
        "all", "patch", or "pixel"
    """
    panels = _build_panels(
        patch_features=patch_features,
        pixel_features=pixel_features,
        visualization_types=visualization_types,
        which=which,
    )

    if input_image is not None:
        panels = [("Input image", input_image, None, "none")] + panels

    if not panels:
        raise ValueError("No feature panels selected for visualization")

    num_panels = len(panels)
    if figsize is None:
        figsize = (4 * num_panels, 4)

    fig, axes = plt.subplots(1, num_panels, figsize=figsize)
    if num_panels == 1:
        axes = [axes]

    for ax, (title, image, cmap, interpolation) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, interpolation=interpolation)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    return fig, axes
