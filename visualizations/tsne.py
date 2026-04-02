from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from sklearn.manifold import MDS, TSNE

try:
    from pypalettes import load_cmap
    PYPALETTES_AVAILABLE = True
except ImportError:
    PYPALETTES_AVAILABLE = False


def _normalize_indices(num_points: int, image_indices=None, max_images: int = 8):
    if image_indices is None:
        if max_images <= 0:
            return []
        step = max(1, num_points // max_images)
        return list(range(0, num_points, step))[:max_images]
    return [index for index in image_indices if 0 <= index < num_points]


def _add_image_overlays(
    ax,
    coords: np.ndarray,
    image_paths: Sequence,
    image_indices=None,
    zoom: float = 0.28,
    frameon: bool = False,
    max_images: int = 8,
):
    if image_paths is None:
        return

    selected_indices = _normalize_indices(
        num_points=len(coords),
        image_indices=image_indices,
        max_images=max_images,
    )

    for index in selected_indices:
        image = Image.open(image_paths[index]).convert("RGB")
        artist = AnnotationBbox(
            OffsetImage(np.asarray(image), zoom=zoom),
            coords[index],
            frameon=frameon,
            pad=0.15,
        )
        ax.add_artist(artist)


def _get_palette(num_colors: int):
    if PYPALETTES_AVAILABLE:
        try:
            cmap = load_cmap("Acadia")
            return [cmap(i / max(num_colors - 1, 1)) for i in range(num_colors)]
        except Exception:
            pass

    fallback = [
        "#5B3A29",
        "#A06A42",
        "#C08C5A",
        "#7A8F63",
        "#355C7D",
        "#8D6A9F",
        "#C06C84",
        "#F4A261",
    ]
    if num_colors <= len(fallback):
        return fallback[:num_colors]
    cmap = plt.cm.get_cmap("tab20", num_colors)
    return [cmap(i) for i in range(num_colors)]


def _compute_embedding_2d(
    embeddings,
    method: str = "tsne",
    random_state: int = 42,
    perplexity: Optional[int] = None,
):
    embeddings = np.asarray(embeddings)

    if method == "tsne":
        if perplexity is None:
            perplexity = min(10, len(embeddings) - 1)
        transform = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="random",
            learning_rate="auto",
            random_state=random_state,
        )
        return transform.fit_transform(embeddings)

    if method == "mds":
        transform = MDS(
            n_components=2,
            random_state=random_state,
            dissimilarity="euclidean",
            normalized_stress="auto",
        )
        return transform.fit_transform(embeddings)

    raise ValueError("method must be 'tsne' or 'mds'")


def plot_tsne_scatter(
    embeddings,
    labels,
    names=None,
    title: Optional[str] = None,
    method: str = "tsne",
    annotate: bool = True,
    figsize=(9, 7),
    ax=None,
    coords: Optional[np.ndarray] = None,
    image_paths: Optional[Sequence] = None,
    show_all_images: bool = False,
    image_indices=None,
    max_images: int = 8,
    image_zoom: float = 0.28,
    random_state: int = 42,
    perplexity: Optional[int] = None,
):
    if coords is None:
        coords = _compute_embedding_2d(
            embeddings=embeddings,
            method=method,
            random_state=random_state,
            perplexity=perplexity,
        )
    else:
        coords = np.asarray(coords)
    labels = np.asarray(labels)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(False)

    unique_labels = sorted(set(labels.tolist()))
    palette_values = _get_palette(len(unique_labels))
    colors = {label: palette_values[index] for index, label in enumerate(unique_labels)}

    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=90,
            alpha=0.85,
            label=label,
            color=colors[label],
        )

    if annotate and names is not None:
        for x, y, name in zip(coords[:, 0], coords[:, 1], names):
            ax.text(x, y, str(name), fontsize=8, alpha=0.6)

    if image_paths is not None:
        if show_all_images:
            _add_image_overlays(
                ax=ax,
                coords=coords,
                image_paths=image_paths,
                image_indices=range(len(coords)),
                zoom=image_zoom,
                max_images=len(coords),
            )
        else:
            _add_image_overlays(
                ax=ax,
                coords=coords,
                image_paths=image_paths,
                image_indices=image_indices,
                zoom=image_zoom,
                max_images=max_images,
            )

    plot_title = title or f"{method.upper()} scatter"
    ax.set_title(plot_title, pad=16)
    ax.set_xlabel(f"{method.upper()} dimension 1")
    ax.set_ylabel(f"{method.upper()} dimension 2")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if ax is None:
        plt.tight_layout()

    return fig, ax, coords
