"""Bean mask for one 224 px crop, and the two background factor variants.

Same rule as the crop segmentation in make_crops.py (distance from the border colour, Otsu
threshold, hole filling, opening), but keeps the connected component that covers the crop centre
(or the largest one near it): WS crops come from multi-bean photos and can show neighbours at the edge.
This file is inlined into the Kaggle training kernels by src/train/make_kernel.py.
"""
import numpy as np
from scipy import ndimage

GREY = 128


def _otsu(x):
    hist, edges = np.histogram(x, bins=256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return edges[np.nanargmax(sb)]


def bean_mask(a):
    """a: HxWx3 uint8. Returns a boolean mask of the central bean."""
    b = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    bg = np.median(b, 0)
    d = np.sqrt(((a.astype(np.float32) - bg) ** 2).sum(-1))
    m = d > max(_otsu(d), 25)
    m = ndimage.binary_opening(ndimage.binary_fill_holes(m), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(a.shape[:2], bool)  # segmentation failed: keep the whole crop
    h, w = m.shape
    c = lab[h // 2, w // 2]
    if c == 0:  # centre pixel not on a component: take the largest component in the central half
        cen = lab[h // 4:3 * h // 4, w // 4:3 * w // 4]
        ids, cnt = np.unique(cen[cen > 0], return_counts=True)
        if len(ids) == 0:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            c = int(np.argmax(sizes)) + 1
        else:
            c = int(ids[np.argmax(cnt)])
    out = ndimage.binary_fill_holes(lab == c)
    return out if out.mean() > 0.02 else np.ones(a.shape[:2], bool)


def bean_masked(a, m=None):
    """Background replaced by mid-grey; the bean is untouched."""
    m = bean_mask(a) if m is None else m
    o = np.full_like(a, GREY)
    o[m] = a[m]
    return o


def background_only(a, m=None):
    """Bean replaced by mid-grey (slightly dilated so its edge pixels go too); only the background is left.
    The silhouette stays visible, so a model can still use bean shape but not bean colour or texture."""
    m = bean_mask(a) if m is None else m
    m = ndimage.binary_dilation(m, iterations=3)
    o = a.copy()
    o[m] = GREY
    return o
