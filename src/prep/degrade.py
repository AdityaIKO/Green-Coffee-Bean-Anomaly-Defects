"""Resolution degradation used to separate resolution from domain.

WS green_beans beans are about 39 px across in the source photos (median longer side; p10 27, p90 56),
against 143 to 415 px in the other datasets. `degrade` shrinks a 224 px crop so the bean is about
`target_px` across, then scales it back up with the same bicubic resize that WS crops went through.
Every crop frames the bean at about 0.83 of the side (box + 10% pad each side), so the bean spans
about 186 px in a 224 px crop.
"""
import random

from PIL import Image

BEAN_FRACTION = 1 / 1.2  # bean side / crop side for all crops (src/prep/make_crops.py)
WS_BEAN_PX = (27, 39, 56)  # p10, median, p90 of WS bean size in source pixels


def degrade(img: Image.Image, target_px: float = WS_BEAN_PX[1], size: int = 224) -> Image.Image:
    bean_now = size * BEAN_FRACTION
    small = max(4, round(size * target_px / bean_now))
    return img.resize((small, small), Image.BICUBIC).resize((size, size), Image.BICUBIC)


class RandomDegrade:
    """Training-time version: bean size drawn between WS p10 and p90."""

    def __init__(self, low=WS_BEAN_PX[0], high=WS_BEAN_PX[2], p=1.0):
        self.low, self.high, self.p = low, high, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        return degrade(img, random.uniform(self.low, self.high), img.width)
