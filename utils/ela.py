from PIL import Image, ImageChops, ImageEnhance
import io


def jpeg_roundtrip(image, quality):
    """Encode an RGB PIL image as JPEG at ``quality`` in memory and decode it again."""
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as resaved:
        return resaved.convert('RGB')


def compute_ela(image, quality=90, scale=15):
    """Error Level Analysis map of an image path or an RGB PIL image.

    The image is re-saved as JPEG at ``quality``; the absolute per-pixel
    difference is brightened so that its maximum maps to 255. ``scale`` is
    unused and kept for backward compatibility.
    """
    if isinstance(image, Image.Image):
        orig = image.convert('RGB')
    else:
        with Image.open(image) as im:
            orig = im.convert('RGB')

    resaved = jpeg_roundtrip(orig, quality)
    ela_img = ImageChops.difference(orig, resaved)

    extrema = ela_img.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale_factor = 255.0 / max_diff

    ela_img = ImageEnhance.Brightness(ela_img).enhance(scale_factor)
    return ela_img
