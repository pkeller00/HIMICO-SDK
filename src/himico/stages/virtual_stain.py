"""Virtual staining of a whole slide with an image-to-image model (e.g. HistoChrome, H&E -> multiplex IHC).

As in HistoChromeCode's infer.py: tiles of `model.tile` px at `model.mpp` with `model.overlap` px overlap, kept when
their Otsu tissue fraction is at least `model.min_tissue` (TIAToolbox SlidingWindowPatchExtractor, same grid), model
outputs clamped to [0, 1], overlaps blended with a Hann window, background white, saved as a pyramidal OME-TIFF
(JPEG, quality 87). The default output resolution is the model's MPP; save_mpp selects a custom export resolution
or the input slide's native X/Y resolution while model inference keeps its trained resolution.

Tiles are stitched in a rolling band of tile rows into a disk-backed uint8 canvas at the model resolution
(float working memory ~ slide width x tile x 16 bytes). Source pyramid levels are also disk-backed when large.
Custom-resolution exports stream resampled TIFF tiles from these arrays, avoiding a full target-resolution canvas.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from ..wsi import TileDataset, TileSpec, loader, open_slide, size_at

log = logging.getLogger("himico")
_MEMMAP_PIXELS = 64_000_000
_RESAMPLE_MAX_SIDE = 2048


def tile_bounds(reader, model) -> np.ndarray:
    """[N, 4] tile bounds at the model resolution, row-major, tissue tiles only (same grid as the original)."""
    from tiatoolbox.tools.patchextraction import SlidingWindowPatchExtractor

    ex = SlidingWindowPatchExtractor(input_img=reader, patch_size=(model.tile, model.tile),
                                     stride=(model.tile - model.overlap,) * 2, resolution=model.mpp, units="mpp",
                                     input_mask="otsu", min_mask_ratio=model.min_tissue, within_bound=False)
    b = np.asarray(ex.coordinate_list, dtype=np.int64).reshape(-1, 4)
    return b[np.lexsort((b[:, 0], b[:, 1]))]


class BandStitcher:
    """Weighted (Hann) blending of overlapping tiles that arrive in row order, written into a uint8 memmap."""

    def __init__(self, out: np.ndarray, tile: int):
        self.out, self.tile = out, tile
        h, w = out.shape[:2]
        self.w = w
        self.acc = np.zeros((tile, w, 3), np.float32)
        self.wt = np.zeros((tile, w), np.float32)
        self.top = 0                                      # output row of acc[0]
        win = np.hanning(tile + 2)[1:-1].astype(np.float32)
        self.window = np.outer(win, win)

    def _flush(self, upto: int):
        """Write finished rows [top, upto) to the output and slide the band down."""
        n = min(upto, self.out.shape[0]) - self.top
        if n <= 0:
            return
        k = min(n, self.tile)
        w = self.wt[:k]
        img = np.where(w[..., None] > 1e-8, self.acc[:k] / np.maximum(w, 1e-8)[..., None], 1.0)   # background white
        self.out[self.top:self.top + k] = np.rint(img * 255).astype(np.uint8)
        self.acc = np.roll(self.acc, -k, axis=0)
        self.wt = np.roll(self.wt, -k, axis=0)
        self.acc[-k:] = 0
        self.wt[-k:] = 0
        self.top += k
        if n > k:                                         # rows between tiles that no tile covered: background
            self.out[self.top:self.top + n - k] = 255
            self.top += n - k

    def add(self, x0: int, y0: int, pred: np.ndarray):
        """pred: [3, tile, tile] float in [0, 1] for the tile at (x0, y0)."""
        if y0 > self.top:
            self._flush(y0)
        t = self.tile
        ys, xs = max(0, -y0), max(0, -x0)
        ye, xe = min(t, self.out.shape[0] - y0), min(t, self.w - x0)
        if ye <= ys or xe <= xs:
            return
        r0 = y0 + ys - self.top
        win = self.window[ys:ye, xs:xe]
        self.acc[r0:r0 + ye - ys, x0 + xs:x0 + xe] += pred[:, ys:ye, xs:xe].transpose(1, 2, 0) * win[..., None]
        self.wt[r0:r0 + ye - ys, x0 + xs:x0 + xe] += win

    def finish(self):
        self._flush(self.out.shape[0])


def _resample_region(source, source_mpp: float, target_mpp: tuple[float, float],
                     bounds: tuple[int, int, int, int]) -> np.ndarray:
    """Resample an output region using global physical coordinates and bounded source reads."""
    import cv2

    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        raise ValueError("resampling bounds must have positive width and height")
    sh, sw = source.shape[:2]
    # Offset in float64 before conversion to OpenCV maps: global coordinates can
    # be much larger than float32 can represent with sub-pixel precision.
    xs = (np.arange(x0, x1, dtype=np.float64) + 0.5) * (target_mpp[0] / source_mpp) - 0.5
    ys = (np.arange(y0, y1, dtype=np.float64) + 0.5) * (target_mpp[1] / source_mpp) - 0.5
    xs, ys = np.clip(xs, 0, sw - 1), np.clip(ys, 0, sh - 1)
    sx0, sy0 = max(0, math.floor(xs[0]) - 1), max(0, math.floor(ys[0]) - 1)
    sx1, sy1 = min(sw, math.floor(xs[-1]) + 2), min(sh, math.floor(ys[-1]) + 2)
    # Coarse scales and very anisotropic images can otherwise require enormous
    # source rectangles, or exceed OpenCV's 32767-pixel remap dimension limit.
    if sx1 - sx0 > _RESAMPLE_MAX_SIDE and width > 1:
        middle = x0 + width // 2
        return np.concatenate((_resample_region(source, source_mpp, target_mpp, (x0, y0, middle, y1)),
                               _resample_region(source, source_mpp, target_mpp, (middle, y0, x1, y1))), axis=1)
    if sy1 - sy0 > _RESAMPLE_MAX_SIDE and height > 1:
        middle = y0 + height // 2
        return np.concatenate((_resample_region(source, source_mpp, target_mpp, (x0, y0, x1, middle)),
                               _resample_region(source, source_mpp, target_mpp, (x0, middle, x1, y1))), axis=0)
    crop = np.ascontiguousarray(source[sy0:sy1, sx0:sx1, :])
    map_x = np.broadcast_to((xs - sx0).astype(np.float32)[None, :], (height, width)).copy()
    map_y = np.broadcast_to((ys - sy0).astype(np.float32)[:, None], (height, width)).copy()
    return cv2.remap(crop, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _resampled_tiles(levels: list[np.ndarray], model_mpp: float, target_mpp: tuple[float, float],
                     output_size: tuple[int, int], tile_size: int = 512):
    """Yield TIFF RGB tiles without allocating a canvas at the requested output resolution."""
    ratio = min(target_mpp) / model_mpp
    level = min(len(levels) - 1, max(0, math.floor(math.log2(ratio))))
    source, source_mpp = levels[level], model_mpp * 2 ** level
    width, height = output_size
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            x1, y1 = min(width, x + tile_size), min(height, y + tile_size)
            tile = np.full((tile_size, tile_size, 3), 255, np.uint8)
            tile[:y1 - y, :x1 - x] = _resample_region(source, source_mpp, target_mpp, (x, y, x1, y1))
            yield tile


def _write_resampled(tifffile, path, levels, model_mpp, save_mpp, output_size, min_size, opts):
    shapes = [output_size]
    while min(shapes[-1]) > 2 * min_size:
        w, h = shapes[-1]
        shapes.append((w // 2, h // 2))
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:
        for i, (width, height) in enumerate(shapes):
            mx, my = save_mpp[0] * 2 ** i, save_mpp[1] * 2 ** i
            metadata = {"axes": "YXS", "PhysicalSizeX": mx, "PhysicalSizeY": my,
                        "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"} if i == 0 else None
            tw.write(_resampled_tiles(levels, model_mpp, (mx, my), (width, height)),
                     shape=(height, width, 3), dtype=np.uint8,
                     subifds=len(shapes) - 1 if i == 0 else None, subfiletype=0 if i == 0 else 1,
                     resolution=(1e4 / mx, 1e4 / my), resolutionunit="CENTIMETER", metadata=metadata, **opts)
    # The preview uses the physical extent of the actual lowest output level.
    # Bound its dimensions as well, including exceptionally wide/narrow slides.
    width, height = shapes[-1]
    scale = max(1.0, max(width, height) / 1600)
    twidth, theight = max(1, math.ceil(width / scale)), max(1, math.ceil(height / scale))
    mx, my = save_mpp[0] * 2 ** (len(shapes) - 1), save_mpp[1] * 2 ** (len(shapes) - 1)
    target_mpp = (mx * width / twidth, my * height / theight)
    thumb = np.empty((theight, twidth, 3), np.uint8)
    for i, tile in enumerate(_resampled_tiles(levels, model_mpp, target_mpp, (twidth, theight))):
        y, x = divmod(i, math.ceil(twidth / 512))
        y0, x0 = y * 512, x * 512
        h, w = min(512, theight - y0), min(512, twidth - x0)
        thumb[y0:y0 + h, x0:x0 + w] = tile[:h, :w]
    return thumb


def write_pyramid(img: np.ndarray, path: Path, mpp: float, min_size: int = 512, *,
                  save_mpp: tuple[float, float] | None = None,
                  output_size: tuple[int, int] | None = None):
    """Write a pyramidal RGB OME-TIFF (JPEG q87, 512 px tiles) from a model-resolution canvas.

    mpp describes the source pixels. Optional save_mpp=(x, y) changes both raster size and physical calibration;
    output_size=(width, height) can fix exact target dimensions, such as the input slide's native dimensions.
    Export pixels use global physical pixel centres. Resampled TIFF tiles are streamed from bounded source
    regions, so a full target-resolution array is never allocated. Source pyramid scratch lives next to path
    and is removed after success or failure. Returns a lowest-level preview for the output thumbnail.
    """
    import tifffile

    if not math.isfinite(mpp) or mpp <= 0 or min_size <= 0:
        raise ValueError("mpp and min_size must be positive and finite")
    if save_mpp is None and output_size is not None:
        raise ValueError("output_size requires save_mpp")
    if save_mpp is not None:
        if len(save_mpp) != 2 or any(not math.isfinite(v) or v <= 0 for v in save_mpp):
            raise ValueError("save_mpp must contain two positive finite values")
        output_size = output_size or (math.ceil(img.shape[1] * mpp / save_mpp[0]),
                                      math.ceil(img.shape[0] * mpp / save_mpp[1]))
        if len(output_size) != 2 or any(not isinstance(v, (int, np.integer)) or v <= 0 for v in output_size):
            raise ValueError("output_size must contain two positive integer dimensions")
    levels, temps, owned_maps = [img], [], []
    try:
        while min(levels[-1].shape[:2]) > 2 * min_size:
            a = levels[-1]
            h, w = a.shape[0] // 2, a.shape[1] // 2
            if h * w > _MEMMAP_PIXELS:
                temps.append(path.with_suffix(f".l{len(levels)}.npy"))
                down = np.lib.format.open_memmap(temps[-1], mode="w+", dtype=np.uint8, shape=(h, w, 3))
                owned_maps.append(down)
            else:
                down = np.empty((h, w, 3), np.uint8)
            for y in range(0, h, 2048):
                y1 = min(h, y + 2048)
                strip = a[2 * y:2 * y1, :2 * w].astype(np.uint16)
                down[y:y1] = ((strip[0::2, 0::2] + strip[1::2, 0::2] + strip[0::2, 1::2] + strip[1::2, 1::2] + 2) // 4)
            levels.append(down)
        opts = dict(tile=(512, 512), compression="jpeg", compressionargs={"level": 87}, photometric="rgb")
        if save_mpp is not None and (tuple(save_mpp) != (mpp, mpp) or output_size != (img.shape[1], img.shape[0])):
            return _write_resampled(tifffile, path, levels, mpp, save_mpp, output_size, min_size, opts)
        _write(tifffile, path, levels, mpp, opts)
        return np.array(levels[-1])
    finally:
        for array in owned_maps:
            array._mmap.close()
        for f in temps:
            f.unlink(missing_ok=True)


def _write(tifffile, path, levels, mpp, opts):
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:   # temp name has no .ome suffix, so say it
        tw.write(levels[0], subifds=len(levels) - 1, resolution=(1e4 / mpp, 1e4 / mpp), resolutionunit="CENTIMETER",
                 metadata={"axes": "YXS", "PhysicalSizeX": mpp, "PhysicalSizeY": mpp, "PhysicalSizeXUnit": "µm",
                           "PhysicalSizeYUnit": "µm"}, **opts)
        for i, lv in enumerate(levels[1:], 1):
            tw.write(lv, subfiletype=1, resolution=(1e4 / (mpp * 2 ** i),) * 2, resolutionunit="CENTIMETER", **opts)


def _output_resolution(reader, model_mpp: float, save_mpp: float | str | None):
    if save_mpp is None:
        return (model_mpp, model_mpp), size_at(reader, model_mpp)
    base = np.asarray(reader.info.mpp, dtype=np.float64).reshape(-1)
    if base.size != 2 or not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("slide must have positive finite X/Y MPP metadata for custom output resolution")
    width, height = map(int, reader.info.slide_dimensions)
    if isinstance(save_mpp, str) and save_mpp == "native":
        return tuple(map(float, base)), (width, height)
    try:
        value = float(save_mpp)
    except (TypeError, ValueError):
        raise ValueError("save_mpp must be 'native' or a positive finite number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("save_mpp must be 'native' or a positive finite number")
    return (value, value), (math.ceil(width * base[0] / value), math.ceil(height * base[1] / value))


def run_virtual_stain(model, slide, out_dir: Path, batch_size: int, workers: int, fallback_mpp: float | None,
                      save_mpp: float | str | None = None):
    """Virtually stain one slide; writes <out_dir>/<slide>.ome.tiff and <slide>_thumb.jpg."""
    from PIL import Image

    reader = open_slide(slide.path, fallback_mpp)
    output_mpp, output_size = _output_resolution(reader, model.mpp, save_mpp)
    w, h = size_at(reader, model.mpp)
    bounds = tile_bounds(reader, model)
    if not len(bounds):
        raise ValueError("no tissue found (Otsu mask)")
    tmp = out_dir / f".{slide.id}.canvas"
    part = out_dir / f".{slide.id}.ome.tiff.part"
    canvas = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(h, w, 3))
    try:
        stitch = BandStitcher(canvas, model.tile)
        ds = TileDataset(slide.path, bounds, TileSpec(model.tile, model.mpp), fallback_mpp)
        for tiles, idx in loader(ds, batch_size, workers, desc=f"stain {slide.id}"):
            out = model(tiles).float().cpu().numpy()
            for o, i in zip(out, idx.tolist()):
                stitch.add(int(bounds[i, 0]), int(bounds[i, 1]), o)
        stitch.finish()
        canvas.flush()
        path = out_dir / f"{slide.id}.ome.tiff"
        if save_mpp is None:
            thumb = write_pyramid(canvas, part, model.mpp)
        else:
            thumb = write_pyramid(canvas, part, model.mpp, save_mpp=output_mpp, output_size=output_size)
        part.replace(path)
        im = Image.fromarray(thumb)
        im.thumbnail((1600, 1600))
        im.save(out_dir / f"{slide.id}_thumb.jpg", quality=88)
    finally:
        del canvas
        part.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    return {"tiles": int(len(bounds)), "width": int(output_size[0]), "height": int(output_size[1]),
            "mpp": model.mpp, "read_mpp": model.mpp, "save_mpp_x": output_mpp[0], "save_mpp_y": output_mpp[1]}
