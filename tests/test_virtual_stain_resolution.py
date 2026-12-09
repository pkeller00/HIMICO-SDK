"""Resolution and streaming contracts for virtual-stain TIFF output."""
import itertools
import math
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import tifffile
import torch

from himico.stages import virtual_stain as vs


@pytest.fixture
def lossless_tiff(monkeypatch):
    """Keep the real TIFF writer, isolating geometry from JPEG quantization."""
    original = tifffile.TiffWriter.write

    def write(self, *args, **kwargs):
        kwargs['compression'] = None
        kwargs.pop('compressionargs', None)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffWriter, 'write', write)


def gradient(height, width):
    x = np.linspace(10, 230, width)[None, :]
    y = np.linspace(20, 220, height)[:, None]
    return np.stack(np.broadcast_arrays(x, y, (x + y) / 2), axis=-1).round().astype(np.uint8)


def bilinear_reference(source, source_mpp, target_mpp, bounds):
    """Independent pixel-center interpolation in physical coordinates."""
    x0, y0, x1, y1 = bounds
    x = (np.arange(x0, x1) + 0.5) * target_mpp[0] / source_mpp - 0.5
    y = (np.arange(y0, y1) + 0.5) * target_mpp[1] / source_mpp - 0.5
    x = np.clip(x, 0, source.shape[1] - 1)
    y = np.clip(y, 0, source.shape[0] - 1)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    jx, jy = np.minimum(ix + 1, source.shape[1] - 1), np.minimum(iy + 1, source.shape[0] - 1)
    wx, wy = (x - ix)[None, :, None], (y - iy)[:, None, None]
    a = source[iy[:, None], ix[None, :]].astype(np.float64)
    b = source[iy[:, None], jx[None, :]].astype(np.float64)
    c = source[jy[:, None], ix[None, :]].astype(np.float64)
    d = source[jy[:, None], jx[None, :]].astype(np.float64)
    return np.rint((1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d)).astype(np.uint8)


def physical_sizes(tif):
    pixels = ET.fromstring(tif.ome_metadata).find('.//{*}Pixels')
    return float(pixels.attrib['PhysicalSizeX']), float(pixels.attrib['PhysicalSizeY'])


def test_native_tiff_preserves_anisotropic_spacing_exact_dimensions_and_pyramid(tmp_path, lossless_tiff):
    source = gradient(577, 641)
    path = tmp_path / 'native.ome.tiff'
    target_mpp = (0.243, 0.239)
    size = (1317, 1203)

    thumbnail = vs.write_pyramid(source, path, 0.5, save_mpp=target_mpp, output_size=size)

    with tifffile.TiffFile(path) as tif:
        assert tif.is_bigtiff and tif.is_ome
        assert [level.shape for level in tif.series[0].levels] == [(1203, 1317, 3), (601, 658, 3)]
        assert physical_sizes(tif) == pytest.approx(target_mpp)
        for index, level in enumerate(tif.series[0].levels):
            page = level.pages[0]
            for axis, value in [('X', target_mpp[0]), ('Y', target_mpp[1])]:
                numerator, denominator = page.tags[f'{axis}Resolution'].value
                assert numerator / denominator == pytest.approx(1e4 / (value * 2 ** index))
        assert np.array_equal(thumbnail, tif.series[0].levels[-1].asarray())


def test_streamed_output_has_global_coordinates_across_tile_boundaries(tmp_path, lossless_tiff):
    source = gradient(571, 643)
    path = tmp_path / 'upsampled.ome.tiff'
    target_mpp = (0.3, 0.35)
    size = (1072, 816)

    vs.write_pyramid(source, path, 0.5, save_mpp=target_mpp, output_size=size)
    actual = tifffile.imread(path)
    expected = bilinear_reference(source, 0.5, target_mpp, (0, 0, *size))

    difference = np.abs(actual.astype(int) - expected.astype(int))
    assert difference.max() <= 1
    # Check both sides of independently rendered horizontal and vertical TIFF seams.
    assert difference[:, 510:515].max() <= 1
    assert difference[510:515, :].max() <= 1
    with tifffile.TiffFile(path) as tif:
        assert physical_sizes(tif) == pytest.approx(target_mpp)


def test_default_output_preserves_existing_pixels_and_box_pyramid(tmp_path, lossless_tiff):
    source = gradient(1537, 1683)
    path = tmp_path / 'default.ome.tiff'

    thumbnail = vs.write_pyramid(source, path, 0.5)

    with tifffile.TiffFile(path) as tif:
        assert np.array_equal(tif.asarray(), source)
        assert physical_sizes(tif) == (0.5, 0.5)
        level = tif.series[0].levels[1].asarray()
        array = source[:1536, :1682].astype(np.uint16)
        expected = ((array[0::2, 0::2] + array[1::2, 0::2] + array[0::2, 1::2] + array[1::2, 1::2] + 2) // 4)
        assert np.array_equal(level, expected.astype(np.uint8))
        assert np.array_equal(thumbnail, level)


def test_downsampled_output_uses_source_pyramid_without_changing_physical_scale(tmp_path, lossless_tiff):
    source = gradient(1537, 1683)
    path = tmp_path / 'coarse.ome.tiff'
    size = (702, 641)
    array = source[:1536, :1682].astype(np.uint16)
    half = ((array[0::2, 0::2] + array[1::2, 0::2] + array[0::2, 1::2] + array[1::2, 1::2] + 2) // 4).astype(np.uint8)

    vs.write_pyramid(source, path, 0.5, save_mpp=(1.2, 1.2), output_size=size)

    with tifffile.TiffFile(path) as tif:
        actual = tif.asarray()
        assert actual.shape == (641, 702, 3)
        expected = bilinear_reference(half, 1.0, (1.2, 1.2), (0, 0, *size))
        assert np.abs(actual.astype(int) - expected.astype(int)).max() <= 1
        assert physical_sizes(tif) == (1.2, 1.2)


def test_streamed_jpeg_tiff_is_readable_and_pyramidal(tmp_path):
    path = tmp_path / 'jpeg.ome.tiff'
    source = gradient(513, 641)

    vs.write_pyramid(source, path, 0.5, save_mpp=(0.25, 0.25), output_size=(1282, 1026))

    with tifffile.TiffFile(path) as tif:
        assert [level.shape for level in tif.series[0].levels] == [(1026, 1282, 3), (513, 641, 3)]
        for level in tif.series[0].levels:
            page = level.pages[0]
            assert page.is_tiled and page.tilewidth == page.tilelength == 512
            assert int(page.compression) == 7
            assert level.asarray().std() > 1


class VirtualSlide:
    """A multi-gigapixel source that permits only bounded regional reads."""
    shape = (70_000, 90_000, 3)
    dtype = np.dtype('uint8')

    def __init__(self):
        self.requests = []

    def __array__(self, *args, **kwargs):
        raise AssertionError('A full slide must not be materialized')

    @staticmethod
    def pixels(x, y):
        return np.stack(np.broadcast_arrays(x % 251, y % 253, (x + y) % 239), axis=-1).astype(np.uint8)

    def __getitem__(self, key):
        ys, xs = key[:2]
        assert isinstance(ys, slice) and isinstance(xs, slice)
        y0, y1, step_y = ys.indices(self.shape[0])
        x0, x1, step_x = xs.indices(self.shape[1])
        assert step_x == step_y == 1
        assert 0 < y1 - y0 <= 2048 and 0 < x1 - x0 <= 2048
        self.requests.append((x0, y0, x1, y1))
        return self.pixels(np.arange(x0, x1)[None, :], np.arange(y0, y1)[:, None])


@pytest.mark.parametrize('target_mpp,bounds', [((0.24, 0.25), (165000, 125000, 165512, 125512)),
                                               ((4.0, 3.0), (100, 150, 612, 662))])
def test_resampling_large_sources_reads_bounded_regions_and_retains_global_coordinates(target_mpp, bounds):
    source = VirtualSlide()

    result = vs._resample_region(source, 0.5, target_mpp, bounds)

    assert result.shape == (512, 512, 3)
    assert source.requests
    # Compute independent analytical interpolation using the virtual pixel formula.
    x0, y0, x1, y1 = bounds
    x = (np.arange(x0, x1) + 0.5) * target_mpp[0] / 0.5 - 0.5
    y = (np.arange(y0, y1) + 0.5) * target_mpp[1] / 0.5 - 0.5
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = (x - ix)[None, :, None], (y - iy)[:, None, None]
    a = source.pixels(ix[None, :], iy[:, None]).astype(float)
    b = source.pixels((ix + 1)[None, :], iy[:, None]).astype(float)
    c = source.pixels(ix[None, :], (iy + 1)[:, None]).astype(float)
    d = source.pixels((ix + 1)[None, :], (iy + 1)[:, None]).astype(float)
    expected = np.floor((1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d) + 0.5)
    difference = np.abs(result.astype(float) - expected)
    # OpenCV quantizes bilinear coordinates to 1/32 pixel; sharp modulo edges can differ by a few levels.
    assert difference.max() <= 5
    assert difference.mean() < 0.2


def test_streamed_tiles_do_not_allocate_the_target_canvas():
    source = VirtualSlide()

    tiles = list(itertools.islice(vs._resampled_tiles([source], 0.5, (0.25, 0.25), (180000, 140000)), 3))

    assert len(tiles) == 3 and all(tile.shape == (512, 512, 3) for tile in tiles)
    assert len(source.requests) == 3
    assert source.requests[-1][0] > source.requests[0][0]


@pytest.fixture
def fake_stain_stage(tmp_path, monkeypatch):
    reader = SimpleNamespace(info=SimpleNamespace(slide_dimensions=(67, 59), mpp=np.array([0.25, 0.3])))
    model = SimpleNamespace(tile=16, mpp=0.5)
    slide = SimpleNamespace(id='slide', path=tmp_path / 'slide.svs')
    captured = {}
    monkeypatch.setattr(vs, 'open_slide', lambda *args: reader)
    monkeypatch.setattr(vs, 'size_at', lambda reader, mpp: (34, 36))
    monkeypatch.setattr(vs, 'tile_bounds', lambda reader, model: np.array([[0, 0, 16, 16]]))

    class Dataset:
        def __init__(self, path, bounds, spec, fallback):
            captured['read_spec'] = spec

    class Stainer:
        tile, mpp = model.tile, model.mpp

        def __call__(self, tiles):
            return torch.full((1, 3, 16, 16), 0.4)

    def write(img, path, mpp, **kwargs):
        captured.update({'canvas_shape': img.shape, 'model_mpp': mpp, **kwargs})
        path.write_bytes(b'test TIFF')
        return np.full((8, 8, 3), 100, np.uint8)

    monkeypatch.setattr(vs, 'TileDataset', Dataset)
    monkeypatch.setattr(vs, 'loader', lambda *args, **kwargs: [(torch.zeros(1, 16, 16, 3, dtype=torch.uint8), torch.tensor([0]))])
    monkeypatch.setattr(vs, 'write_pyramid', write)
    return Stainer(), slide, captured


@pytest.mark.parametrize('save_mpp,expected_mpp,expected_size', [
    ('native', (0.25, 0.3), (67, 59)),
    (0.2, (0.2, 0.2), (math.ceil(67 * 0.25 / 0.2), math.ceil(59 * 0.3 / 0.2))),
])
def test_export_resolution_does_not_change_model_reads(tmp_path, fake_stain_stage, save_mpp, expected_mpp, expected_size):
    model, slide, captured = fake_stain_stage

    result = vs.run_virtual_stain(model, slide, tmp_path, 4, 0, None, save_mpp=save_mpp)

    assert captured['canvas_shape'] == (36, 34, 3)
    assert captured['read_spec'].tile == 16 and captured['read_spec'].mpp == 0.5
    assert captured['model_mpp'] == 0.5
    assert tuple(captured['save_mpp']) == expected_mpp
    assert tuple(captured['output_size']) == expected_size
    assert (result['width'], result['height']) == expected_size
    assert result['read_mpp'] == result['mpp'] == 0.5
    assert result['save_mpp_x'] == expected_mpp[0] and result['save_mpp_y'] == expected_mpp[1]
    assert not list(tmp_path.glob('*.canvas'))


def test_failed_stain_export_removes_partial_tiff_and_canvas(tmp_path, monkeypatch, fake_stain_stage):
    model, slide, _ = fake_stain_stage

    def fail(img, path, *args, **kwargs):
        assert (tmp_path / '.slide.canvas').exists()
        path.write_bytes(b'incomplete TIFF')
        raise OSError('synthetic partial TIFF failure')

    monkeypatch.setattr(vs, 'write_pyramid', fail)
    with pytest.raises(OSError, match='synthetic partial TIFF'):
        vs.run_virtual_stain(model, slide, tmp_path, 4, 0, None, save_mpp='native')

    assert not (tmp_path / '.slide.canvas').exists()
    assert not (tmp_path / '.slide.ome.tiff.part').exists()
    assert not (tmp_path / 'slide.ome.tiff').exists()


def test_pyramid_temporary_files_are_removed_when_writing_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, '_MEMMAP_PIXELS', 16)

    def fail(*args, **kwargs):
        raise OSError('synthetic TIFF writer failure')

    monkeypatch.setattr(vs, '_write', fail)
    with pytest.raises(OSError, match='synthetic TIFF writer'):
        vs.write_pyramid(gradient(65, 67), tmp_path / 'failure.ome.tiff', 0.5, min_size=8)
    assert not list(tmp_path.glob('*.npy'))


def test_pyramid_temporary_files_are_removed_when_level_creation_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, '_MEMMAP_PIXELS', 16)
    original = np.lib.format.open_memmap
    calls = 0

    def create(path, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('synthetic pyramid allocation failure')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, 'open_memmap', create)
    with pytest.raises(OSError, match='synthetic pyramid allocation'):
        vs.write_pyramid(gradient(65, 67), tmp_path / 'failure.ome.tiff', 0.5, min_size=8)
    assert calls == 2
    assert not list(tmp_path.glob('*.npy'))
