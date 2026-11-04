"""Inference contracts for HistoChrome v2, without downloaded models or a GPU."""
import json
from contextlib import contextmanager

import pytest
import torch
from torch import nn

from himico.models.histochrome_v2 import HistoChromeV2, UNIStainNet


class CoordinateEncoder(nn.Module):
    """Distinguish crop order, within-crop position, and prefix tokens."""

    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward_features(self, images):
        self.batch_sizes.append(len(images))
        # Recover discrete crop labels, ignoring tiny bicubic rounding errors.
        crop = ((images[:, 0, 0, 0] * 0.229 + 0.485) * 32).round() / 32
        positions = torch.arange(256, device=images.device).view(1, 256, 1)
        patches = (crop[:, None, None] * 1000 + positions).expand(-1, -1, 1536)
        prefix = images.new_full((len(images), 9, 1536), -100_000)
        return torch.cat((prefix, patches), dim=1)


def test_spatial_features_preserve_crop_and_patch_order_and_remove_prefixes():
    encoder = CoordinateEncoder()
    model = UNIStainNet(LabelGenerator(), encoder, foundation_batch_size=5)
    images = torch.empty((2, 3, 512, 512))
    for batch in range(2):
        for row in range(4):
            for col in range(4):
                images[batch, :, row * 128:(row + 1) * 128,
                       col * 128:(col + 1) * 128] = (batch * 16 + row * 4 + col) / 32

    features = model._extract_features(images)

    assert features.shape == (2, 1024, 1536)
    assert encoder.batch_sizes == [5, 5, 5, 5, 5, 5, 2]
    grid = features.reshape(2, 32, 32, 1536)
    for batch in range(2):
        for row in range(32):
            for col in range(32):
                crop = batch * 16 + (row // 8) * 4 + col // 8
                # Each output is the average of a 2x2 group of patch tokens.
                patch_mean = (2 * (row % 8) + 0.5) * 16 + 2 * (col % 8) + 0.5
                expected = crop / 32 * 1000 + patch_mean
                assert grid[batch, row, col, 0].item() == pytest.approx(expected, abs=2e-4)
    assert torch.equal(grid[..., 0], grid[..., -1])


class LabelGenerator(nn.Module):
    num_classes = 2

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, features, labels):
        self.calls.append((images.clone(), features, labels.clone()))
        value = torch.where(labels == 0, -0.5, 0.5).to(images)
        return value[:, None, None, None].expand_as(images)


def test_generator_scaling_labels_guidance_and_rgb_output(monkeypatch):
    generator = LabelGenerator()
    model = UNIStainNet(generator, nn.Identity(), guidance_scale=2.0)
    features = torch.zeros(1, 1024, 1536)
    monkeypatch.setattr(model, '_extract_features', lambda images: features)

    output = model(torch.full((1, 3, 512, 512), 0.25))

    assert len(generator.calls) == 2
    conditioned, unconditioned = generator.calls
    assert torch.all(conditioned[0] == -0.5)
    assert conditioned[1] is features
    assert conditioned[2].tolist() == [0]
    assert unconditioned[2].tolist() == [1]
    assert output.shape == (1, 3, 512, 512)
    assert output.dtype == torch.float32
    # Guidance extrapolates to -1.5, then RGB conversion clips to zero.
    assert torch.count_nonzero(output) == 0


def test_v2_registers_without_replacing_legacy_model():
    from himico import Pipeline
    from himico.models.histochrome import HistoChrome
    from himico.registry import get_model

    assert get_model('histochrome') is HistoChrome
    assert get_model('histochrome-v2') is HistoChromeV2
    assert Pipeline(model='histochrome-v2', device='cpu').stages == ('stain',)
    assert HistoChrome.tile == 832
    assert HistoChromeV2.tile == 512


def test_uint8_adapter_bounds_tile_batches_without_reordering():
    class CaptureNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, images):
            self.batch_sizes.append(len(images))
            return images

    model = HistoChromeV2.__new__(HistoChromeV2)
    model.device = torch.device('cpu')
    model.net = CaptureNet()
    tiles = (torch.arange(10, dtype=torch.uint8) * 17).view(10, 1, 1, 1).expand(10, 512, 512, 3)

    output = model(tiles)

    assert model.net.batch_sizes == [4, 4, 2]
    assert output.shape == (10, 3, 512, 512)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output[:, 0, 0, 0], torch.arange(10) * 17 / 255)
    empty = model(torch.empty((0, 512, 512, 3), dtype=torch.uint8))
    assert empty.shape == (0, 3, 512, 512)
    assert model.net.batch_sizes == [4, 4, 2]


@pytest.mark.parametrize('shape,dtype', [((1, 256, 256, 3), torch.uint8),
                                        ((1, 512, 512, 3), torch.float32)])
def test_uint8_adapter_rejects_incompatible_tiles(shape, dtype):
    model = HistoChromeV2.__new__(HistoChromeV2)
    model.device = torch.device('cpu')
    with pytest.raises(ValueError, match='uint8 RGB tiles'):
        model(torch.zeros(shape, dtype=dtype))


def test_autocast_support_uses_requested_cuda_device_and_restores_selection(monkeypatch):
    from himico.models.histochrome_v2 import _autocast_dtype

    current = {'index': 0}
    selected = []
    queried = []

    @contextmanager
    def select_device(device):
        previous = current['index']
        current['index'] = device.index
        selected.append(device.index)
        try:
            yield
        finally:
            current['index'] = previous

    def bf16_supported():
        queried.append(current['index'])
        return current['index'] == 1

    monkeypatch.setattr(torch.cuda, 'device', select_device)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', bf16_supported)

    assert _autocast_dtype(torch.device('cuda:1')) == torch.bfloat16
    assert current['index'] == 0
    assert _autocast_dtype(torch.device('cuda:0')) is None
    assert current['index'] == 0
    assert _autocast_dtype(torch.device('cpu')) is None
    assert selected == queried == [1, 0]


@pytest.fixture
def local_export(tmp_path, monkeypatch):
    """Use the real export reader with a tiny generator and no foundation download."""
    from safetensors.torch import save_file
    from himico.models import histochrome_v2

    class TinyGenerator(nn.Module):
        num_classes = 2

        def __init__(self, **kwargs):
            super().__init__()
            self.scale = nn.Parameter(torch.zeros(()))

    config = {
        'format': 'unistainnet', 'format_version': 1, 'foundation_adapter': None,
        'hparams': {
            'num_classes': 2, 'class_dim': 64, 'uni_dim': 1536, 'input_skip': True,
            'edge_encoder': 'v2', 'edge_base_ch': 32, 'uni_spatial_size': 32,
            'image_size': 512, 'uni_spade_at_512': False, 'foundation_model': 'uni2-h',
            'lora_rank': 0, 'null_class': 1,
        },
        'inference': {'read_mpp': 0.5, 'label': 0, 'guidance_scale': 1.0},
    }
    config_path = tmp_path / 'config.json'
    weights_path = tmp_path / 'model.safetensors'
    config_path.write_text(json.dumps(config))
    save_file({'generator.scale': torch.tensor(2.5)}, str(weights_path))
    paths = {histochrome_v2.CONFIG_KEY: config_path, histochrome_v2.WEIGHTS_KEY: weights_path}
    monkeypatch.setattr(histochrome_v2.weights, 'resolve', lambda key, folder: paths[key])
    monkeypatch.setattr(histochrome_v2, 'SPADEUNetGenerator', TinyGenerator)
    monkeypatch.setattr(histochrome_v2, '_load_encoder', lambda folder: nn.Identity())
    return config, config_path, weights_path


def test_local_export_restores_prefixed_generator_weights(local_export):
    model = HistoChromeV2(torch.device('cpu'), weights_dir='local-weights')

    assert model.net.generator.scale.item() == 2.5
    assert not model.net.training
    assert not model.net.generator.scale.requires_grad
    assert model.tile == 512 and model.mpp == 0.5


def test_local_export_rejects_mismatched_generator_weights(local_export):
    from safetensors.torch import save_file

    _, _, weights_path = local_export
    save_file({'generator.unexpected': torch.tensor(2.5)}, str(weights_path))
    with pytest.raises(RuntimeError, match='state_dict'):
        HistoChromeV2(torch.device('cpu'))


def test_local_export_rejects_unrestored_foundation_adapters(local_export):
    config, config_path, _ = local_export
    config['hparams']['lora_rank'] = 4
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match='LoRA'):
        HistoChromeV2(torch.device('cpu'))


def test_virtual_stain_verification_uses_model_tile_size(monkeypatch):
    from himico import registry
    from himico.support import _verify_virtual_stain

    shapes = []

    class FixedSizeStainer:
        tile = 512

        def __init__(self, device, weights_dir):
            pass

        def __call__(self, tiles):
            shapes.append(tuple(tiles.shape))
            assert tiles.shape == (1, 512, 512, 3)
            return torch.zeros(1, 3, 512, 512)

    monkeypatch.setattr(registry, 'get_model', lambda name: FixedSizeStainer)
    result = _verify_virtual_stain('histochrome-v2', torch.device('cpu'), None)

    assert result[0][1], result
    assert shapes == [(1, 512, 512, 3), (1, 512, 512, 3)]
