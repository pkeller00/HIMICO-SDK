"""Output resolution configuration and resume safety, without model weights."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from himico import Cohort, ConfigMismatch, Pipeline
from himico.config import PipelineConfig


@pytest.mark.parametrize('value,expected', [(None, None), ('native', 'native'),
                                          (' Native ', 'native'), (0.25, 0.25), ('0.5', 0.5)])
def test_save_resolution_config_roundtrip(tmp_path, value, expected):
    config = PipelineConfig(save_mpp=value)
    path = tmp_path / 'settings.yaml'
    config.to_yaml(path)
    assert PipelineConfig.from_yaml(path).save_mpp == expected


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True, 'unknown', [0.25, 0.5]])
def test_invalid_output_resolution_rejected(value):
    with pytest.raises(ValueError, match='finite positive'):
        PipelineConfig(save_mpp=value)


def test_changed_save_resolution_requires_new_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr('himico.pipeline._environment', lambda: {})
    (tmp_path / 'slide.svs').write_bytes(b'synthetic')
    cohort = Cohort.from_folder(tmp_path)
    pipe = Pipeline(model='histochrome-v2', device='cpu', output=str(tmp_path / 'workspace'))
    pipe._prepare(cohort)

    # Workspaces written before save_mpp existed still use the model resolution.
    path = pipe.workspace / 'config.yaml'
    previous = yaml.safe_load(path.read_text())
    previous.pop('save_mpp')
    path.write_text(yaml.safe_dump(previous))
    Pipeline.from_workspace(pipe.workspace)._prepare(cohort)

    with pytest.raises(ConfigMismatch, match='save_mpp'):
        Pipeline.from_workspace(pipe.workspace, save_mpp='native')._prepare(cohort)
    with pytest.raises(ConfigMismatch, match='save_mpp'):
        Pipeline.from_workspace(pipe.workspace, save_mpp=0.25)._prepare(cohort)


def test_numeric_string_is_same_cached_resolution(tmp_path, monkeypatch):
    monkeypatch.setattr('himico.pipeline._environment', lambda: {})
    (tmp_path / 'slide.svs').write_bytes(b'synthetic')
    cohort = Cohort.from_folder(tmp_path)
    pipe = Pipeline(model='histochrome-v2', device='cpu', output=str(tmp_path / 'workspace'), save_mpp=0.25)
    pipe._prepare(cohort)
    Pipeline.from_workspace(pipe.workspace, save_mpp='0.25')._prepare(cohort)


@pytest.mark.parametrize('value,expected', [('native', 'native'), ('0.25', 0.25)])
def test_cli_forwards_output_resolution(monkeypatch, tmp_path, value, expected):
    from himico import cli

    captured = {}

    class FakePipeline:
        workspace = Path(tmp_path)

        def __init__(self, config, **overrides):
            captured.update(overrides)

        def run(self, cohort, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr('himico.pipeline.Pipeline', FakePipeline)
    monkeypatch.setattr(cli, '_cohort', lambda args: object())
    cli.main(['run', '--model', 'histochrome-v2', '--slides', str(tmp_path), '--save-mpp', value])
    assert captured['save_mpp'] == expected


def test_cli_invalid_output_resolution_has_clear_error(capsys):
    from himico.cli import main

    with pytest.raises(SystemExit) as error:
        main(['run', '--model', 'histochrome-v2', '--slides', '/unused', '--save-mpp', 'nan'])
    assert error.value.code == 2
    assert 'finite positive number' in capsys.readouterr().err


def test_output_resolution_not_silently_ignored_for_risk_model():
    with pytest.raises(ValueError, match='only supported for virtual-staining'):
        Pipeline(model='insight-crc', device='cpu', save_mpp='native')
