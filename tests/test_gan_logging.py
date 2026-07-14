import importlib
import os
import sys
import types

import pytest
import torch

from krea2.training.gan_logging import (
    WandbLogger,
    load_wandb_api_key,
    split_wandb_project,
)


class FakeRun:
    def __init__(self, run_id):
        self.id = run_id
        self.logs = []
        self.finished = None

    def log(self, values, **kwargs):
        self.logs.append((values, kwargs))

    def finish(self, **kwargs):
        self.finished = kwargs


class FakeImage:
    def __init__(self, image, caption):
        self.image = image
        self.caption = caption


class FakeTable:
    def __init__(self, *, columns, data):
        self.columns = columns
        self.data = data


def fake_wandb_module():
    module = types.ModuleType("wandb")
    module.init_calls = []

    def init(**kwargs):
        module.init_calls.append(kwargs)
        module.run = FakeRun(kwargs.get("id", "new-run-id"))
        return module.run

    module.init = init
    module.Image = FakeImage
    module.Table = FakeTable
    return module


def test_disabled_and_non_main_loggers_never_import_wandb(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_KEY=should-not-be-read\n")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    original = importlib.import_module

    def guarded_import(name, *args, **kwargs):
        if name == "wandb":
            raise AssertionError("wandb must be lazy")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded_import)
    disabled = WandbLogger(mode="disabled", rank=0, env_file=env_file)
    worker = WandbLogger(mode="online", rank=3, env_file=env_file)
    disabled.log_scalars({"not/a/scalar": torch.ones(2)}, step=1)
    worker.log_validation([], prompts=[], seeds=[], step=1)
    assert not disabled.enabled
    assert not worker.enabled
    assert "WANDB_API_KEY" not in os.environ


def test_online_logger_resumes_and_logs_scalars_and_eighteen_images(
    monkeypatch, tmp_path
):
    fake_wandb = fake_wandb_module()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("# local secret\nWANDB_KEY='secret-value'\n")

    logger = WandbLogger(
        rank=0,
        mode="online",
        project="konakona/diffusiongan",
        config={"steps": 28},
        run_id="saved-run",
        env_file=env_file,
        name="pilot",
        output_dir=tmp_path,
        tags=["gan", "pilot"],
    )
    assert logger.enabled
    assert logger.run_id == "saved-run"
    assert os.environ["WANDB_API_KEY"] == "secret-value"
    init = fake_wandb.init_calls[0]
    assert init["entity"] == "konakona"
    assert init["project"] == "diffusiongan"
    assert init["mode"] == "online"
    assert init["id"] == "saved-run"
    assert init["resume"] == "must"
    assert init["config"] == {"steps": 28}
    assert "secret-value" not in repr(init)

    logger.log_scalars(
        {"loss/generator": torch.tensor(1.25), "step/g": 4, "skip": None},
        step=20,
        commit=False,
    )
    scalars, scalar_kwargs = fake_wandb.run.logs[0]
    assert scalars == {"loss/generator": 1.25, "step/g": 4}
    assert scalar_kwargs == {"step": 20, "commit": False}

    images = [f"validation-{index}.png" for index in range(18)]
    prompts = [f"prompt {index}" for index in range(18)]
    seeds = [100 + index for index in range(18)]
    ranks = [index % 6 for index in range(18)]
    logger.log_validation(
        images,
        prompts=prompts,
        seeds=seeds,
        ranks=ranks,
        step=100,
    )
    logged, kwargs = fake_wandb.run.logs[1]
    table = logged["validation/images"]
    assert table.columns == ["step", "rank", "seed", "prompt", "image"]
    assert len(table.data) == 18
    assert table.data[17][:4] == [100, 5, 117, "prompt 17"]
    assert table.data[17][4].caption == "rank=5 seed=117 | prompt 17"
    assert kwargs == {"step": 100, "commit": True}

    run = fake_wandb.run
    logger.finish(exit_code=3)
    assert run.finished == {"exit_code": 3}
    assert not logger.enabled
    assert logger.run_id == "saved-run"


def test_new_offline_run_omits_resume(monkeypatch, tmp_path):
    fake_wandb = fake_wandb_module()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    logger = WandbLogger(
        mode="offline", project="diffusiongan", env_file=tmp_path / "missing"
    )
    init = fake_wandb.init_calls[0]
    assert init["entity"] is None
    assert init["project"] == "diffusiongan"
    assert init["mode"] == "offline"
    assert "id" not in init
    assert "resume" not in init
    assert logger.run_id == "new-run-id"


def test_env_mapping_and_input_validation(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("export WANDB_KEY=abc123 # comment\n")
    assert load_wandb_api_key(env_file)
    assert os.environ["WANDB_API_KEY"] == "abc123"
    assert split_wandb_project("konakona/diffusiongan") == (
        "konakona",
        "diffusiongan",
    )
    assert split_wandb_project("diffusiongan") == (None, "diffusiongan")
    with pytest.raises(ValueError, match="project"):
        split_wandb_project("too/many/slashes")
    with pytest.raises(ValueError, match="mode"):
        WandbLogger(mode="invalid")


def test_active_logger_validates_scalar_and_validation_shapes(monkeypatch):
    fake_wandb = fake_wandb_module()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    logger = WandbLogger(mode="offline")
    with pytest.raises(ValueError, match="not scalar"):
        logger.log_scalars({"bad": torch.ones(2)}, step=1)
    with pytest.raises(ValueError, match="same non-zero length"):
        logger.log_validation(["one"], prompts=[], seeds=[1], step=1)
