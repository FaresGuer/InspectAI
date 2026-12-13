"""Exercise the real EfficientAD networks with small synthetic batches."""

import pytest

from inspectai_ml.model_config import ModelConfig

torch = pytest.importorskip("torch", reason="Install the optional ML dependencies")
pytest.importorskip("anomalib", reason="Install the optional ML dependencies")
efficient_ad = pytest.importorskip("inspectai_ml.efficient_ad")
training = pytest.importorskip("inspectai_ml.efficient_ad_training")


def test_efficient_ad_s_optimizer_step_and_offline_checkpoint(tmp_path):
    torch.manual_seed(42)
    config = ModelConfig(algorithm="efficient_ad", batch_size=1)
    scorer = efficient_ad.EfficientAdScorer(config, "cpu")
    images = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    training.normalize_teacher(scorer, images)
    assert (scorer.model.mean_std["std"] > 0).all()
    scorer.model.train()
    scorer.model.teacher.eval()
    before = next(scorer.model.student.parameters()).detach().clone()
    optimizer = torch.optim.Adam(scorer.model.student.parameters(), lr=1e-4)
    loss = sum(scorer.model(images[:1].float() / 255, images[1:].float() / 255))
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, next(scorer.model.student.parameters()))
    assert all(
        parameter.grad is None for parameter in scorer.model.teacher.parameters()
    )
    training.fit_map_scales(scorer, images)
    predictions = scorer.predict_raw(images[:1].float() / 255)
    assert predictions[0].shape == (1,)
    assert predictions[1].shape == (1, 1, 256, 256)
    assert all(
        torch.isfinite(value).all() and (value >= 0).all() for value in predictions
    )
    path = tmp_path / "model.pt"
    torch.save(scorer.checkpoint(), path)
    restored = efficient_ad.EfficientAdScorer(config, "cpu")
    restored.restore(torch.load(path, weights_only=True))
    torch.testing.assert_close(
        predictions, restored.predict_raw(images[:1].float() / 255)
    )
