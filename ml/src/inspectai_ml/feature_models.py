"""Frozen pretrained feature baseline and the pinned Anomalib PatchCore model."""

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F

from inspectai_ml.model_config import ModelConfig

if TYPE_CHECKING:
    from inspectai_ml.layout import Reference


@contextmanager
def anomalib_import_warnings() -> Iterator[None]:
    """Ignore deprecated imports of unrelated models in Anomalib 2.9.1."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Importing from timm\.models\.layers is deprecated",
            category=FutureWarning,
            module=r"timm\.models\.layers",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"The anomalib\.models\.components\.dinov2 package",
            category=FutureWarning,
            module=r"anomalib\.models\.image\.dinomaly\.components\.layers",
        )
        yield


def select_device(requested: str) -> torch.device:
    """Select CPU/CUDA explicitly and fail if a requested accelerator is absent."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(
        "cuda"
        if requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
        else "cpu"
    )


class FeatureModel:
    """Compose a shared frozen ResNet-18 with a prototype or PatchCore memory bank.

    The feature-distance baseline stores a mean feature vector at each spatial
    position. It is a simple reference method, not an implementation of PaDiM.
    PatchCore delegates embeddings, k-center coreset selection, nearest neighbors
    and score/map calculation to Anomalib's low-level PyTorch implementation.
    """

    def __init__(self, config: ModelConfig, device: str = "auto") -> None:
        with anomalib_import_warnings():
            from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        self.config = config
        self.device = select_device(device)
        torch.set_num_threads(config.cpu_threads)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        self.model = PatchcoreModel(
            backbone="resnet18",
            layers=["layer2", "layer3"],
            pre_trained=False,
            num_neighbors=config.num_neighbors,
        ).to(self.device)
        self.model.requires_grad_(False)
        self.model.eval()
        self._board_patches: torch.Tensor | None = None
        self.reference: Reference | None = None
        if config.preprocessing != "full":
            from inspectai_ml.board import board_region

            # ResNet-18 layer2 has stride eight. Keep only patch centres on
            # the board or header, for both the memory bank and query.
            if config.uses_reference:
                from inspectai_ml.layout import footprint

                region = footprint(config.preprocessing)
            else:
                region = board_region()
            grid = torch.from_numpy(region[::8, ::8]).to(self.device)
            self._board_patches = grid.bool()
        self.prototype: torch.Tensor | None = None
        self._feature_sum: torch.Tensor | None = None
        self._images_seen = 0
        self._fitted = False

    def load_pretrained(self, path: Path) -> None:
        """Load explicit local torchvision ResNet-18 tensors without network access."""
        from torchvision.models import resnet18

        weights = torch.load(path, map_location="cpu", weights_only=True)
        # Torchvision's BatchNorm loader fills counters absent from legacy weights.
        backbone = resnet18(weights=None)
        backbone.load_state_dict(weights, strict=True)
        weights = backbone.state_dict()
        extractor = self.model.feature_extractor.feature_extractor
        expected = extractor.state_dict()
        missing = set(expected) - set(weights)
        if missing:
            raise ValueError(f"ResNet-18 weights missing {len(missing)} feature keys")
        extractor.load_state_dict({key: weights[key] for key in expected}, strict=True)

    def _normalized(self, batch: torch.Tensor) -> torch.Tensor:
        if (
            batch.ndim != 4
            or batch.shape[0] < 1
            or batch.shape[1:]
            != (
                3,
                self.config.image_size,
                self.config.image_size,
            )
        ):
            raise ValueError("Expected BCHW RGB input with the configured image size")
        if not batch.is_floating_point() or not torch.isfinite(batch).all():
            raise ValueError("Input must contain finite floating point RGB values")
        if batch.min() < 0 or batch.max() > 1:
            raise ValueError("Input RGB values must be in [0, 1]")
        batch = batch.to(self.device, dtype=torch.float32)
        mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (batch - mean) / std

    @torch.inference_mode()
    def add_training_batch(self, batch: torch.Tensor) -> None:
        """Accumulate normal training features without gradients."""
        if self._fitted:
            raise ValueError("A fitted model cannot accept additional training data")
        normalized = self._normalized(batch)
        if self._board_patches is not None:
            self.model.embedding_store.append(self._board_embedding(normalized))
        elif self.config.algorithm == "patchcore":
            self.model.train()
            self.model(normalized)
        else:
            features = self.model.feature_extractor(normalized)
            pooled = {
                key: self.model.feature_pooler(value) for key, value in features.items()
            }
            embeddings = self.model.generate_embedding(pooled)
            total = embeddings.to(dtype=torch.float64).sum(dim=0).cpu()
            self._feature_sum = (
                total if self._feature_sum is None else self._feature_sum + total
            )
        self._images_seen += len(batch)

    def _board_embedding(self, normalized: torch.Tensor) -> torch.Tensor:
        features = self.model.feature_extractor(normalized)
        pooled = {
            key: self.model.feature_pooler(value) for key, value in features.items()
        }
        embedding = self.model.generate_embedding(pooled)
        return embedding.permute(0, 2, 3, 1)[:, self._board_patches].flatten(0, 1)

    def _predict_board(
        self, normalized: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._board_patches is not None
        batch = len(normalized)
        embedding = self._board_embedding(normalized)
        distances, indices = self.model.nearest_neighbors(embedding, n_neighbors=1)
        scores = distances.reshape(batch, -1)
        image = self.model.compute_anomaly_score(
            scores, indices.reshape(batch, -1), embedding
        )
        grid = scores.new_zeros((batch, *self._board_patches.shape))
        grid[:, self._board_patches] = scores
        maps = self.model.anomaly_map_generator(grid[:, None], normalized.shape[-2:])
        return image, maps

    @torch.inference_mode()
    def finish_fit(self) -> None:
        """Finalize the prototype or Anomalib k-center coreset from training normals."""
        if self._fitted or self._images_seen < 1:
            raise ValueError(
                "Model must have new training features before finalization"
            )
        if self.config.algorithm == "patchcore":
            from anomalib.models.components import KCenterGreedy

            embeddings = self.model.embedding_store
            count = sum(len(embedding) for embedding in embeddings)
            if int(count * self.config.coreset_ratio) < self.config.num_neighbors:
                raise ValueError(
                    "Coreset retains fewer patches than configured support neighbors"
                )
            # The 2.9.1 wrapper warns on its own default embeddings argument.
            features = torch.vstack(embeddings)
            embeddings.clear()
            sampler = KCenterGreedy(features, sampling_ratio=self.config.coreset_ratio)
            self.model.memory_bank = sampler.sample_coreset()
        else:
            assert self._feature_sum is not None
            self.prototype = (
                (self._feature_sum / self._images_seen).float().to(self.device)
            )
            self._feature_sum = None
        self.model.eval()
        self._fitted = True

    @torch.inference_mode()
    def predict_raw(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unnormalized image distances and B1HW anomaly maps."""
        if not self._fitted:
            raise ValueError("Model is not fitted")
        normalized = self._normalized(batch)
        if self._board_patches is not None:
            return self._predict_board(normalized)
        if self.config.algorithm == "patchcore":
            output = self.model(normalized)
            return output.pred_score, output.anomaly_map
        assert self.prototype is not None
        features = self.model.feature_extractor(normalized)
        pooled = {
            key: self.model.feature_pooler(value) for key, value in features.items()
        }
        embedding = self.model.generate_embedding(pooled)
        distance = torch.linalg.vector_norm(
            embedding - self.prototype, dim=1, keepdim=True
        )
        scores = distance.flatten(1).amax(dim=1)
        maps = F.interpolate(
            distance,
            size=(self.config.image_size, self.config.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return scores, maps

    def checkpoint(self) -> dict:
        """Return tensor-only learned state, including the frozen feature extractor."""
        if not self._fitted:
            raise ValueError("Cannot save an unfitted model")
        state = {
            key: value.detach().cpu() for key, value in self.model.state_dict().items()
        }
        return {
            "model": state,
            **({"reference": self.reference.state()} if self.reference else {}),
            "prototype": None if self.prototype is None else self.prototype.cpu(),
        }

    def restore(self, checkpoint: dict) -> None:
        """Restore tensor state without downloading pretrained weights."""
        if self.config.uses_reference:
            from inspectai_ml.layout import Reference

            self.reference = Reference.restore(
                self.config.preprocessing, checkpoint["reference"]
            )
        self.model.load_state_dict(checkpoint["model"], strict=True)
        prototype = checkpoint["prototype"]
        self.prototype = None if prototype is None else prototype.to(self.device)
        if self.config.algorithm == "patchcore" and not self.model.memory_bank.numel():
            raise ValueError("Saved PatchCore memory bank is empty")
        if self.config.algorithm == "feature_distance" and self.prototype is None:
            raise ValueError("Saved feature prototype is missing")
        self.model.eval()
        self._fitted = True
