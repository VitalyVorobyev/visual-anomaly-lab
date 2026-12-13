"""The `vg_survey_scenes` adapter — `vision-guidance` survey scenes (`vg-survey-scenes/1`)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from anomaly_lab.datasets.adapters.base import ProgressCallback, default_progress, register
from anomaly_lab.datasets.adapters.support import FileCollector, natural_key
from anomaly_lab.datasets.manifest import (
    Manifest,
    ManifestSample,
    ManifestStats,
)
from anomaly_lab.domain.entities import Label, Subset

VG_SURVEY_SCHEMA = "vg-survey-scenes/1"
FORBIDDEN_SCENE_KEYS = frozenset(
    {
        "pose",
        "table_pose_obj",
        "scene",
        "shape",
        "boundary",
        "truth",
        "distractors",
        "render",
        "seed",
    }
)


class VgSurveyScenesOptions(BaseModel):
    """Options for importing a `vision-guidance` survey scene export (`vg-survey-scenes/1`)."""

    model_config = ConfigDict(frozen=True)

    scenes_file: str = Field(
        default="scenes.json",
        description="Filename or path of the `vg-survey-scenes/1` index (relative to root).",
    )
    include_references: bool = Field(
        default=True,
        description="Also import teach images from `references` as TRAIN samples.",
    )


def _map_split(raw: str | None) -> Subset | None:
    if not raw:
        return None
    norm = raw.strip().lower()
    if norm == "train":
        return Subset.TRAIN
    if norm in ("dev", "val", "valid", "validation"):
        return Subset.VAL
    if norm in ("heldout", "test"):
        return Subset.TEST
    return None


@register
class VgSurveyScenesAdapter:
    """Import truth-free `vision-guidance` survey scenes and teach references."""

    @classmethod
    def name(cls) -> str:
        return "vg_survey_scenes"

    @classmethod
    def summary(cls) -> str:
        return (
            "Import a `vision-guidance` `vg-survey-scenes/1` export (`scenes.json` + frames) "
            "preserving `scene_id`, `target`, and block-mean fingerprints for proposal export."
        )

    @classmethod
    def options_model(cls) -> type[BaseModel]:
        return VgSurveyScenesOptions

    @classmethod
    def scan(
        cls,
        root: Path,
        options: BaseModel,
        *,
        dataset_name: str,
        progress: ProgressCallback | None = None,
    ) -> Manifest:
        if not isinstance(options, VgSurveyScenesOptions):
            options = VgSurveyScenesOptions.model_validate(options.model_dump())
        report = progress or default_progress()

        idx_candidate = Path(options.scenes_file).expanduser()
        index_path = idx_candidate if idx_candidate.is_absolute() else (root / idx_candidate)
        if not index_path.is_file():
            raise FileNotFoundError(f"vision-guidance scenes index not found: {index_path}")

        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index.get("schema") != VG_SURVEY_SCHEMA:
            raise ValueError(
                f"unexpected survey-scene schema {index.get('schema')!r}; "
                f"expected {VG_SURVEY_SCHEMA!r}"
            )

        leaked_root = FORBIDDEN_SCENE_KEYS & set(index)
        if leaked_root:
            raise ValueError(f"scenes.json carries ground-truth keys: {sorted(leaked_root)}")
        for rec in [*index.get("scenes", []), *index.get("references", [])]:
            leaked = FORBIDDEN_SCENE_KEYS & set(rec)
            if leaked:
                ident = rec.get("id", rec.get("target"))
                raise ValueError(f"record {ident!r} carries ground-truth keys: {sorted(leaked)}")

        base_dir = index_path.parent
        collector = FileCollector(base_dir)
        samples: list[ManifestSample] = []

        scenes = list(index.get("scenes", []))
        refs = list(index.get("references", [])) if options.include_references else []
        total = max(1, len(scenes) + len(refs))
        step = 0

        for scene in scenes:
            step += 1
            scene_id = str(scene["id"])
            report(step / total, f"scanning scene {scene_id}")
            img_path = (base_dir / str(scene["image"])).resolve()
            manifest_img = collector.probe_file(img_path)
            if manifest_img is None:
                continue

            meta = {
                "vg_scene_id": scene_id,
                "vg_target": str(scene.get("target", "primary_workpiece")),
                "vg_block_means": list(scene.get("block_means", [])),
            }
            samples.append(
                ManifestSample(
                    group_key=str(scene.get("split") or "survey"),
                    external_id=scene_id,
                    label=Label.UNLABELED,
                    subset=_map_split(scene.get("split")),
                    notes=json.dumps(meta, separators=(",", ":")),
                    images=[manifest_img],
                )
            )

        for ref in refs:
            step += 1
            target = str(ref.get("target", "target"))
            report(step / total, f"scanning teach ref {target}")
            img_path = (base_dir / str(ref["image"])).resolve()
            manifest_img = collector.probe_file(img_path)
            if manifest_img is None:
                continue
            samples.append(
                ManifestSample(
                    group_key="references",
                    external_id=f"ref_{target}",
                    label=Label.NORMAL,
                    subset=Subset.TRAIN,
                    notes=json.dumps({"vg_reference_target": target}, separators=(",", ":")),
                    images=[manifest_img],
                )
            )

        samples.sort(key=lambda s: natural_key(s.group_key, s.external_id))
        return Manifest(
            adapter=cls.name(),
            options=options.model_dump(),
            dataset_name=dataset_name,
            root_path=str(root.resolve()),
            channels=[],
            samples=samples,
            warnings=collector.warnings(),
            stats=ManifestStats(
                files_seen=collector.seen,
                files_excluded=collector.excluded,
                files_skipped=collector.skipped,
                samples=len(samples),
                images=len(samples),
                masks=0,
            ),
        )
