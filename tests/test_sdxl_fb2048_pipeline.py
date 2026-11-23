from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = REPO_ROOT / "src/generation/run_sdxl_fb2048_pipeline.py"
CONTROLLED_PATH = REPO_ROOT / "src/generation/generate_sdxl_fb2048_controlled_retries.py"


def load_pipeline():
    spec = importlib.util.spec_from_file_location("sdxl_fb2048_test", PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import SDXL-FB2048 pipeline")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_controlled():
    spec = importlib.util.spec_from_file_location("sdxl_fb2048_controlled_test", CONTROLLED_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import controlled SDXL-FB2048 pipeline")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PipelineStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fb = load_pipeline()
        cls.config = cls.fb.load_yaml(REPO_ROOT / "configs/generation/sdxl_fb2048_v2.yaml")
        cls.scenes = cls.fb.load_yaml(REPO_ROOT / "configs/generation/genai_scene_policy_v1.yaml")

    def test_production_foreground_prompts_are_unique(self) -> None:
        prompts = []
        for class_id in range(16):
            count = (self.config["production"]["aerosol_foreground_candidates"]
                     if class_id == 11 else self.config["production"]["foreground_candidates_per_class"])
            prompts.extend(self.fb.foreground_prompt(self.config, class_id, attempt)
                           for attempt in range(count))
        self.assertEqual(2592, len(prompts))
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_foreground_negatives_are_class_specific_and_routes_partition_classes(self) -> None:
        negatives = [self.fb.foreground_negative_prompt(self.config, class_id)
                     for class_id in range(16)]
        self.assertEqual(16, len(set(negatives)))
        constraints = self.config["foreground_generation"]["class_constraints"].values()
        self.assertTrue(all(" no " not in f" {value.lower()} " for value in constraints))
        routes = self.config["foreground_generation"]["generation_routes"]
        routed = [int(class_id) for class_ids in routes.values() for class_id in class_ids]
        self.assertEqual(list(range(16)), sorted(routed))

    def test_controlled_retry_has_geometry_and_prompt_for_each_target_class(self) -> None:
        controlled = load_controlled()
        retry = self.config["foreground_generation"]["controlled_retry"]
        configured = set(retry["class_ids"])
        self.assertEqual(configured, set(retry["identity_prompts"]))
        self.assertEqual(configured, set(retry["controlnet_conditioning_scale_by_class"]))
        self.assertTrue(configured.issubset(controlled.DRAWERS))
        for class_id in configured:
            self.assertIn("one", retry["identity_prompts"][class_id].lower())
            self.assertLessEqual(retry["controlnet_conditioning_scale_by_class"][class_id], 0.70)
            control = controlled.make_control(class_id, 0, (1024, 1024))
            self.assertEqual((1024, 1024), control.size)
            extrema = control.convert("L").getextrema()
            self.assertEqual((0, 255), extrema)

    def test_saw_blade_teeth_and_battery_label_are_in_synthetic_control(self) -> None:
        import numpy as np

        controlled = load_controlled()
        saw = np.zeros((1024, 1024), dtype=np.uint8)
        battery = np.zeros((1024, 1024), dtype=np.uint8)
        controlled.draw_hacksaw(saw)
        controlled.draw_battery(battery)
        self.assertGreater(np.count_nonzero(saw[671:681, 265:730]), 100)
        self.assertGreater(len(np.unique(battery[410:672, 412:613])), 2)

    def test_failed_control_fallback_plan_targets_strict_text_classes(self) -> None:
        settings = self.config["foreground_generation"]
        plan = settings["focused_retry_plans"]["failed_control_text_fallback"]
        self.assertEqual("ready", plan["status"])
        self.assertEqual("foregrounds", plan["pool"])
        self.assertEqual({3, 8, 12}, set(plan["class_ids"]))
        self.assertTrue(set(plan["class_ids"]).issubset(
            settings["generation_routes"]["text_to_image_strict_review"]
        ))

    def test_segment_repair_reuses_only_unchanged_source_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rgba = root / "source.png", root / "rgba.png"
            Image.new("RGB", (8, 8), (100, 120, 140)).save(source)
            Image.new("RGBA", (8, 8), (100, 120, 140, 255)).save(rgba)
            record = {"source_path": str(source), "rgba_path": str(rgba)}
            source_row = {"image_path": str(source), "sha256": self.fb.sha256(source)}
            self.assertTrue(self.fb.segmented_source_matches(record, source_row))
            Image.new("RGB", (8, 8), (110, 120, 140)).save(source)
            self.assertFalse(self.fb.segmented_source_matches(record, source_row))

    def test_segment_repair_preserves_fifteen_reviews_and_leaves_new_phone_pending(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "segmented_foregrounds"
            (output / "rgba").mkdir(parents=True)
            (output / "masks").mkdir()
            selected, previous = [], []
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 8:24] = 1
            for class_id in range(16):
                old_id = f"fg_c{class_id:02d}_old"
                candidate_id = "fg_c14_new" if class_id == 14 else old_id
                image_path = root / f"{candidate_id}.png"
                rgb = Image.new("RGB", (32, 32), (class_id * 12, 80, 140))
                rgb.save(image_path)
                selected.append({"candidate_id": candidate_id, "class_id": class_id,
                                 "class_name": f"Class {class_id}", "image_path": str(image_path),
                                 "sha256": self.fb.sha256(image_path)})
                rgba_path, mask_path = output / "rgba" / f"{old_id}.png", output / "masks" / f"{old_id}.png"
                Image.fromarray(np.dstack((np.asarray(rgb), mask * 255))).save(rgba_path)
                Image.fromarray(mask * 255).save(mask_path)
                previous.append({"candidate_id": old_id, "class_id": class_id,
                                 "class_name": f"Class {class_id}", "image_path": str(rgba_path),
                                 "source_path": str(image_path), "source_sha256": self.fb.sha256(image_path),
                                 "rgba_path": str(rgba_path), "mask_path": str(mask_path),
                                 "rgba_sha256": self.fb.sha256(rgba_path), "mask_sha256": self.fb.sha256(mask_path),
                                 "automatic_geometry_valid": True,
                                 "sam_text_prompt": self.config["segmentation"]["class_text_prompts"][class_id]})
            manifest_path, review_path = output / "manifest.json", output / "review.csv"
            manifest_path.write_text(json.dumps({"records": previous}), encoding="utf-8")
            self.fb.write_review(review_path, previous, "mask_and_rgba")
            with review_path.open(newline="", encoding="utf-8") as handle:
                prior_reviews = list(csv.DictReader(handle))
            for row in prior_reviews:
                row.update(review_status="accepted", mask_correct="yes", review_reason="prior_visual_review")
            with review_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fb.REVIEW_FIELDS)
                writer.writeheader(); writer.writerows(prior_reviews)

            processor = MagicMock()
            processor.return_value.to.return_value = inputs = MagicMock()
            inputs.get.return_value = self.fb.torch.tensor([[32, 32]])
            processor.post_process_instance_segmentation.return_value = [
                {"masks": np.array([mask]), "scores": [0.99]},
            ]
            model = MagicMock()
            sam_model, sam_processor = MagicMock(), MagicMock()
            sam_model.from_pretrained.return_value.to.return_value.eval.return_value = model
            sam_processor.from_pretrained.return_value = processor
            config = dict(self.config, _config_sha256="test-config", _models_sha256="test-models")
            with (patch.dict("sys.modules", {"transformers": SimpleNamespace(
                    Sam3Model=sam_model, Sam3Processor=sam_processor)}),
                  patch.object(self.fb, "REPO_ROOT", root),
                  patch.object(self.fb, "accepted_records", side_effect=[selected, previous]),
                  patch.object(self.fb, "git_state", return_value={"revision": "test", "dirty": False}),
                  patch.object(self.fb.torch.cuda, "is_available", return_value=True),
                  patch.object(self.fb.torch.cuda, "device_count", return_value=1),
                  patch.object(self.fb, "release")):
                self.fb.segment_foregrounds(config, {"accepted_foregrounds_per_class": 1}, root, 0, True)

            model.assert_called_once()
            with review_path.open(newline="", encoding="utf-8") as handle:
                reviews = {row["candidate_id"]: row for row in csv.DictReader(handle)}
            self.assertEqual(16, len(reviews))
            self.assertNotIn("fg_c14_old", reviews)
            self.assertEqual("pending", reviews["fg_c14_new"]["review_status"])
            self.assertEqual("", reviews["fg_c14_new"]["mask_correct"])
            for old_review, record in zip(prior_reviews, previous):
                if old_review["class_id"] == "14":
                    continue
                self.assertEqual(old_review, reviews[old_review["candidate_id"]])
                self.assertEqual(record["mask_sha256"], self.fb.sha256(Path(record["mask_path"])))
                self.assertEqual(record["rgba_sha256"], self.fb.sha256(Path(record["rgba_path"])))
            with Image.open(output / "review_sheets/fg_c14_new.jpg") as preview:
                self.assertEqual((1152, 432), preview.size)

    def test_planned_placement_fits_flat_object_and_anchors_upright_base(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bg_path, fg_path = root / "bg.png", root / "fg.png"
            Image.new("RGB", (200, 200), "gray").save(bg_path)
            Image.new("RGBA", (100, 180), (200, 10, 20, 255)).save(fg_path)
            bg = {"candidate_id": "bg", "image_path": str(bg_path), "sha256": self.fb.sha256(bg_path)}
            fg = {"candidate_id": "fg", "class_id": 0, "rgba_path": str(fg_path), "rgba_sha256": self.fb.sha256(fg_path)}
            row = {"class_id": 0, "background_id": "bg", "background_id_sha256": bg["sha256"],
                   "foreground_id": "fg", "foreground_id_sha256": fg["rgba_sha256"],
                   "support_xyxy": [.2, .6, .8, .8], "mode": "flat", "rotation": 0,
                   "projection": 1, "width_fraction": .7, "height_fraction": .4}
            config = dict(self.config, output_size=[200, 200], _placement_plan={"placements": [row]})
            _, mask, _, _, _, support = self.fb.planned_composite(config, bg, fg)
            x1, y1, x2, y2 = mask.getbbox()
            self.assertTrue(support[0] <= x1 < x2 <= support[2])
            self.assertTrue(support[1] <= y1 < y2 <= support[3])
            row["mode"] = "upright"
            _, mask, _, _, _, support = self.fb.planned_composite(config, bg, fg)
            self.assertEqual((support[1] + support[3]) // 2, mask.getbbox()[3])
            row["foreground_id_sha256"] = "stale"
            with self.assertRaisesRegex(ValueError, "source changed"):
                self.fb.planned_composite(config, bg, fg)
            row["foreground_id_sha256"] = fg["rgba_sha256"]
            Image.new("RGBA", (100, 180), "blue").save(fg_path)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self.fb.planned_composite(config, bg, fg)

    def test_placement_plan_rejects_traversal_and_missing_classes(self) -> None:
        source = REPO_ROOT / "configs/generation/fb2048_pilot_placement_v3.yaml"
        plan = self.fb.load_placement_plan(source)
        self.assertEqual("final_placement_v3", self.fb.final_output({"_placement_plan": plan}, Path("pilot")).name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            plan["output_name"] = "final_../other"
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "output_name"):
                self.fb.load_placement_plan(path)
            plan["output_name"] = "final_test"
            plan["placements"].pop()
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "every class"):
                self.fb.load_placement_plan(path)

    def test_tabletop_projection_preserves_alpha_and_foreshortens_saw(self) -> None:
        source = Image.new("RGBA", (100, 80), (120, 120, 120, 255))
        projected = self.fb.project_cutout_to_tabletop(source, 0.35)
        self.assertEqual(100, projected.width)
        self.assertLess(projected.height, 40)
        self.assertIsNotNone(projected.getchannel("A").getbbox())

    def test_pilot_foregrounds_cover_every_variation_axis(self) -> None:
        counts = self.fb.validate_config(self.config, self.scenes, "pilot")
        schedule = self.fb.foreground_schedule(self.config, counts, "pilot")
        settings = self.config["foreground_generation"]
        viewpoints = len(settings["viewpoint_profiles"])
        conditions = len(settings["condition_profiles"])
        variants_by_class = {
            int(key): value for key, value in settings["class_variants"].items()
        }
        self.assertEqual(16 * 8, len(schedule))
        self.assertEqual(len(schedule), len(set(schedule)))
        prompts = [self.fb.foreground_prompt(self.config, class_id, attempt)
                   for class_id, attempt in schedule]
        self.assertEqual(len(prompts), len(set(prompts)))
        for class_id in range(16):
            attempts = [attempt for scheduled_class, attempt in schedule
                        if scheduled_class == class_id]
            variants = len(variants_by_class[class_id])
            self.assertEqual(len(attempts), len(set(attempts)))
            self.assertEqual(set(range(viewpoints)), {
                attempt % viewpoints for attempt in attempts
            })
            self.assertEqual(set(range(variants)), {
                (attempt // viewpoints) % variants for attempt in attempts
            })
            self.assertEqual(set(range(conditions)), {
                (attempt // (viewpoints * variants)) % conditions for attempt in attempts
            })

    def test_pilot_covers_every_assigned_scene(self) -> None:
        count = int(self.config["pilot"]["background_candidates"])
        per_class = count // 16
        assignments = {int(key): value for key, value in self.scenes["class_to_scene_families"].items()}
        self.assertTrue(all(per_class >= len(scene_names) for scene_names in assignments.values()))
        self.assertEqual(count, len(self.fb.scheduled_background_conditionings(
            self.config, self.scenes, count,
        )))

    def test_production_background_schedule_covers_independent_axes(self) -> None:
        count = int(self.config["production"]["background_candidates"])
        self.fb.require_background_schedule_diversity(self.config, self.scenes, count)
        altered = dict(self.config)
        altered["background_generation"] = dict(self.config["background_generation"])
        altered["background_generation"]["support_profiles"] = [
            self.config["background_generation"]["support_profiles"][0]
        ]
        with self.assertRaisesRegex(ValueError, "collapses"):
            self.fb.require_background_schedule_diversity(altered, self.scenes, count)

    def test_backgrounds_require_accepted_segmented_foregrounds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                self.fb.require_foreground_gate_before_backgrounds(
                    self.config, self.fb.validate_config(self.config, self.scenes, "pilot"),
                    Path(directory),
                )

    def test_resume_requires_matching_generation_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            first = {"seed": 1, "prompt": "first"}
            self.fb.save_image_atomic(Image.new("RGB", (32, 32), "white"), path, first)
            self.assertTrue(self.fb.verified_existing_image(path, (32, 32), first))
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                self.fb.verified_existing_image(path, (32, 32), {"seed": 2, "prompt": "second"})

    def test_manual_checks_and_automatic_person_rejection_are_hard_gates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "image.png"
            Image.new("RGB", (32, 32), "white").save(image_path)
            record = {
                "candidate_id": "fg_0", "image_path": str(image_path),
                "auto_person_detected": False,
            }
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
            review = root / "review.csv"
            row = {field: "" for field in self.fb.REVIEW_FIELDS}
            row.update({"candidate_id": "fg_0", "image_path": str(image_path),
                        "review_status": "accepted", "identity_correct": "yes"})
            with review.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fb.REVIEW_FIELDS)
                writer.writeheader(); writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "lacks required yes checks"):
                self.fb.accepted_records(manifest, review, ["identity_correct", "no_human"])

            row["no_human"] = "yes"
            record["auto_person_detected"] = True
            manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
            with review.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fb.REVIEW_FIELDS)
                writer.writeheader(); writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "cannot override automatic person rejection"):
                self.fb.accepted_records(manifest, review, ["identity_correct", "no_human"])

    def test_review_cannot_change_manifest_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            review = root / "review.csv"
            record = {"candidate_id": "fg_0", "class_id": 2,
                      "class_name": "Scissors", "scene_name": "", "image_path": "original.png"}
            manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
            row = {field: "" for field in self.fb.REVIEW_FIELDS}
            row.update({"candidate_id": "fg_0", "class_id": "2", "class_name": "Scissors",
                        "image_path": "other.png", "review_status": "pending"})
            with review.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fb.REVIEW_FIELDS)
                writer.writeheader(); writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "metadata differs from manifest"):
                self.fb.accepted_records(manifest, review)

    def test_segmented_review_uses_rgba_manifest_image_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, review = root / "manifest.json", root / "review.csv"
            record = {"candidate_id": "fg_0", "class_id": 2,
                      "class_name": "Scissors", "image_path": "rgba/fg_0.png"}
            manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
            row = {field: "" for field in self.fb.REVIEW_FIELDS}
            row.update({"candidate_id": "fg_0", "class_id": "2", "class_name": "Scissors",
                        "image_path": "rgba/fg_0.png", "review_status": "accepted",
                        "mask_correct": "yes"})
            with review.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fb.REVIEW_FIELDS)
                writer.writeheader(); writer.writerow(row)
            self.assertEqual(1, len(self.fb.accepted_records(manifest, review, ["mask_correct"])))

    def test_reviewed_support_region_is_validated(self) -> None:
        row = {"candidate_id": "bg_0", "review": {
            "support_x1": "0.2", "support_y1": "0.5",
            "support_x2": "0.8", "support_y2": "0.7",
        }}
        self.assertEqual((200, 500, 800, 700), self.fb.reviewed_support_bbox(row, 1000, 1000))
        row["review"]["support_x2"] = "1.2"
        with self.assertRaisesRegex(ValueError, "Invalid normalized support box"):
            self.fb.reviewed_support_bbox(row, 1000, 1000)

    def test_nested_manifests_require_balanced_prefixes(self) -> None:
        records = [
            {"candidate_id": f"final_{index:03d}", "class_id": index % 16}
            for index in range(32)
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.fb.write_nested_manifests(output, records, [16, 32])
            manifest = json.loads((output / "subsets/fb_16.json").read_text(encoding="utf-8"))
            self.assertEqual(16, manifest["images"])
            self.assertEqual(1, manifest["images_per_class"])

        unbalanced = sorted(records, key=lambda row: row["class_id"])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not class-balanced"):
                self.fb.write_nested_manifests(Path(directory), unbalanced, [16])


if __name__ == "__main__":
    unittest.main()
