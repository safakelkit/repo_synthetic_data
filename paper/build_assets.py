"""Rebuild manuscript assets from retained evaluations, without model execution.

Run from any directory with ../env_main/bin/python paper/build_assets.py.
Only files under paper/{tables,figures,evidence} are written.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
DOMAINS = {"clean": "insp_det", "easy": "insp_mot_det_easy", "hard": "insp_mot_det_hard"}
RUNS = [("E000", "Real only", 0, "baseline/E000_results.json")]
for prefix, label, subdir, budgets in [
    ("CP-B", "Cut-paste", "cut_paste", (512, 1024, 1536, 2048)),
    ("SDXL-M", "SDXL mixed", "sdxl/mixed_degradation", (512, 1024, 1536, 2048)),
    ("SDXL-C", "SDXL clean", "sdxl/clean", (512, 2048)),
]:
    for n in budgets:
        run_id = f"{prefix}{n:04d}"
        RUNS.append((run_id, label, n, f"{subdir}/{run_id}_yolo11s_seed0_results.json"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    for name in ("tables", "figures", "evidence"):
        (PAPER / name).mkdir(exist_ok=True)
    rows, per_class, sources = [], [], []
    for run_id, label, n, relative in RUNS:
        path = ROOT / "runs/evaluation" / relative
        result = json.loads(path.read_text())
        assert Path(result["model_path"]).name == "best.pt", run_id
        args_path = ROOT / "runs/train" / Path(result["model_path"]).parent.parent.name / "args.yaml"
        args = yaml.safe_load(args_path.read_text())
        assert (args["epochs"], args["imgsz"], args["batch"], args["seed"],
                args["deterministic"], args["optimizer"]) == (60, 640, 16, 0, True, "AdamW"), run_id
        row = {"run_id": run_id, "method": label, "synthetic_images": n}
        for domain, key in DOMAINS.items():
            dataset = result["datasets"][key]
            settings = dataset["evaluation_settings"]
            assert dataset["split"] == "test", run_id
            assert (settings["imgsz"], settings["conf"], settings["iou"], settings["max_det"]) == (640, 0.001, 0.7, 300), run_id
            value = dataset["overall"]["map50_95"]
            assert value is not None and 0 <= value <= 1, (run_id, domain)
            row[f"{domain}_map50_95"] = value
            for metric in dataset["per_class"]:
                if domain == "hard" and metric["class_id"] == 0:
                    assert metric["map50_95"] is None, (run_id, "missing Lighter AP")
                per_class.append({"run_id": run_id, "domain": domain, **metric})
        rows.append(row)
        sources.append({"run_id": run_id, "path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                        "training_args": str(args_path.relative_to(ROOT)), "training_args_sha256": sha256(args_path)})
    assert len(rows) == 11 and len(per_class) == 528
    baseline = rows[0]
    for row in rows:
        for domain in DOMAINS:
            row[f"{domain}_delta_pp"] = 100 * (row[f"{domain}_map50_95"] - baseline[f"{domain}_map50_95"])

    # The pre-existing combined CSV has nine core runs; include the two
    # clean-only ablations from their original JSON files as well.
    legacy_path = ROOT / "runs/evaluation/comparisons/augmentation_matrix_overall.csv"
    legacy = list(csv.DictReader(legacy_path.open()))
    lookup = {row["run_id"]: row for row in rows}
    assert len(legacy) == 9
    for old in legacy:
        run_id = old["method"] if old["method"] == "E000" else f"{old['method']}{int(old['synthetic_images']):04d}"
        for domain in DOMAINS:
            key = f"{domain}_map50_95"
            assert abs(float(old[key]) - lookup[run_id][key]) < 1e-12

    # Verify the five split inventories directly from the current YAML paths.
    specifications = [
        ("INSP-DET train", "data_insp.yaml", "train", "Training", 2215, 4435),
        ("INSP-DET validation", "data_insp.yaml", "val", "Checkpoint selection", 276, 530),
        ("INSP-DET test", "data_insp.yaml", "test", "Clean reporting", 278, 546),
        ("INSP-MOT-DET easy", "data_insp_mot_easy.yaml", "test", "Target reporting", 352, 750),
        ("INSP-MOT-DET hard", "data_insp_mot_hard.yaml", "test", "Target reporting", 457, 1172),
    ]
    inventory = []
    for name, config_name, split, role, expected_images, expected_boxes in specifications:
        config_path = ROOT / "configs" / config_name
        config = yaml.safe_load(config_path.read_text())
        images_path = (config_path.parent / config[split]).resolve()
        labels_path = Path(*("labels" if part == "images" else part for part in images_path.parts))
        image_paths = sorted(p for p in images_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        label_paths = sorted(labels_path.glob("*.txt"))
        assert {p.stem for p in image_paths} == {p.stem for p in label_paths}, name
        boxes = sum(len(p.read_text().splitlines()) for p in label_paths)
        assert (len(image_paths), boxes) == (expected_images, expected_boxes), name
        inventory.append({"name": name, "role": role, "images": len(image_paths), "boxes": boxes})
    dataset_lines = [
        r"\begin{table}[t]", r"\caption{Verified dataset inventory.}",
        r"\label{tab:datasets}", r"\centering", r"\footnotesize",
        r"\begin{tabular}{lrr}", r"\toprule", r"Split & Images & Boxes \\", r"\midrule",
    ]
    for entry in inventory:
        dataset_lines.append(f"{entry['name']} & {entry['images']:,} & {entry['boxes']:,} " + r"\\")
    dataset_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (PAPER / "tables/datasets.tex").write_text("\n".join(dataset_lines) + "\n")

    maxima = {d: max(r[f"{d}_map50_95"] for r in rows) for d in DOMAINS}
    table_lines = [
        r"\begin{table*}[t]",
        r"\caption{All completed experiments: mAP$_{50:95}$ on a 0--100 scale and changes from E000 in percentage points (pp). Bold marks the highest observed score per domain. One detector seed; no significance claim.}",
        r"\label{tab:main_results}", r"\centering", r"\small",
        r"\begin{tabular}{lr rr rr rr}", r"\toprule",
        r"Run & Synthetic & Clean & $\Delta$ (pp) & Easy & $\Delta$ (pp) & Hard & $\Delta$ (pp) \\",
        r"\midrule",
    ]
    for index, row in enumerate(rows):
        if index in (1, 5, 9):
            table_lines.append(r"\midrule")
        values = [row["run_id"], f"{row['synthetic_images']:,}"]
        for domain in DOMAINS:
            score = row[f"{domain}_map50_95"]
            rendered = f"{100 * score:.2f}"
            if score == maxima[domain]:
                rendered = r"\textbf{" + rendered + "}"
            values.extend([rendered, "---" if index == 0 else f"{row[f'{domain}_delta_pp']:+.2f}"])
        table_lines.append(" & ".join(values) + r" \\")
    table_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (PAPER / "tables/main_results.tex").write_text("\n".join(table_lines) + "\n")

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.65))
    for ax, (domain, title) in zip(axes, [("clean", "(a) Clean"), ("easy", "(b) Easy"), ("hard", "(c) Hard")]):
        for prefix, color, marker, label in [("CP-B", "#0072B2", "o", "Cut-paste (mixed)"),
                                            ("SDXL-M", "#D55E00", "s", "SDXL (mixed)")]:
            subset = [r for r in rows if r["run_id"].startswith(prefix)]
            ax.plot([r["synthetic_images"] for r in subset], [100*r[f"{domain}_map50_95"] for r in subset],
                    color=color, marker=marker, linewidth=1.2, markersize=3.8, label=label)
        subset = [r for r in rows if r["run_id"].startswith("SDXL-C")]
        ax.scatter([r["synthetic_images"] for r in subset], [100*r[f"{domain}_map50_95"] for r in subset],
                   facecolors="none", edgecolors="#009E73", marker="D", s=26, linewidths=1.1,
                   zorder=4, label="SDXL (clean only)")
        ax.axhline(100*baseline[f"{domain}_map50_95"], color="#555555", linestyle="--", linewidth=0.9, label="Real only")
        ax.set_title(title)
        ax.set_xlabel("Synthetic images")
        ax.set_xticks([512, 1024, 1536, 2048])
        ax.set_xlim(430, 2130)
        ax.grid(axis="y", linewidth=0.4, alpha=0.3)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(r"mAP$_{50:95}$ (0–100)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.7, w_pad=1.1)
    for extension in ("pdf", "png"):
        fig.savefig(PAPER / f"figures/quantity_response.{extension}", dpi=300)
    plt.close(fig)

    bank_path = ROOT / "data/processed/object_bank_sam3/asset_audit_manifest.csv"
    bank = list(csv.DictReader(bank_path.open()))
    assert len(bank) == 2750 and all("/insp-det/train/" in r["source_image"] for r in bank)
    write_csv(PAPER / "evidence/verified_results.csv", rows)
    write_csv(PAPER / "evidence/verified_per_class.csv", per_class)
    audit = {"verified_on": "2026-11-25", "detector_runs": len(rows), "per_class_rows": len(per_class),
             "domains": DOMAINS, "datasets": inventory, "evaluation_sources": sources,
             "legacy_combined_csv": {"path": str(legacy_path.relative_to(ROOT)), "rows": len(legacy), "sha256": sha256(legacy_path)},
             "object_bank": {"assets": len(bank), "all_source_paths_in_training": True, "sha256": sha256(bank_path)},
             "limitations": ["One detector seed", "No LaTeX compiler available in this environment",
                             "Historical canonical SDXL image files not locally retained",
                             "Input provenance paths verified; raw image pixels not decoded by this script"]}
    (PAPER / "evidence/source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Verified 11 result JSONs, 33 domain scores, 528 class rows, five split inventories, and 2750 training-source asset paths.")
    print("Rebuilt main results, dataset table, quantity-response PDF/PNG, and evidence files under paper/.")


if __name__ == "__main__":
    main()
