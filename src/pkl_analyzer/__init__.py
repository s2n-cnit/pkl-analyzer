import argparse
import pickle
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

FILENAME_PATTERNS = [
    # Main evaluation: <scenario>_<attackers>_<success>_<seed>.pkl (e.g., S2_8_15_0.pkl)
    re.compile(r"^(?P<scenario>S\d+)_(?P<attackers>\d+)_(?P<success>\d+)_(?P<seed>\d+)\.pkl$"),
    # Edge sites evaluation: <attackers>_<success>_<seed>.pkl (e.g., 8_15_0.pkl)
    re.compile(r"^(?P<attackers>\d+)_(?P<success>\d+)_(?P<seed>\d+)\.pkl$"),
]

LABEL_KEY_HINTS = ("label", "is_attack", "attack", "target", "y_true", "y_test", "y_train", "ground_truth")
NON_SCORE_KEY_HINTS = (
    "label",
    "is_attack",
    "attack",
    "target",
    "y_true",
    "y_test",
    "y_train",
    "seed",
    "time",
    "timestamp",
    "start",
    "end",
    "ip",
    "account",
    "node",
    "site",
    "index",
    "idx",
    "id",
    "param",
    "percentile",
    "threshold",
    "cutoff",
    "cut_off",
)


def parse_filename_metadata(pkl_path: Path, subfolder: str) -> dict[str, Any]:
    """Extract experimental configuration metadata from standard filename conventions."""
    name = pkl_path.name
    meta: dict[str, Any] = {
        "experiment": subfolder if subfolder != "root" else "unknown",
        "scenario": None,
        "attackers": np.nan,
        "success_rate_pct": np.nan,
        "seed": np.nan,
        "dataset_split": "unknown",
    }
    for pattern in FILENAME_PATTERNS:
        m = pattern.match(name)
        if m:
            gd = m.groupdict()
            seed_val = int(gd["seed"])
            meta["scenario"] = gd.get("scenario", "S2_edge")
            meta["attackers"] = int(gd["attackers"])
            meta["success_rate_pct"] = int(gd["success"])
            meta["seed"] = seed_val
            # Seeds 0-99 are test runs; 100-199 are development runs
            if 0 <= seed_val < 100:
                meta["dataset_split"] = "test_seed"
            elif 100 <= seed_val < 200:
                meta["dataset_split"] = "dev_seed"
            break
    return meta


def load_pickle_file(filepath: Path) -> Any:
    """Load a .pkl file using standard pickle with a pandas.read_pickle fallback."""
    try:
        with open(filepath, "rb") as f:
            return pickle.load(f)
    except Exception:
        return pd.read_pickle(filepath)


def is_binary_label_array(arr: np.ndarray, key_path: str) -> bool:
    """Heuristic check for binary ground-truth attack label vectors."""
    key_lower = key_path.lower()
    if any(h in key_lower for h in LABEL_KEY_HINTS):
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and set(np.unique(finite)).issubset({0.0, 1.0}):
            return True
    return False


def is_metadata_array(key_path: str) -> bool:
    """Check whether a field path represents metadata/indices rather than anomaly scores."""
    last_token = key_path.split(".")[-1].lower()
    return any(
        h == last_token or last_token.startswith(h + "_") or last_token.endswith("_" + h) for h in NON_SCORE_KEY_HINTS
    )


def extract_fields_recursive(
    obj: Any,
    prefix: str = "",
    score_fields: dict[str, np.ndarray] | None = None,
    label_fields: dict[str, np.ndarray] | None = None,
    meta_fields: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Recursively traverse a deserialized pickle object and separate:
      - score_fields: numeric score arrays keyed by nested field path
      - label_fields: binary ground-truth arrays (0=legitimate, 1=attack)
      - meta_fields: scalar parameters or categorical identifiers
    """
    if score_fields is None:
        score_fields = {}
    if label_fields is None:
        label_fields = {}
    if meta_fields is None:
        meta_fields = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            next_prefix = f"{prefix}.{k}" if prefix else str(k)
            extract_fields_recursive(v, next_prefix, score_fields, label_fields, meta_fields)
        return score_fields, label_fields, meta_fields

    if isinstance(obj, pd.DataFrame):
        df_labels = None
        for col in obj.columns:
            col_str = str(col)
            if any(h in col_str.lower() for h in LABEL_KEY_HINTS):
                s = pd.to_numeric(obj[col], errors="coerce").to_numpy(dtype=float)
                finite = s[np.isfinite(s)]
                if finite.size > 0 and set(np.unique(finite)).issubset({0.0, 1.0}):
                    df_labels = s
                    label_fields[f"{prefix}.{col_str}" if prefix else col_str] = s

        for col in obj.select_dtypes(include=[np.number]).columns:
            col_str = str(col)
            field_key = f"{prefix}.{col_str}" if prefix else col_str
            arr = pd.to_numeric(obj[col], errors="coerce").to_numpy(dtype=float).ravel()
            if is_binary_label_array(arr, field_key):
                label_fields[field_key] = arr
            elif is_metadata_array(field_key):
                meta_fields[field_key] = arr
            else:
                score_fields[field_key] = arr
                if df_labels is not None:
                    label_fields[f"__aligned_label__{field_key}"] = df_labels
        return score_fields, label_fields, meta_fields

    if isinstance(obj, pd.Series):
        field_key = prefix or "series"
        arr = pd.to_numeric(obj, errors="coerce").to_numpy(dtype=float).ravel()
        if is_binary_label_array(arr, field_key):
            label_fields[field_key] = arr
        elif is_metadata_array(field_key):
            meta_fields[field_key] = arr
        else:
            score_fields[field_key] = arr
        return score_fields, label_fields, meta_fields

    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return score_fields, label_fields, meta_fields
        if all(isinstance(x, (int, float, np.number, bool)) for x in obj):
            arr = np.asarray(obj, dtype=float).ravel()
            field_key = prefix or "array"
            if is_binary_label_array(arr, field_key):
                label_fields[field_key] = arr
            elif is_metadata_array(field_key):
                meta_fields[field_key] = arr
            else:
                score_fields[field_key] = arr
        else:
            for idx, item in enumerate(obj):
                next_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                extract_fields_recursive(item, next_prefix, score_fields, label_fields, meta_fields)
        return score_fields, label_fields, meta_fields

    if isinstance(obj, np.ndarray):
        field_key = prefix or "ndarray"
        if obj.ndim == 2 and 1 < obj.shape[1] <= 32:
            for c_idx in range(obj.shape[1]):
                col_arr = obj[:, c_idx].astype(float, copy=False).ravel()
                col_key = f"{field_key}[col_{c_idx}]"
                if is_binary_label_array(col_arr, col_key):
                    label_fields[col_key] = col_arr
                elif is_metadata_array(col_key):
                    meta_fields[col_key] = col_arr
                else:
                    score_fields[col_key] = col_arr
        else:
            try:
                arr = np.asarray(obj, dtype=float).ravel()
                if is_binary_label_array(arr, field_key):
                    label_fields[field_key] = arr
                elif is_metadata_array(field_key):
                    meta_fields[field_key] = arr
                else:
                    score_fields[field_key] = arr
            except (ValueError, TypeError):
                pass
        return score_fields, label_fields, meta_fields

    if isinstance(obj, (int, float, str, bool, np.number)):
        meta_fields[prefix or "scalar"] = obj

    return score_fields, label_fields, meta_fields


def match_labels_for_score_field(
    field_key: str, score_arr: np.ndarray, label_fields: dict[str, np.ndarray]
) -> np.ndarray | None:
    """Find a matching ground-truth binary label vector for a given score field."""
    aligned_key = f"__aligned_label__{field_key}"
    if aligned_key in label_fields and label_fields[aligned_key].size == score_arr.size:
        return label_fields[aligned_key]

    parts = field_key.split(".")
    for depth in range(len(parts) - 1, -1, -1):
        prefix = ".".join(parts[:depth])
        for lbl_key, lbl_arr in label_fields.items():
            if lbl_key.startswith("__aligned_label__"):
                continue
            if lbl_arr.size == score_arr.size and (not prefix or lbl_key.startswith(prefix)):
                return lbl_arr

    candidates = [
        v for k, v in label_fields.items() if not k.startswith("__aligned_label__") and v.size == score_arr.size
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def compute_field_statistics(score_arr: np.ndarray, labels: np.ndarray | None = None) -> dict[str, Any]:
    """
    Compute field-level descriptive statistics, tail quantiles, shape metrics,
    and class-conditioned anomaly separation (legitimate vs. attack windows).
    """
    total = int(score_arr.size)
    nan_count = int(np.isnan(score_arr).sum())
    inf_count = int(np.isinf(score_arr).sum())
    valid_mask = np.isfinite(score_arr)
    valid = score_arr[valid_mask]
    n = int(valid.size)

    base: dict[str, Any] = {
        "total_windows": total,
        "valid_windows": n,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "negative_score_ratio": float(np.mean(valid < 0.0)) if n > 0 else np.nan,
        "mean": np.nan,
        "std": np.nan,
        "sem": np.nan,
        "cv": np.nan,
        "min": np.nan,
        "p001": np.nan,
        "p005": np.nan,
        "p01": np.nan,
        "p05": np.nan,
        "q25": np.nan,
        "median": np.nan,
        "q75": np.nan,
        "p95": np.nan,
        "p99": np.nan,
        "max": np.nan,
        "iqr": np.nan,
        "mad": np.nan,
        "skewness": np.nan,
        "kurtosis": np.nan,
        "has_labels": False,
        "legit_count": 0,
        "attack_count": 0,
        "attack_prevalence": np.nan,
        "legit_mean": np.nan,
        "legit_std": np.nan,
        "legit_median": np.nan,
        "legit_p01": np.nan,
        "attack_mean": np.nan,
        "attack_std": np.nan,
        "attack_median": np.nan,
        "attack_p95": np.nan,
        "mean_shift_legit_minus_attack": np.nan,
        "cohens_d_separation": np.nan,
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "mannwhitney_p": np.nan,
    }

    if n == 0:
        return base

    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid, ddof=1)) if n > 1 else 0.0
    p001, p005, p01, p05, q25, median_val, q75, p95, p99 = np.percentile(
        valid, [0.1, 0.5, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0]
    )

    base.update(
        {
            "mean": mean_val,
            "std": std_val,
            "sem": float(std_val / np.sqrt(n)),
            "cv": float(std_val / abs(mean_val)) if abs(mean_val) > 1e-12 else np.nan,
            "min": float(np.min(valid)),
            "p001": float(p001),
            "p005": float(p005),
            "p01": float(p01),
            "p05": float(p05),
            "q25": float(q25),
            "median": float(median_val),
            "q75": float(q75),
            "p95": float(p95),
            "p99": float(p99),
            "max": float(np.max(valid)),
            "iqr": float(q75 - q25),
            "mad": float(np.median(np.abs(valid - median_val))),
            "skewness": float(stats.skew(valid, bias=False)) if n > 2 and std_val > 1e-12 else np.nan,
            "kurtosis": (
                float(stats.kurtosis(valid, fisher=True, bias=False)) if n > 3 and std_val > 1e-12 else np.nan
            ),
        }
    )

    if labels is not None and labels.size == score_arr.size:
        both_valid = valid_mask & np.isfinite(labels)
        s_clean = score_arr[both_valid]
        y_clean = (labels[both_valid] > 0.5).astype(int)

        legit_scores = s_clean[y_clean == 0]
        attack_scores = s_clean[y_clean == 1]

        base["has_labels"] = True
        base["legit_count"] = int(legit_scores.size)
        base["attack_count"] = int(attack_scores.size)
        base["attack_prevalence"] = float(attack_scores.size / s_clean.size) if s_clean.size > 0 else np.nan

        if legit_scores.size > 0:
            base["legit_mean"] = float(np.mean(legit_scores))
            base["legit_std"] = float(np.std(legit_scores, ddof=1)) if legit_scores.size > 1 else 0.0
            base["legit_median"] = float(np.median(legit_scores))
            base["legit_p01"] = float(np.percentile(legit_scores, 1.0))

        if attack_scores.size > 0:
            base["attack_mean"] = float(np.mean(attack_scores))
            base["attack_std"] = float(np.std(attack_scores, ddof=1)) if attack_scores.size > 1 else 0.0
            base["attack_median"] = float(np.median(attack_scores))
            base["attack_p95"] = float(np.percentile(attack_scores, 95.0))

        if legit_scores.size > 0 and attack_scores.size > 0:
            shift = base["legit_mean"] - base["attack_mean"]
            pooled_var = (
                (legit_scores.size - 1) * (base["legit_std"] ** 2)
                + (attack_scores.size - 1) * (base["attack_std"] ** 2)
            ) / max(1, legit_scores.size + attack_scores.size - 2)
            pooled_sd = np.sqrt(pooled_var)
            base["mean_shift_legit_minus_attack"] = float(shift)
            base["cohens_d_separation"] = float(shift / pooled_sd) if pooled_sd > 1e-12 else np.nan

            try:
                base["roc_auc"] = float(roc_auc_score(y_clean, -s_clean))
                base["pr_auc"] = float(average_precision_score(y_clean, -s_clean))
            except ValueError:
                pass

            try:
                _, p_val = stats.mannwhitneyu(legit_scores, attack_scores, alternative="two-sided")
                base["mannwhitney_p"] = float(p_val)
            except ValueError:
                pass

    return base


def normalize_field_pattern(field_path: str) -> str:
    """Collapse numeric indices in field paths (e.g., node[0] -> node[*]) for cross-file aggregation."""
    return re.sub(r"\[\d+\]", "[*]", field_path)


def analyze_pkl_directory(input_dir: Path, output_dir: Path, inspect_schema: bool = False) -> pd.DataFrame:
    """Recursively inspect .pkl files, compute per-field & per-configuration stats, and save charts."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    pkl_files = sorted(input_dir.rglob("*.pkl"))
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl files found in: {input_dir}")

    rows: list[dict[str, Any]] = []
    schema_records: list[dict[str, Any]] = []
    values_by_field_group: dict[str, list[np.ndarray]] = {}

    for idx, pkl_path in enumerate(pkl_files):
        rel_path = pkl_path.relative_to(input_dir)
        subfolder = str(rel_path.parent) if str(rel_path.parent) != "." else "root"
        file_meta = parse_filename_metadata(pkl_path, subfolder)

        try:
            obj = load_pickle_file(pkl_path)
            score_fields, label_fields, meta_fields = extract_fields_recursive(obj)

            if inspect_schema and idx < 5:
                print(f"[Schema Sample] {rel_path}:")
                print(f"  Score fields ({len(score_fields)}): {list(score_fields.keys())}")
                print(
                    f"  Label fields ({len(label_fields)}): " f"{[k for k in label_fields if not k.startswith('__')]}"
                )
                print(f"  Scalar/Meta keys ({len(meta_fields)}): {list(meta_fields.keys())[:15]}")

            schema_records.append(
                {
                    "relative_path": str(rel_path),
                    "subfolder": subfolder,
                    "root_type": type(obj).__name__,
                    "num_score_fields": len(score_fields),
                    "score_field_names": "; ".join(score_fields.keys()),
                    "label_field_names": "; ".join(k for k in label_fields if not k.startswith("__")),
                    "meta_field_names": "; ".join(meta_fields.keys()),
                }
            )

            if not score_fields:
                empty_stats = compute_field_statistics(np.array([], dtype=float))
                rows.append(
                    {
                        "relative_path": str(rel_path),
                        "subfolder": subfolder,
                        "filename": pkl_path.name,
                        **file_meta,
                        "field_path": "<NONE>",
                        "field_group": "<NONE>",
                        **empty_stats,
                        "status": "no_score_fields",
                    }
                )
                continue

            for field_path, score_arr in score_fields.items():
                matched_labels = match_labels_for_score_field(field_path, score_arr, label_fields)
                f_stats = compute_field_statistics(score_arr, matched_labels)
                field_group = normalize_field_pattern(field_path)

                rows.append(
                    {
                        "relative_path": str(rel_path),
                        "subfolder": subfolder,
                        "filename": pkl_path.name,
                        **file_meta,
                        "field_path": field_path,
                        "field_group": field_group,
                        **f_stats,
                        "status": "ok" if f_stats["valid_windows"] > 0 else "empty_field",
                    }
                )

                valid_vals = score_arr[np.isfinite(score_arr)]
                if valid_vals.size > 0:
                    group_label = f"{subfolder} :: {field_group}"
                    values_by_field_group.setdefault(group_label, []).append(valid_vals)

        except Exception as exc:
            empty_stats = compute_field_statistics(np.array([], dtype=float))
            rows.append(
                {
                    "relative_path": str(rel_path),
                    "subfolder": subfolder,
                    "filename": pkl_path.name,
                    **file_meta,
                    "field_path": "<ERROR>",
                    "field_group": "<ERROR>",
                    **empty_stats,
                    "status": f"error: {exc}",
                }
            )

    field_df = pd.DataFrame(rows)
    schema_df = pd.DataFrame(schema_records)

    valid_df = field_df[field_df["status"] == "ok"].copy()
    if not valid_df.empty:
        by_field_summary = valid_df.groupby(["subfolder", "field_group"], as_index=False).agg(
            files_count=("filename", "nunique"),
            total_windows=("valid_windows", "sum"),
            total_attack_windows=("attack_count", "sum"),
            mean_score=("mean", "mean"),
            std_of_file_means=("mean", "std"),
            median_score=("median", "median"),
            mean_p001=("p001", "mean"),
            mean_p005=("p005", "mean"),
            mean_p01=("p01", "mean"),
            mean_iqr=("iqr", "mean"),
            mean_skewness=("skewness", "mean"),
            mean_kurtosis=("kurtosis", "mean"),
            mean_legit_score=("legit_mean", "mean"),
            mean_attack_score=("attack_mean", "mean"),
            mean_cohens_d=("cohens_d_separation", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_pr_auc=("pr_auc", "mean"),
        )

        by_config_summary = valid_df.groupby(
            ["subfolder", "dataset_split", "scenario", "attackers", "success_rate_pct", "field_group"],
            dropna=False,
            as_index=False,
        ).agg(
            runs_count=("filename", "nunique"),
            runs_with_attacks=("attack_count", lambda s: int((s > 0).sum())),
            mean_score=("mean", "mean"),
            mean_p001=("p001", "mean"),
            mean_p005=("p005", "mean"),
            mean_legit_score=("legit_mean", "mean"),
            mean_attack_score=("attack_mean", "mean"),
            mean_cohens_d=("cohens_d_separation", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_pr_auc=("pr_auc", "mean"),
        )
    else:
        by_field_summary = pd.DataFrame()
        by_config_summary = pd.DataFrame()

    field_df.to_csv(output_dir / "pkl_field_level_statistics.csv", index=False)
    field_df.to_pickle(output_dir / "pkl_field_level_statistics.pkl")
    schema_df.to_csv(output_dir / "pkl_schema_inventory.csv", index=False)

    if not by_field_summary.empty:
        by_field_summary.to_csv(output_dir / "pkl_summary_by_field.csv", index=False)
    if not by_config_summary.empty:
        by_config_summary.to_csv(output_dir / "pkl_summary_by_config.csv", index=False)

    with pd.ExcelWriter(output_dir / "pkl_field_statistics_report.xlsx", engine="openpyxl") as writer:
        field_df.to_excel(writer, sheet_name="Per_File_Per_Field", index=False)
        if not by_field_summary.empty:
            by_field_summary.to_excel(writer, sheet_name="By_Field_Group", index=False)
        if not by_config_summary.empty:
            by_config_summary.to_excel(writer, sheet_name="By_Attack_Config", index=False)
        schema_df.to_excel(writer, sheet_name="Schema_Inventory", index=False)

    generate_field_charts(valid_df, by_field_summary, values_by_field_group, output_dir)
    return field_df


def generate_field_charts(
    valid_df: pd.DataFrame,
    by_field_summary: pd.DataFrame,
    values_by_field_group: dict[str, list[np.ndarray]],
    output_dir: Path,
) -> None:
    """Generate field-specific comparison and class-separation plots."""
    if valid_df.empty:
        return

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Boxplot comparing score distributions across discovered (subfolder :: field_group)
    if values_by_field_group:
        labels = sorted(values_by_field_group.keys())[:25]
        rng = np.random.default_rng(42)
        grouped = []
        for lbl in labels:
            arr = np.concatenate(values_by_field_group[lbl])
            if arr.size > 50_000:
                arr = rng.choice(arr, size=50_000, replace=False)
            grouped.append(arr)

        fig, ax = plt.subplots(figsize=(12, max(5, len(labels) * 0.42)))
        ax.boxplot(grouped, vert=False, tick_labels=labels, patch_artist=True, showfliers=False)
        ax.set_xlabel("Anomaly Score Value")
        ax.set_title("Score Distribution by Pickle Field Group (Outliers Hidden)")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "chart_scores_by_field_group.png", dpi=200)
        plt.close(fig)

    # 2. Legitimate vs. Attack mean score comparison per field group
    if not by_field_summary.empty and {"mean_legit_score", "mean_attack_score"}.issubset(by_field_summary.columns):
        labeled_summary = by_field_summary.dropna(subset=["mean_legit_score", "mean_attack_score"]).head(25)
        if not labeled_summary.empty:
            labels = labeled_summary["subfolder"] + " :: " + labeled_summary["field_group"]
            y = np.arange(len(labeled_summary))
            height = 0.38

            fig, ax = plt.subplots(figsize=(12, max(5, len(labeled_summary) * 0.45)))
            ax.barh(
                y - height / 2, labeled_summary["mean_legit_score"], height, label="Legitimate Mean", color="#2b5c8f"
            )
            ax.barh(y + height / 2, labeled_summary["mean_attack_score"], height, label="Attack Mean", color="#d95f02")
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Mean Anomaly Score (Lower = More Anomalous)")
            ax.set_title("Legitimate vs. Attack Mean Score by Field Group")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "chart_legit_vs_attack_by_field.png", dpi=200)
            plt.close(fig)

    # 3. PR-AUC and ROC-AUC across field groups
    if not by_field_summary.empty and {"mean_pr_auc", "mean_roc_auc"}.issubset(by_field_summary.columns):
        auc_summary = by_field_summary.dropna(subset=["mean_pr_auc", "mean_roc_auc"]).head(25)
        if not auc_summary.empty:
            labels = auc_summary["subfolder"] + " :: " + auc_summary["field_group"]
            y = np.arange(len(auc_summary))
            height = 0.38

            fig, ax = plt.subplots(figsize=(12, max(5, len(auc_summary) * 0.45)))
            ax.barh(y - height / 2, auc_summary["mean_pr_auc"], height, label="Mean PR-AUC", color="#1b9e77")
            ax.barh(y + height / 2, auc_summary["mean_roc_auc"], height, label="Mean ROC-AUC", color="#7570b3")
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlim(0, 1.05)
            ax.invert_yaxis()
            ax.set_xlabel("Area Under Curve")
            ax.set_title("Threshold-Free Detection Separation (PR-AUC & ROC-AUC) by Field Group")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "chart_auc_by_field_group.png", dpi=200)
            plt.close(fig)

    # 4. Lower-tail quantiles (P001, P005, P01) across field groups
    required_cols = {"mean_p001", "mean_p005", "mean_p01"}
    if not by_field_summary.empty and required_cols.issubset(by_field_summary.columns):
        tail_df = by_field_summary.dropna(subset=list(required_cols)).head(25)
        if not tail_df.empty:
            labels = tail_df["subfolder"] + " :: " + tail_df["field_group"]
            y = np.arange(len(tail_df))

            fig, ax = plt.subplots(figsize=(12, max(5, len(tail_df) * 0.42)))
            ax.scatter(tail_df["mean_p001"], y, label="Mean P0.1 (0.1%)", color="#e41a1c", marker="o", s=45)
            ax.scatter(tail_df["mean_p005"], y, label="Mean P0.5 (0.5%)", color="#ff7f00", marker="s", s=45)
            ax.scatter(tail_df["mean_p01"], y, label="Mean P1.0 (1.0%)", color="#377eb8", marker="^", s=45)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Score Cut-Off Value")
            ax.set_title("Lower-Tail Score Percentiles (0.1%, 0.5%, 1.0%) by Field Group")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "chart_tail_percentiles_by_field.png", dpi=200)
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively inspect .pkl fields, compute field-level and class-conditioned "
            "statistics, and generate charts."
        )
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory containing .pkl files (scanned recursively).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("./pkl_field_analysis"),
        help="Directory where summary DataFrames and charts will be saved (default: ./pkl_field_analysis).",
    )
    parser.add_argument(
        "--inspect-schema", action="store_true", help="Print discovered field paths for the first 5 .pkl files."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = analyze_pkl_directory(args.input_dir, args.output_dir, inspect_schema=args.inspect_schema)
    n_files = df["relative_path"].nunique()
    n_fields = df["field_group"].nunique()
    print(f"Processed {n_files} .pkl files across {n_fields} distinct field groups ({len(df)} total rows).")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
