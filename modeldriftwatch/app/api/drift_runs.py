"""Drift run queries + per-feature distribution overlay data."""

from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from modeldriftwatch.app.api.helpers import get_project_or_404
from modeldriftwatch.app.db.models import Batch, DriftRun, FeatureDriftResult, ReferenceDataset
from modeldriftwatch.app.deps import get_db
from modeldriftwatch.app.schemas.ingestion import DriftRunOut, FeatureDriftOut
from modeldriftwatch.app.services.drift.numerical import quantile_bin_edges
from modeldriftwatch.app.services.ingestion import read_parquet

router = APIRouter(tags=["drift"])


def _run_out(run: DriftRun) -> DriftRunOut:
    features = [
        FeatureDriftOut(
            feature=f.feature,
            role=f.role,
            test=f.test,
            statistic=f.statistic,
            p_value=f.p_value,
            p_value_adjusted=f.p_value_adjusted,
            psi=f.psi,
            effect_size=f.effect_size,
            drifted=f.drifted,
            severity=f.severity,
            importance_weight=f.importance_weight,
            unseen_category_rate=f.unseen_category_rate,
        )
        for f in run.feature_results
    ]
    return DriftRunOut(
        id=run.id,
        batch_id=run.batch_id,
        project_id=run.project_id,
        created_at=run.created_at,
        dataset_drift=run.dataset_drift,
        drifted_feature_share=run.drifted_feature_share,
        low_confidence=run.low_confidence,
        multivariate_anomaly_rate=run.multivariate_anomaly_rate,
        prediction_drift=run.prediction_drift,
        quality_findings=run.quality_findings,
        features=features,
    )


@router.get("/projects/{project_id}/drift/runs", response_model=list[DriftRunOut])
def list_drift_runs(
    project_id: int,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DriftRunOut]:
    get_project_or_404(db, project_id)
    runs = (
        db.query(DriftRun)
        .filter_by(project_id=project_id)
        .order_by(DriftRun.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [_run_out(r) for r in runs]


@router.get("/drift/runs/{run_id}", response_model=DriftRunOut)
def get_drift_run(run_id: int, db: Annotated[Session, Depends(get_db)]) -> DriftRunOut:
    run = db.get(DriftRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Drift run not found.")
    return _run_out(run)


@router.get("/drift/runs/{run_id}/features/{feature}")
def feature_distribution(
    run_id: int, feature: str, db: Annotated[Session, Depends(get_db)]
) -> dict[str, Any]:
    """Reference vs current proportions per bin (numeric) or category (categorical)."""
    run = db.get(DriftRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Drift run not found.")
    result_row = (
        db.query(FeatureDriftResult).filter_by(drift_run_id=run_id, feature=feature).first()
    )
    if result_row is None:
        raise HTTPException(status_code=404, detail="Feature not found in this drift run.")
    batch = db.get(Batch, run.batch_id)
    reference_row = (
        db.get(ReferenceDataset, run.reference_dataset_id) if run.reference_dataset_id else None
    )
    if batch is None or reference_row is None:
        raise HTTPException(status_code=404, detail="Underlying batch/reference data not found.")
    ref_frame = read_parquet(reference_row.storage_path)
    cur_frame = read_parquet(batch.storage_path)
    if feature not in ref_frame.columns or feature not in cur_frame.columns:
        raise HTTPException(status_code=404, detail="Feature column missing from stored data.")

    ref_series, cur_series = ref_frame[feature], cur_frame[feature]
    if pd.api.types.is_numeric_dtype(ref_series) and pd.api.types.is_numeric_dtype(cur_series):
        ref_num = pd.to_numeric(ref_series, errors="coerce").dropna().to_numpy(dtype=float)
        cur_num = pd.to_numeric(cur_series, errors="coerce").dropna().to_numpy(dtype=float)
        cached_edges = (
            reference_row.stats_json.get("features", {}).get(feature, {}).get("bin_edges")
            if isinstance(reference_row.stats_json, dict)
            else None
        )
        inner = (
            np.array(cached_edges, dtype=float) if cached_edges else quantile_bin_edges(ref_num, 10)
        )
        edges = np.concatenate(([-np.inf], inner, [np.inf]))

        def props(values: np.ndarray) -> list[float]:
            counts, _ = np.histogram(values, bins=edges)
            total = int(counts.sum())
            return [float(c) / total if total else 0.0 for c in counts]

        labels = []
        bounds = ["-inf", *[f"{v:.4g}" for v in inner], "inf"]
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            labels.append(f"({lo}, {hi}]")
        return {
            "feature": feature,
            "kind": "numeric",
            "role": result_row.role,
            "bins": labels,
            "reference": props(ref_num),
            "current": props(cur_num),
        }

    categories = sorted(
        {str(v) for v in ref_series.dropna().unique()}
        | {str(v) for v in cur_series.dropna().unique()}
    )

    def cat_props(series: pd.Series) -> list[float]:
        counts = series.astype(str).value_counts(normalize=True)
        return [float(counts.get(c, 0.0)) for c in categories]

    return {
        "feature": feature,
        "kind": "categorical",
        "role": result_row.role,
        "bins": categories,
        "reference": cat_props(ref_series.dropna()),
        "current": cat_props(cur_series.dropna()),
    }
