"""Model registry, loading, validation, and multi-algorithm inference service."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_KEYS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

FEATURE_LABELS = {
    "no_of_dependents": "Dependents",
    "education": "Education",
    "self_employed": "Self Employed",
    "income_annum": "Annual Income",
    "loan_amount": "Loan Amount",
    "loan_term": "Loan Term",
    "cibil_score": "CIBIL Score",
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "luxury_assets_value": "Luxury Assets",
    "bank_asset_value": "Bank Assets",
}


class LoanModelRegistry:
    """Loads multiple classification models and executes single or ensemble inference."""

    def __init__(self, base_dir: Path | str = ".") -> None:
        self.base_dir = Path(base_dir)
        self.models_dir = self.base_dir / "models"
        self.metrics_path = self.models_dir / "model_metrics.json"
        self.legacy_xgb_path = self.base_dir / "Xg_model.pkl"

        self.metadata: dict[str, Any] = {}
        self.models: dict[str, Any] = {}
        self._load_all()

    def _load_all(self) -> None:
        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            for model_id, info in self.metadata.get("models", {}).items():
                artifact = self.base_dir / info["artifact"]
                if artifact.exists():
                    try:
                        with open(artifact, "rb") as mf:
                            self.models[model_id] = pickle.load(mf)
                    except Exception as exc:
                        print(f"Warning: failed to load {artifact}: {exc}")

        # Backward-compatible fallback to root Xg_model.pkl if needed
        if "xgboost" not in self.models and self.legacy_xgb_path.exists():
            try:
                with open(self.legacy_xgb_path, "rb") as f:
                    self.models["xgboost"] = pickle.load(f)
            except Exception as exc:
                print(f"Warning: failed to load legacy Xg_model.pkl: {exc}")

    def get_recommended_id(self) -> str:
        rec = self.metadata.get("recommended_model", "xgboost")
        if rec in self.models:
            return rec
        return next(iter(self.models), "heuristic")

    def list_models_info(self) -> list[dict[str, Any]]:
        """Return metadata and benchmark metrics for all available models."""
        items: list[dict[str, Any]] = []
        meta_models = self.metadata.get("models", {})
        for model_id in meta_models:
            if model_id in self.models:
                info = dict(meta_models[model_id])
                items.append(info)

        if not items and "xgboost" in self.models:
            items.append(
                {
                    "id": "xgboost",
                    "name": "XGBoost Classifier",
                    "short_name": "XGBoost",
                    "family": "Gradient Boosted Trees",
                    "recommended": True,
                    "badge": "Recommended",
                    "recommendation_reason": (
                        "Recommended gradient-boosted tree classifier for tabular credit approval."
                    ),
                    "strengths": ["Captures non-linear credit thresholds"],
                    "metrics": {},
                    "feature_importances": {},
                }
            )
        return items

    @staticmethod
    def parse_and_validate(raw_data: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
        """Parse request fields into ordered features and derived financial metrics."""
        parsed: dict[str, float] = {}
        for key in FEATURE_KEYS:
            val_raw = raw_data.get(key, 0)
            try:
                val = float(val_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{key}'.") from exc
            if not np.isfinite(val):
                raise ValueError(f"Non-finite value for '{key}'.")
            parsed[key] = val

        if not (0 <= parsed["no_of_dependents"] <= 20):
            raise ValueError("Dependents must be between 0 and 20.")
        if parsed["education"] not in (0.0, 1.0):
            raise ValueError("Education must be 0 (Not Graduate) or 1 (Graduate).")
        if parsed["self_employed"] not in (0.0, 1.0):
            raise ValueError("Self Employed must be 0 (No) or 1 (Yes).")
        if parsed["income_annum"] <= 0:
            raise ValueError("Annual income must be greater than 0.")
        if parsed["loan_amount"] <= 0:
            raise ValueError("Loan amount must be greater than 0.")
        if not (1 <= parsed["loan_term"] <= 40):
            raise ValueError("Loan term must be between 1 and 40 years.")
        if not (300 <= parsed["cibil_score"] <= 900):
            raise ValueError("CIBIL score must be between 300 and 900.")

        for asset_key in (
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value",
        ):
            if parsed[asset_key] < 0:
                raise ValueError(f"'{asset_key}' cannot be negative.")

        res_asset = parsed["residential_assets_value"]
        com_asset = parsed["commercial_assets_value"]
        lux_asset = parsed["luxury_assets_value"]
        bnk_asset = parsed["bank_asset_value"]

        total_assets = res_asset + com_asset + lux_asset + bnk_asset
        income = parsed["income_annum"]
        loan_amount = parsed["loan_amount"]
        dti = round(loan_amount / income, 2)
        asset_coverage = round(total_assets / loan_amount, 2)

        financials = {
            "total_assets": total_assets,
            "dti": dti,
            "asset_coverage": asset_coverage,
            "residential": res_asset,
            "commercial": com_asset,
            "luxury": lux_asset,
            "bank": bnk_asset,
        }
        return parsed, financials

    def _predict_with_estimator(self, model_id: str, model: Any, X_df: pd.DataFrame) -> dict[str, Any]:
        """Run a single classifier and return standardized approval prediction."""
        t0 = time.perf_counter()
        # Support both DataFrame-aware sklearn Pipelines and legacy numpy-only pickles
        try:
            raw_pred = int(model.predict(X_df)[0])
            probs = model.predict_proba(X_df)[0] if hasattr(model, "predict_proba") else None
        except Exception:
            X_arr = X_df.to_numpy()
            raw_pred = int(model.predict(X_arr)[0])
            probs = model.predict_proba(X_arr)[0] if hasattr(model, "predict_proba") else None
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Class 0 = Approved, Class 1 = Rejected (matching original Xg_model.pkl)
        is_approved = raw_pred == 0
        if probs is not None:
            approval_prob = float(probs[0])
            confidence = float(probs[0]) if is_approved else float(probs[1])
        else:
            approval_prob = 0.90 if is_approved else 0.15
            confidence = approval_prob

        meta = self.metadata.get("models", {}).get(model_id, {})
        return {
            "model_id": model_id,
            "model_name": meta.get("name", model_id),
            "short_name": meta.get("short_name", model_id),
            "family": meta.get("family", "Classifier"),
            "recommended": bool(meta.get("recommended", False)),
            "badge": meta.get("badge", ""),
            "status": "Approved" if is_approved else "Rejected",
            "is_approved": is_approved,
            "approval_probability": round(approval_prob, 4),
            "confidence": round(confidence, 4),
            "latency_ms": latency_ms,
            "metrics": meta.get("metrics", {}),
        }

    def predict(self, raw_data: dict[str, Any], selected_model: str = "ensemble") -> dict[str, Any]:
        """Run all loaded classifiers and return the active decision + comparison breakdown."""
        parsed, financials = self.parse_and_validate(raw_data)
        X_df = pd.DataFrame([[parsed[k] for k in FEATURE_KEYS]], columns=FEATURE_KEYS)

        per_model_results: list[dict[str, Any]] = []
        for model_id in self.metadata.get("models", {}).keys():
            if model_id in self.models:
                per_model_results.append(
                    self._predict_with_estimator(model_id, self.models[model_id], X_df)
                )

        # Fallback if metadata wasn't loaded but legacy xgboost exists
        if not per_model_results and "xgboost" in self.models:
            per_model_results.append(
                self._predict_with_estimator("xgboost", self.models["xgboost"], X_df)
            )

        if not per_model_results:
            # Pure heuristic fallback if zero pickle files are present
            cibil = parsed["cibil_score"]
            is_approved = cibil >= 650 and financials["dti"] < 4.0
            approval_prob = 0.88 if is_approved else 0.24
            per_model_results.append(
                {
                    "model_id": "heuristic",
                    "model_name": "Rule Heuristic Fallback",
                    "short_name": "Heuristic",
                    "family": "Rule Fallback",
                    "recommended": False,
                    "badge": "Fallback",
                    "status": "Approved" if is_approved else "Rejected",
                    "is_approved": is_approved,
                    "approval_probability": approval_prob,
                    "confidence": approval_prob if is_approved else (1.0 - approval_prob),
                    "latency_ms": 0.1,
                    "metrics": {},
                }
            )

        # Compute weighted soft-voting ensemble across all loaded models
        weights = []
        for item in per_model_results:
            w = float(item.get("metrics", {}).get("f1_weighted", 0.90))
            if item.get("recommended"):
                w *= 1.15
            weights.append(max(w, 0.1))

        total_weight = sum(weights)
        ensemble_approval_prob = sum(
            item["approval_probability"] * w for item, w in zip(per_model_results, weights)
        ) / total_weight
        ensemble_approved = ensemble_approval_prob >= 0.5
        ensemble_confidence = (
            ensemble_approval_prob if ensemble_approved else (1.0 - ensemble_approval_prob)
        )

        approved_votes = sum(1 for item in per_model_results if item["is_approved"])
        total_models = len(per_model_results)
        majority_status = "Approved" if ensemble_approved else "Rejected"
        agreement_count = approved_votes if ensemble_approved else (total_models - approved_votes)

        # Determine primary response based on selected_model
        by_id = {item["model_id"]: item for item in per_model_results}
        if selected_model in by_id:
            primary = by_id[selected_model]
            active_id = selected_model
            active_name = primary["model_name"]
            status = primary["status"]
            probability = primary["confidence"]
            approval_probability = primary["approval_probability"]
        else:
            active_id = "ensemble"
            active_name = f"Ensemble Consensus ({total_models} Classifiers)"
            status = majority_status
            probability = round(ensemble_confidence, 4)
            approval_probability = round(ensemble_approval_prob, 4)

        recommended_id = self.get_recommended_id()
        recommended_meta = self.metadata.get("models", {}).get(recommended_id, {})

        return {
            "status": status,
            "probability": probability,
            "approval_probability": approval_probability,
            "active_model": active_id,
            "active_model_name": active_name,
            "recommended_model": recommended_id,
            "recommended_model_name": recommended_meta.get("name", "XGBoost Classifier"),
            "recommendation_reason": recommended_meta.get("recommendation_reason", ""),
            "ensemble": {
                "status": majority_status,
                "approval_probability": round(ensemble_approval_prob, 4),
                "confidence": round(ensemble_confidence, 4),
                "approved_votes": approved_votes,
                "total_models": total_models,
                "agreement_label": f"{agreement_count}/{total_models} Models Agree",
            },
            "model_results": per_model_results,
            "total_assets": financials["total_assets"],
            "dti": financials["dti"],
            "asset_coverage": financials["asset_coverage"],
            "assets_breakdown": {
                "residential": financials["residential"],
                "commercial": financials["commercial"],
                "luxury": financials["luxury"],
                "bank": financials["bank"],
            },
            "feature_importances": recommended_meta.get("feature_importances", {}),
        }
