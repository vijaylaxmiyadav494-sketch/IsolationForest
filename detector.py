"""Isolation Forest logic and dataset storage, independent of Flask."""
import threading
from collections import OrderedDict
from typing import IO

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MAX_ROWS = 100_000
RANDOM_STATE = 42
TOP_K = 10


class DatasetError(ValueError):
    """The uploaded data or the requested parameters are unusable (shown to the user)."""


def load_csv(stream: IO) -> tuple[pd.DataFrame, list[str]]:
    """Parse a CSV and keep its numeric columns. Returns (numeric_frame, skipped_columns)."""
    try:
        frame = pd.read_csv(stream, nrows=MAX_ROWS + 1)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetError(f"Could not read the file as CSV: {exc}") from exc
    if len(frame) > MAX_ROWS:
        raise DatasetError(f"File has more than {MAX_ROWS:,} rows.")
    frame.columns = frame.columns.astype(str)
    numeric = frame.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] < 2:
        raise DatasetError("The CSV needs at least two numeric columns.")
    skipped = [c for c in frame.columns if c not in numeric.columns]
    return numeric, skipped


def to_column_lists(frame: pd.DataFrame) -> dict[str, list]:
    """Column-wise lists for JSON, with NaN replaced by None (null)."""
    return {col: frame[col].astype(object).where(frame[col].notna(), None).tolist() for col in frame}


class DatasetStore:
    """Small thread-safe LRU cache so slider changes do not re-send the whole file."""

    def __init__(self, capacity: int = 16):
        self._items: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._capacity = capacity
        self._lock = threading.Lock()

    def put(self, key: str, frame: pd.DataFrame) -> None:
        with self._lock:
            self._items[key] = frame
            self._items.move_to_end(key)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)

    def get(self, key: str) -> pd.DataFrame | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            return None


def explain_top(X: pd.DataFrame, scores: np.ndarray, flagged: np.ndarray, k: int = TOP_K) -> list[dict]:
    """For the k most anomalous rows, report the feature that deviates most (robust z-score)."""
    median = X.median()
    mad = (X - median).abs().median() * 1.4826
    scale = mad.where(mad > 0, X.std(ddof=0)).replace(0, 1.0).fillna(1.0)
    rows = np.argsort(-scores)[:k]
    z = (X.iloc[rows] - median) / scale
    top = []
    for position, row in enumerate(rows):
        feature = z.iloc[position].abs().idxmax()
        top.append({"row": int(row), "score": round(float(scores[row]), 4),
                    "flagged": bool(flagged[row]), "feature": feature,
                    "z": round(float(z.iloc[position][feature]), 2)})
    return top


def detect(frame: pd.DataFrame, features: list[str], contamination: float | str,
           n_estimators: int) -> dict:
    """Fit an Isolation Forest on the chosen columns.

    Scores follow the original paper: higher means more anomalous (about 0.5 is
    typical, values near 1 are clear outliers). A row is flagged when its score
    exceeds the threshold implied by `contamination`.
    """
    X = frame[features]
    if X.isna().all().any():
        empty = X.columns[X.isna().all()][0]
        raise DatasetError(f"Column '{empty}' has no valid values.")
    n_imputed = int(X.isna().any(axis=1).sum())
    X = X.fillna(X.median())  # Isolation Forest cannot handle NaN; median imputation is reported to the user

    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=RANDOM_STATE, n_jobs=1)
    flagged = model.fit_predict(X) == -1
    scores = -model.score_samples(X)
    return {
        "n_rows": len(X),
        "n_anomalies": int(flagged.sum()),
        "threshold": round(float(-model.offset_), 4),
        "n_imputed_rows": n_imputed,
        "scores": np.round(scores, 4).tolist(),
        "labels": flagged.astype(int).tolist(),
        "top": explain_top(X, scores, flagged),
    }
