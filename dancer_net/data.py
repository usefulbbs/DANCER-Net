"""Data loading and cross-validation protocols for DANCER-Net."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


DISTANCES = (5, 10, 15, 20, 25)
SOURCE_DISTANCES = (5, 10, 15)
DOMAIN_LABELS = {5: 0, 10: 1, 15: 2, 20: 3, 25: 3}
LEGACY_PATHS = {
    5: Path("source1/S2_05.csv"),
    10: Path("source2/S2_10.csv"),
    15: Path("source3/S2_15.csv"),
    20: Path("target1/S2_20.csv"),
    25: Path("target2/S2_25.csv"),
}


@dataclass(frozen=True)
class FoldIndices:
    fold: int
    train_by_distance: Dict[int, np.ndarray]
    val_by_distance: Dict[int, np.ndarray]
    test: np.ndarray

    @property
    def train(self) -> np.ndarray:
        return np.concatenate(list(self.train_by_distance.values()))

    @property
    def val(self) -> np.ndarray:
        return np.concatenate(list(self.val_by_distance.values()))


@dataclass
class PreparedFold:
    fold: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_test_original: np.ndarray
    test_ids: np.ndarray
    target_scaler: StandardScaler


def resolve_data_path(data_dir: Path, distance: int) -> Path:
    candidates = (
        data_dir / LEGACY_PATHS[distance],
        data_dir / f"{distance}mm.csv",
        data_dir / f"S2_{distance:02d}.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"No CSV found for {distance} mm. Expected one of: {expected}"
    )


def load_distance_frames(data_dir: Path, seed: int) -> Dict[int, pd.DataFrame]:
    frames = {}
    for distance in DISTANCES:
        path = resolve_data_path(data_dir, distance)
        frame = pd.read_csv(path)
        required = {"number", "distance", "Al2O3/%"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames[distance] = frame.set_index("number")

    reference_ids = frames[5].index
    if reference_ids.has_duplicates:
        raise ValueError("The 'number' column must contain unique sample IDs.")
    for distance, frame in frames.items():
        if set(frame.index) != set(reference_ids):
            raise ValueError(
                f"Sample IDs at {distance} mm do not match the 5 mm sample IDs."
            )

    shuffled_ids = frames[5].sample(frac=1, random_state=seed).index
    return {distance: frame.reindex(shuffled_ids) for distance, frame in frames.items()}


def _split_three(indices: np.ndarray, use_round: bool) -> List[np.ndarray]:
    n = len(indices)
    if use_round:
        first = round(n / 3)
        second = round(2 * n / 3)
    else:
        first = n // 3
        second = 2 * n // 3
    return [indices[:first], indices[first:second], indices[second:]]


def make_folds(
    n_samples: int,
    seed: int,
    protocol: str,
    outer_splits: int = 5,
    inner_splits: int = 10,
) -> List[FoldIndices]:
    """Create the original or leakage-free sample index protocol.

    ``legacy`` reproduces MainRun_all_2.py, including its direct use of inner
    split positions. ``leakage-free`` maps those positions back through the
    outer training indices before selecting rows.
    """

    if protocol not in {"legacy", "leakage-free"}:
        raise ValueError("protocol must be 'legacy' or 'leakage-free'")

    outer = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    inner = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    folds = []
    for fold, (train_val_idx, test_idx) in enumerate(outer.split(range(n_samples))):
        train_pos, val_pos = next(inner.split(train_val_idx))
        if protocol == "leakage-free":
            train_idx = train_val_idx[train_pos]
            val_idx = train_val_idx[val_pos]
        else:
            train_idx = train_pos
            val_idx = val_pos

        train_parts = _split_three(train_idx, use_round=False)
        val_parts = _split_three(val_idx, use_round=True)
        folds.append(
            FoldIndices(
                fold=fold,
                train_by_distance=dict(zip(SOURCE_DISTANCES, train_parts)),
                val_by_distance=dict(zip(SOURCE_DISTANCES, val_parts)),
                test=test_idx,
            )
        )
    return folds


def snv(data: np.ndarray) -> np.ndarray:
    means = np.mean(data, axis=1, keepdims=True)
    stds = np.std(data, axis=1, keepdims=True)
    if np.any(stds == 0):
        raise ValueError("SNV cannot be applied to a constant spectrum.")
    return (data - means) / stds


def pad_spectra(data: np.ndarray, target_length: int = 128) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError(f"Expected a 2D spectral array, received {data.shape}.")
    pad_width = target_length - data.shape[1]
    if pad_width < 0:
        raise ValueError("target_length must be at least the spectral length.")
    padded = np.pad(data, ((0, 0), (0, pad_width)), mode="constant")
    return padded[:, np.newaxis, :]


def _features(frame: pd.DataFrame, indices: Iterable[int]) -> np.ndarray:
    # After indexing by "number", the original code uses columns 14 onward.
    values = frame.iloc[np.asarray(indices), 14:141].to_numpy(dtype=np.float64)
    if values.shape[1] != 125:
        raise ValueError(
            f"Expected 125 spectral channels, received {values.shape[1]}."
        )
    return values


def _labels(
    frame: pd.DataFrame, indices: Iterable[int], distance: int
) -> np.ndarray:
    selected = frame.iloc[np.asarray(indices)]
    domain = np.full(len(selected), DOMAIN_LABELS[distance], dtype=np.float64)
    target = selected["Al2O3/%"].to_numpy(dtype=np.float64)
    return np.column_stack((domain, target))


def prepare_fold(
    frames: Dict[int, pd.DataFrame],
    indices: FoldIndices,
    target_distance: int,
    preprocessing: str,
) -> PreparedFold:
    x_train = np.vstack(
        [
            _features(frames[distance], indices.train_by_distance[distance])
            for distance in SOURCE_DISTANCES
        ]
    )
    y_train = np.concatenate(
        [
            _labels(
                frames[distance],
                indices.train_by_distance[distance],
                distance,
            )
            for distance in SOURCE_DISTANCES
        ],
        axis=0,
    )
    x_val = np.vstack(
        [
            _features(frames[distance], indices.val_by_distance[distance])
            for distance in SOURCE_DISTANCES
        ]
    )
    y_val = np.concatenate(
        [
            _labels(frames[distance], indices.val_by_distance[distance], distance)
            for distance in SOURCE_DISTANCES
        ],
        axis=0,
    )
    x_test = _features(frames[target_distance], indices.test)
    y_test = _labels(frames[target_distance], indices.test, target_distance)
    y_test_original = y_test[:, 1].copy()
    test_ids = frames[target_distance].iloc[indices.test].index.to_numpy()

    target_scaler = StandardScaler()
    y_train[:, 1] = target_scaler.fit_transform(
        y_train[:, 1].reshape(-1, 1)
    ).ravel()
    y_val[:, 1] = target_scaler.transform(y_val[:, 1].reshape(-1, 1)).ravel()
    y_test[:, 1] = target_scaler.transform(y_test[:, 1].reshape(-1, 1)).ravel()

    if preprocessing == "snv":
        x_train = snv(x_train)
        x_val = snv(x_val)
        x_test = snv(x_test)
    elif preprocessing != "raw":
        raise ValueError("preprocessing must be 'snv' or 'raw'")

    return PreparedFold(
        fold=indices.fold,
        x_train=pad_spectra(x_train),
        y_train=y_train,
        x_val=pad_spectra(x_val),
        y_val=y_val,
        x_test=pad_spectra(x_test),
        y_test=y_test,
        y_test_original=y_test_original,
        test_ids=test_ids,
        target_scaler=target_scaler,
    )


def split_overlap_report(
    frames: Dict[int, pd.DataFrame], folds: List[FoldIndices]
) -> List[dict]:
    report = []
    ids = frames[5].index.to_numpy()
    for fold in folds:
        train_ids = set(ids[fold.train])
        val_ids = set(ids[fold.val])
        test_ids = set(ids[fold.test])
        report.append(
            {
                "fold": fold.fold + 1,
                "train_samples": len(train_ids),
                "validation_samples": len(val_ids),
                "test_samples": len(test_ids),
                "train_test_overlap": len(train_ids.intersection(test_ids)),
                "validation_test_overlap": len(val_ids.intersection(test_ids)),
            }
        )
    return report
