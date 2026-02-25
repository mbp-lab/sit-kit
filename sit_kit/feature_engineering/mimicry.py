from statsmodels.tsa.stattools import grangercausalitytests

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


DEFAULT_AU_SETS: dict[str, list[str]] = {
    "smile": ["AU06_r", "AU12_r"],
    "frown_disgust": ["AU04_r", "AU09_r"],
}


@dataclass(slots=True)
class MimicryExtractor:
    """
    Compute facial mimicry metrics between participant and interaction partner.

    The class expects OpenFace-style per-frame AU intensities and timestamps in seconds.
    """

    smooth_sec: float = 0.3
    max_lag_sec: float = 2.0
    window_sec: float = 1.0
    window_step_sec: float = 0.5
    au_sets: Mapping[str, Sequence[str]] | None = None
    min_points: int = 8

    def __post_init__(self) -> None:
        if self.smooth_sec < 0:
            raise ValueError("smooth_sec must be >= 0")
        if self.max_lag_sec < 0:
            raise ValueError("max_lag_sec must be >= 0")
        if self.window_sec <= 0:
            raise ValueError("window_sec must be > 0")
        if self.window_step_sec <= 0:
            raise ValueError("window_step_sec must be > 0")
        if self.min_points < 3:
            raise ValueError("min_points must be >= 3")

        if self.au_sets is None:
            self.au_sets = DEFAULT_AU_SETS
        else:
            self.au_sets = {k: list(v) for k, v in self.au_sets.items()}

    def compute(
        self,
        df_participant: pd.DataFrame,
        df_interaction_partner: pd.DataFrame,
    ) -> dict[str, list[dict[str, float]]]:
        """
        Compute mimicry metrics for one participant-partner segment.

        Returns:
            {
              metric_name: [
                {
                  "au_set_name": str,
                  "value": float
                },
                ...
              ],
              ...
            }
        """
        self._validate_inputs(df_participant, df_interaction_partner)

        out: dict[str, list[dict[str, float]]] = {}

        overall = self._compute_segment_metrics(df_participant, df_interaction_partner)
        self._append_metric_entries(out=out, segment_metrics=overall)

        for metric_name in out:
            out[metric_name] = sorted(
                out[metric_name],
                key=lambda r: r["au_set_name"],
            )
        return out

    def compute_df(
        self,
        df_participant: pd.DataFrame,
        df_interaction_partner: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Flat one-row DataFrame with columns:
            mimicry_{au_set}_{metric}

        Example:
            mimicry_smile_max_corr_mean
            mimicry_all_selected_mean_cosine
        """
        result = self.compute(df_participant, df_interaction_partner)
        row: dict[str, float] = {}

        for metric_name, records in result.items():
            for record in records:
                set_name = str(record["au_set_name"])
                value = float(record["value"])
                row[f"mimicry_{set_name}_{metric_name}"] = value

        return pd.DataFrame([row])

    @staticmethod
    def _append_metric_entries(
        out: dict[str, list[dict[str, float]]],
        segment_metrics: Mapping[str, Mapping[str, float]],
    ) -> None:
        for au_set_name, metrics in segment_metrics.items():
            for metric_name, value in metrics.items():
                out.setdefault(metric_name, []).append(
                    {
                        "au_set_name": au_set_name,
                        "value": float(value),
                    }
                )

    def _validate_inputs(self, df_participant: pd.DataFrame, df_partner: pd.DataFrame) -> None:
        if "timestamps" not in df_participant.columns:
            raise ValueError("df_participant must contain a 'timestamps' column")
        if "timestamps" not in df_partner.columns:
            raise ValueError("df_interaction_partner must contain a 'timestamps' column")

    def _compute_segment_metrics(
        self, df_participant: pd.DataFrame, df_partner: pd.DataFrame
    ) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        all_selected = sorted(
            set().union(
                *[
                    {au for au in aus if au in df_participant.columns and au in df_partner.columns}
                    for aus in self.au_sets.values()
                ]
            )
        )

        for set_name, requested_aus in self.au_sets.items():
            available_aus = [
                au
                for au in requested_aus
                if au in df_participant.columns and au in df_partner.columns
            ]
            out[set_name] = self._compute_au_group_metrics(
                df_participant=df_participant, df_partner=df_partner, aus=available_aus
            )

        out["all_selected"] = self._compute_au_group_metrics(
            df_participant=df_participant, df_partner=df_partner, aus=all_selected
        )
        return out

    def _compute_au_group_metrics(
        self,
        df_participant: pd.DataFrame,
        df_partner: pd.DataFrame,
        aus: Sequence[str],
    ) -> dict[str, float]:
        metric_names = (
            "max_corr_mean",
            "lag_at_max_mean",
            "corr_at_0lag_mean",
            "mean_dtw",
            "mean_dtw_normalized",
            "mean_cosine",
            "max_cosine",
            "granger_min_pvalue_mean",
            "granger_lag_at_min_p_mean",
            "granger_strength_mean",
        )
        if not aus:
            return {name: np.nan for name in metric_names}

        common = self._make_common_time_grid(df_participant, df_partner)
        if common is None:
            return {name: np.nan for name in metric_names}
        ts, dt = common

        xcorr_max: list[float] = []
        xcorr_lag: list[float] = []
        xcorr_zero: list[float] = []
        dtw_raw: list[float] = []
        dtw_norm: list[float] = []
        granger_min_p: list[float] = []
        granger_lag_at_min_p: list[float] = []
        granger_strength: list[float] = []

        sig_participant: dict[str, np.ndarray] = {}
        sig_partner: dict[str, np.ndarray] = {}

        for au in aus:
            p_series = self._interpolate_and_smooth(df_participant, au, ts, dt)
            i_series = self._interpolate_and_smooth(df_partner, au, ts, dt)
            if p_series is None or i_series is None:
                continue

            sig_participant[au] = p_series
            sig_partner[au] = i_series

            max_corr, lag_at_max, corr_0 = self.xcorr_lagged(
                p_series, i_series, dt=dt, max_lag_sec=self.max_lag_sec
            )
            xcorr_max.append(max_corr)
            xcorr_lag.append(lag_at_max)
            xcorr_zero.append(corr_0)

            dist = self.dtw_distance(p_series, i_series)
            dtw_raw.append(dist)
            dtw_norm.append(dist / max(len(p_series), len(i_series), 1))

            # Direction is interaction partner -> participant,
            # i.e. partner/actress leads and participant follows.
            gc_p, gc_lag_sec, gc_strength = self.granger_partner_causes_participant(
                participant=p_series,
                partner=i_series,
                dt=dt,
                max_lag_sec=self.max_lag_sec,
            )
            granger_min_p.append(gc_p)
            granger_lag_at_min_p.append(gc_lag_sec)
            granger_strength.append(gc_strength)

        if not sig_participant:
            return {name: np.nan for name in metric_names}

        p_embed = self.window_embeddings(
            timestamps=ts, signal_by_au=sig_participant, au_order=sorted(sig_participant.keys())
        )
        i_embed = self.window_embeddings(
            timestamps=ts, signal_by_au=sig_partner, au_order=sorted(sig_partner.keys())
        )

        # Lag-aware cosine to match mimicry directionality:
        # positive lag => participant follows interaction partner.
        lag_mean_cosines: list[float] = []
        all_lag_cosines: list[float] = []
        if p_embed.shape[0] > 0 and i_embed.shape[0] > 0:
            max_lag_windows = int(
                np.floor(self.max_lag_sec / max(self.window_step_sec, 1e-8))
            )
            max_lag_windows = max(max_lag_windows, 0)
            for lag in range(max_lag_windows + 1):
                if lag == 0:
                    p_aligned = p_embed
                    i_aligned = i_embed
                else:
                    p_aligned = p_embed[lag:]
                    i_aligned = i_embed[:-lag]
                n = min(p_aligned.shape[0], i_aligned.shape[0])
                if n <= 0:
                    continue

                lag_cosines: list[float] = []
                for idx in range(n):
                    sim = self.cosine_sim(p_aligned[idx], i_aligned[idx])
                    if np.isfinite(sim):
                        lag_cosines.append(sim)
                        all_lag_cosines.append(sim)
                if lag_cosines:
                    lag_mean_cosines.append(float(np.mean(lag_cosines)))

        return {
            "max_corr_mean": self._safe_nanmean(xcorr_max),
            "lag_at_max_mean": self._safe_nanmean(xcorr_lag),
            "corr_at_0lag_mean": self._safe_nanmean(xcorr_zero),
            "mean_dtw": self._safe_nanmean(dtw_raw),
            "mean_dtw_normalized": self._safe_nanmean(dtw_norm),
            "mean_cosine": self._safe_nanmax(lag_mean_cosines),
            "max_cosine": self._safe_nanmax(all_lag_cosines),
            "granger_min_pvalue_mean": self._safe_nanmean(granger_min_p),
            "granger_lag_at_min_p_mean": self._safe_nanmean(granger_lag_at_min_p),
            "granger_strength_mean": self._safe_nanmean(granger_strength),
        }

    @staticmethod
    def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        mu = np.nanmean(x)
        sigma = np.nanstd(x)
        if not np.isfinite(sigma) or sigma < eps:
            return np.zeros_like(x, dtype=float)
        return (x - mu) / (sigma + eps)

    def xcorr_lagged(
        self, participant: np.ndarray, partner: np.ndarray, dt: float, max_lag_sec: float
    ) -> tuple[float, float, float]:
        """
        Lagged Pearson correlation for non-negative lags.

        Positive lag means participant follows partner.
        """
        x = self.zscore(participant)
        y = self.zscore(partner)
        n = min(len(x), len(y))
        if n < self.min_points:
            return np.nan, np.nan, np.nan

        x = x[:n]
        y = y[:n]
        max_lag_samples = int(max(0, np.floor(max_lag_sec / max(dt, 1e-8))))

        best_corr = -np.inf
        best_lag = 0
        corr_zero = np.nan
        for lag in range(max_lag_samples + 1):
            if lag == 0:
                x_seg = x
                y_seg = y
            else:
                x_seg = x[lag:]
                y_seg = y[:-lag]
            if len(x_seg) < self.min_points:
                continue
            corr = self._pearson(x_seg, y_seg)
            if lag == 0:
                corr_zero = corr
            if np.isfinite(corr) and corr > best_corr:
                best_corr = corr
                best_lag = lag

        if not np.isfinite(best_corr):
            best_corr = np.nan
            best_lag_sec = np.nan
        else:
            best_lag_sec = float(best_lag * dt)
        return float(best_corr), best_lag_sec, float(corr_zero)

    def granger_partner_causes_participant(
        self,
        participant: np.ndarray,
        partner: np.ndarray,
        dt: float,
        max_lag_sec: float,
    ) -> tuple[float, float, float]:
        """
        Granger causality in mimicry direction: interaction partner -> participant.

        We pass data as [participant, partner] into statsmodels, where the null hypothesis
        is that past partner values do not help predict participant values.

        Returns:
            min_pvalue_across_lags,
            lag_at_min_pvalue_sec,
            granger_strength = -log10(min_pvalue)
        """
        x = self.zscore(participant)
        y = self.zscore(partner)
        n = min(len(x), len(y))
        if n < max(self.min_points, 6):
            return np.nan, np.nan, np.nan

        x = x[:n]
        y = y[:n]
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan, np.nan, np.nan

        max_lag_samples = int(max(1, np.floor(max_lag_sec / max(dt, 1e-8))))
        # Keep lag count conservative relative to sequence length for stable fits.
        max_lag_samples = min(max_lag_samples, max(n // 4, 1))
        if max_lag_samples < 1:
            return np.nan, np.nan, np.nan

        series = np.column_stack([x, y])
        try:
            tests = grangercausalitytests(series, maxlag=max_lag_samples, verbose=False)
        except Exception:
            return np.nan, np.nan, np.nan

        best_p = np.inf
        best_lag_sec = np.nan
        for lag in range(1, max_lag_samples + 1):
            lag_out = tests.get(lag)
            if lag_out is None:
                continue
            test_dict = lag_out[0]
            ssr_ftest = test_dict.get("ssr_ftest")
            if ssr_ftest is None or len(ssr_ftest) < 2:
                continue

            p_value = float(ssr_ftest[1])
            if np.isfinite(p_value) and p_value < best_p:
                best_p = p_value
                best_lag_sec = float(lag * dt)

        if not np.isfinite(best_p):
            return np.nan, np.nan, np.nan

        strength = float(-np.log10(max(best_p, 1e-300)))
        return float(best_p), float(best_lag_sec), strength

    def dtw_distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Dynamic Time Warping distance (L1 local cost).

        Uses a downsampling safeguard for very long sequences to keep runtime bounded.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or len(y) == 0:
            return np.nan

        target_cells = 4_000_000
        cells = len(x) * len(y)
        if cells > target_cells:
            factor = int(np.ceil(np.sqrt(cells / target_cells)))
            x = x[::factor]
            y = y[::factor]

        prev = np.full(len(y) + 1, np.inf, dtype=float)
        curr = np.full(len(y) + 1, np.inf, dtype=float)
        prev[0] = 0.0

        for i in range(1, len(x) + 1):
            curr[0] = np.inf
            xi = x[i - 1]
            for j in range(1, len(y) + 1):
                cost = abs(xi - y[j - 1])
                curr[j] = cost + min(curr[j - 1], prev[j], prev[j - 1])
            prev, curr = curr, prev
        return float(prev[len(y)])

    def window_embeddings(
        self,
        timestamps: np.ndarray,
        signal_by_au: Mapping[str, np.ndarray],
        au_order: Sequence[str],
    ) -> np.ndarray:
        """
        Build rolling embeddings per window for each AU:
            [mean, slope, std] per AU, concatenated in au_order.
        """
        t = np.asarray(timestamps, dtype=float)
        if len(t) < self.min_points:
            return np.empty((0, len(au_order) * 3), dtype=float)

        start, end = float(t[0]), float(t[-1])
        if end - start <= 0:
            return np.empty((0, len(au_order) * 3), dtype=float)

        win = self.window_sec
        step = self.window_step_sec

        windows: list[tuple[float, float]] = []
        cur = start
        while cur + win <= end:
            windows.append((cur, cur + win))
            cur += step
        if not windows:
            windows.append((start, end))

        vectors: list[np.ndarray] = []
        for ws, we in windows:
            mask = (t >= ws) & (t < we)
            if mask.sum() < 2:
                continue
            t_seg = t[mask]

            feats: list[float] = []
            for au in au_order:
                x = np.asarray(signal_by_au[au], dtype=float)[mask]
                feats.append(float(np.nanmean(x)))
                feats.append(float(self._slope(t_seg, x)))
                feats.append(float(np.nanstd(x)))
            vectors.append(np.array(feats, dtype=float))

        if not vectors:
            return np.empty((0, len(au_order) * 3), dtype=float)
        return np.vstack(vectors)

    @staticmethod
    def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if a.shape != b.shape:
            return np.nan
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return np.nan
        return float(np.dot(a, b) / (na * nb))

    def _make_common_time_grid(
        self, df_participant: pd.DataFrame, df_partner: pd.DataFrame
    ) -> tuple[np.ndarray, float] | None:
        tp = self._clean_time(df_participant["timestamps"].to_numpy(dtype=float))
        ti = self._clean_time(df_partner["timestamps"].to_numpy(dtype=float))
        if len(tp) < 2 or len(ti) < 2:
            return None

        start = max(tp[0], ti[0])
        end = min(tp[-1], ti[-1])
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            return None

        dt_candidates = [self._median_dt(tp), self._median_dt(ti)]
        dt_candidates = [v for v in dt_candidates if np.isfinite(v) and v > 0]
        dt = min(dt_candidates) if dt_candidates else (1.0 / 30.0)
        dt = float(np.clip(dt, 1.0 / 120.0, 0.5))

        n = int(np.floor((end - start) / dt)) + 1
        if n < self.min_points:
            return None
        ts = start + np.arange(n, dtype=float) * dt
        return ts, dt

    @staticmethod
    def _clean_time(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        t = t[np.isfinite(t)]
        t = np.unique(t)
        t.sort()
        return t

    @staticmethod
    def _median_dt(t: np.ndarray) -> float:
        if len(t) < 2:
            return np.nan
        diffs = np.diff(t)
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return np.nan
        return float(np.median(diffs))

    def _interpolate_and_smooth(
        self, df: pd.DataFrame, au: str, target_timestamps: np.ndarray, dt: float
    ) -> np.ndarray | None:
        if au not in df.columns:
            return None

        t = df["timestamps"].to_numpy(dtype=float)
        x = df[au].to_numpy(dtype=float)
        mask = np.isfinite(t) & np.isfinite(x)
        if mask.sum() < 2:
            return None

        t = t[mask]
        x = x[mask]
        order = np.argsort(t)
        t = t[order]
        x = x[order]

        t_unique, inv = np.unique(t, return_inverse=True)
        if len(t_unique) < 2:
            return None
        x_unique = np.zeros_like(t_unique, dtype=float)
        counts = np.zeros_like(t_unique, dtype=float)
        for idx, value in zip(inv, x, strict=False):
            x_unique[idx] += value
            counts[idx] += 1.0
        x_unique = x_unique / np.maximum(counts, 1.0)

        series = np.interp(target_timestamps, t_unique, x_unique)

        window_samples = int(round(self.smooth_sec / max(dt, 1e-8)))
        if window_samples > 1:
            kernel = np.ones(window_samples, dtype=float) / float(window_samples)
            series = np.convolve(series, kernel, mode="same")
        return series.astype(float)

    @staticmethod
    def _pearson(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) != len(y) or len(x) < 3:
            return np.nan
        sx = np.std(x)
        sy = np.std(y)
        if sx == 0 or sy == 0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    @staticmethod
    def _slope(t: np.ndarray, x: np.ndarray) -> float:
        if len(t) < 2:
            return 0.0
        t0 = t - t[0]
        var_t = np.var(t0)
        if var_t <= 0:
            return 0.0
        cov = np.cov(t0, x, ddof=0)[0, 1]
        return float(cov / var_t)

    @staticmethod
    def _safe_nanmean(values: Sequence[float]) -> float:
        if not values:
            return np.nan
        arr = np.asarray(values, dtype=float)
        if np.all(~np.isfinite(arr)):
            return np.nan
        return float(np.nanmean(arr))

    @staticmethod
    def _safe_nanmax(values: Sequence[float]) -> float:
        if not values:
            return np.nan
        arr = np.asarray(values, dtype=float)
        if np.all(~np.isfinite(arr)):
            return np.nan
        return float(np.nanmax(arr))


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 12.0, 1 / 30.0)

    partner = pd.DataFrame(
        {
            "timestamps": t,
            "AU06_r": 0.6 * np.sin(2.0 * np.pi * 0.45 * t),
            "AU12_r": 0.5 * np.sin(2.0 * np.pi * 0.45 * t + 0.2),
            "AU04_r": 0.4 * np.sin(2.0 * np.pi * 0.25 * t + 1.1),
            "AU09_r": 0.3 * np.sin(2.0 * np.pi * 0.35 * t + 0.7),
        }
    )

    # Experiment 1: high mimicry (participant follows partner with slight lag + small noise).
    lag_sec = 0.35
    participant_high = pd.DataFrame(
        {
            "timestamps": t,
            "AU06_r": np.interp(t - lag_sec, t, partner["AU06_r"]) + 0.04 * rng.standard_normal(len(t)),
            "AU12_r": np.interp(t - lag_sec, t, partner["AU12_r"]) + 0.04 * rng.standard_normal(len(t)),
            "AU04_r": np.interp(t - lag_sec, t, partner["AU04_r"]) + 0.05 * rng.standard_normal(len(t)),
            "AU09_r": np.interp(t - lag_sec, t, partner["AU09_r"]) + 0.05 * rng.standard_normal(len(t)),
        }
    )

    # Experiment 2: low mimicry (participant signal is different/independent).
    participant_low = pd.DataFrame(
        {
            "timestamps": t,
            "AU06_r": 0.7 * np.sin(2.0 * np.pi * 1.20 * t + 0.4) + 0.15 * rng.standard_normal(len(t)),
            "AU12_r": 0.6 * np.sin(2.0 * np.pi * 0.95 * t + 1.7) + 0.15 * rng.standard_normal(len(t)),
            "AU04_r": 0.5 * np.sin(2.0 * np.pi * 1.45 * t + 0.1) + 0.15 * rng.standard_normal(len(t)),
            "AU09_r": 0.4 * np.sin(2.0 * np.pi * 0.80 * t + 2.1) + 0.15 * rng.standard_normal(len(t)),
        }
    )

    extractor = MimicryExtractor(smooth_sec=0.4, max_lag_sec=2.0)
    result_high = extractor.compute_df(participant_high, partner)
    result_low = extractor.compute_df(participant_low, partner)

    cols_to_show = [
        "mimicry_smile_max_corr_mean",
        "mimicry_smile_corr_at_0lag_mean",
        "mimicry_smile_mean_cosine",
        "mimicry_smile_granger_min_pvalue_mean",
        "mimicry_smile_granger_strength_mean",
        "mimicry_all_selected_max_corr_mean",
        "mimicry_all_selected_mean_cosine",
        "mimicry_all_selected_granger_min_pvalue_mean",
        "mimicry_all_selected_granger_strength_mean",
    ]

    print("\n=== Experiment 1 (expected HIGH mimicry) ===")
    print(result_high[[c for c in cols_to_show if c in result_high.columns]].to_string(index=False))

    print("\n=== Experiment 2 (expected LOW mimicry) ===")
    print(result_low[[c for c in cols_to_show if c in result_low.columns]].to_string(index=False))

    # Minimal API checks
    dict_high = extractor.compute(participant_high, partner)
    assert "max_corr_mean" in dict_high
    assert "granger_min_pvalue_mean" in dict_high
    assert result_high.shape[0] == 1
    assert result_low.shape[0] == 1
