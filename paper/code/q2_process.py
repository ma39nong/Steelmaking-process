"""Core Q2 signal processing from the frozen implementation."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.integrate import cumulative_trapezoid

def hampel_mask(values: np.ndarray, window: int = 9, threshold: float = 6.0) -> np.ndarray:
    """Flag nonfinite, negative and robust local deviations."""
    x = np.asarray(values, float)
    mask = ~np.isfinite(x) | (x < 0)
    half = window // 2
    for i in range(len(x)):
        lo, hi = max(0, i - half), min(len(x), i + half + 1)
        local = x[lo:hi]
        local = local[np.isfinite(local)]
        if len(local) < 5:
            continue
        med = np.median(local)
        scale = 1.4826 * np.median(np.abs(local - med))
        if scale > 0:
            if abs(x[i] - med) > threshold * scale:
                mask[i] = True
            continue
        # A zero MAD is common on flat instrument plateaus. Use the two
        # one-sided neighborhoods to distinguish an isolated spike from a
        # genuine step, while keeping the exact flat-plateau test sensitive.
        left = x[lo:i]
        right = x[i + 1 : hi]
        left = left[np.isfinite(left)]
        right = right[np.isfinite(right)]
        if len(left) < 2 or len(right) < 2:
            continue
        left_med, right_med = np.median(left), np.median(right)
        neighbors = np.concatenate([left, right])
        neighbor_scale = 1.4826 * np.median(np.abs(neighbors - np.median(neighbors)))
        step_size = abs(left_med - right_med)
        if step_size <= max(1e-12, 3 * neighbor_scale):
            fallback_scale = max(neighbor_scale, 1e-12)
            if abs(x[i] - np.median(neighbors)) > threshold * fallback_scale:
                mask[i] = True
    return mask

def pchip_clean(time: np.ndarray, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.asarray(values, float).copy()
    visible = (~mask) & np.isfinite(x)
    if visible.sum() < 2:
        raise ValueError("fewer than two visible points for reconstruction")
    result = PchipInterpolator(time[visible], x[visible], extrapolate=False)(time)
    result[~np.isfinite(result)] = np.interp(time[~np.isfinite(result)], time[visible], x[visible])
    return np.maximum(result, 0.0)

def oxygen_flow(time: np.ndarray, oxygen: np.ndarray, window: int = 31, polyorder: int = 3) -> np.ndarray:
    """Estimate dO/dt with a Savitzky-Golay derivative and enforce q >= 0."""
    n = len(oxygen)
    window = min(window, n if n % 2 else n - 1)
    window = max(polyorder + 2 + ((polyorder + 2) % 2), window)
    window = min(window, n if n % 2 else n - 1)
    derivative = savgol_filter(oxygen, window_length=window, polyorder=polyorder, deriv=1, delta=float(np.median(np.diff(time)),), mode="interp")
    return np.maximum(derivative, 0.0)

if __name__ == '__main__':
    t = np.arange(100) * 0.5
    oxygen = 5*t
    clean = pchip_clean(t, oxygen, hampel_mask(oxygen))
    q = oxygen_flow(t, clean)
    emission = cumulative_trapezoid(np.full(100, 3.), t, initial=0.)
    assert np.allclose(q, 5.) and np.isclose(emission[-1], 3*t[-1])
    print('Q2 derivative and cumulative emission verified.')
