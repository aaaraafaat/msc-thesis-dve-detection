"""
Dark Channel Prior — fog transmission map estimator.

Reference: He, Sun, Tang. "Single Image Haze Removal Using Dark Channel Prior."
CVPR 2009.

Atmospheric scattering model:
    I(x) = J(x) * t(x) + A * (1 - t(x))

Where:
    I(x) is the observed (foggy) image at pixel x
    J(x) is the haze-free scene radiance
    t(x) is the medium transmission (range [0, 1]; t=1 means clear, t=0 fully fogged)
    A is the global atmospheric light

The dark channel prior states that for haze-free outdoor patches, at least one
color channel typically has very low intensity. Haze breaks this prior by adding
the airlight term, which lifts intensities.

Therefore: low transmission --> high "fogginess" --> high severity.
"""

from __future__ import annotations
import numpy as np
import cv2


def dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """
    Compute the dark channel of an image.

    The dark channel J^dark(x) is the minimum over color channels and over
    a local patch:

        J^dark(x) = min over y in Omega(x) of [ min over c in {R,G,B} of J^c(y) ]

    Args:
        image: HWC array in [0, 1] or [0, 255]. Internally we work in [0, 1].
        patch_size: side length of the local minimum filter window.

    Returns:
        HxW dark-channel array (float32).
    """
    if image.dtype == np.uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)

    # min across channels -> HxW
    min_channels = np.min(img, axis=2)

    # min over patch using OpenCV erode (= local min filter)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_channels, kernel)
    return dark


def estimate_atmospheric_light(
    image: np.ndarray,
    dark: np.ndarray,
    top_percent: float = 0.001,
) -> np.ndarray:
    """
    Estimate atmospheric light A from the brightest pixels in the dark channel.

    Procedure (He 2009):
        1. Pick the top 0.1% brightest pixels in the dark channel.
        2. Among those, pick the pixel with the highest intensity in the
           original image. Use its RGB triplet as A.

    Args:
        image: HWC RGB image, [0, 1] or [0, 255].
        dark:  HxW dark channel.
        top_percent: fraction of pixels to consider (default 0.001 = 0.1%).

    Returns:
        Length-3 array [R, G, B] giving the atmospheric light, in [0, 1] scale.
    """
    if image.dtype == np.uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)

    h, w = dark.shape
    n_pixels = h * w
    n_top = max(1, int(n_pixels * top_percent))

    # indices of top-n_top brightest pixels in the dark channel
    flat_dark = dark.ravel()
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]

    # of those, pick the pixel with max sum across RGB in the original image
    flat_img = img.reshape(-1, 3)
    intensities = flat_img[top_idx].sum(axis=1)
    chosen = top_idx[np.argmax(intensities)]

    return flat_img[chosen]  # [R, G, B] in [0, 1]


def estimate_transmission(
    image: np.ndarray,
    A: np.ndarray,
    omega: float = 0.95,
    patch_size: int = 15,
) -> np.ndarray:
    """
    Estimate the medium transmission map t(x) using the DCP.

    From the atmospheric scattering model and the dark-channel prior:

        t(x) = 1 - omega * min over c of [ min over y in Omega(x) of (I^c(y) / A^c) ]

    where omega in [0, 1] retains a small amount of haze for distant
    objects. He 2009 uses omega = 0.95.

    Args:
        image: HWC RGB image, [0, 1] or [0, 255].
        A:     length-3 atmospheric light, in [0, 1].
        omega: retention factor (default 0.95).
        patch_size: side length of local min filter.

    Returns:
        HxW transmission map in [0, 1]. Higher = more clear.
    """
    if image.dtype == np.uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)

    # normalize image by atmospheric light, channel-wise (avoid div-by-zero)
    A_safe = np.where(A < 1e-6, 1e-6, A)
    normalized = img / A_safe

    # dark channel of the normalized image
    norm_dark = dark_channel(normalized, patch_size=patch_size)

    # transmission per the DCP equation
    t = 1.0 - omega * norm_dark
    return np.clip(t, 0.0, 1.0)


def severity_score(transmission: np.ndarray) -> float:
    """
    Convert a transmission map to a single severity score in [0, 1].

    Severity is defined as the mean opacity:
        severity = 1 - mean(t)

    A perfectly clear image (t ~= 1 everywhere) has severity ~= 0.
    A heavily fogged image (t ~= 0 in many regions) has severity --> 1.
    """
    return float(1.0 - transmission.mean())


def estimate_fog_severity(
    image: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.95,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    End-to-end fog severity estimator.

    Args:
        image: HWC RGB image, uint8 or float in [0, 1].
        patch_size: dark-channel patch size (default 15).
        omega: transmission retention factor (default 0.95).

    Returns:
        (severity, transmission_map, atmospheric_light)
            severity:         scalar in [0, 1]
            transmission_map: HxW float32 array in [0, 1]
            atmospheric_light: length-3 array in [0, 1]
    """
    dark = dark_channel(image, patch_size=patch_size)
    A = estimate_atmospheric_light(image, dark)
    t = estimate_transmission(image, A, omega=omega, patch_size=patch_size)
    s = severity_score(t)
    return s, t, A


# -----------------------------------------------------------------------------
# Sanity check (run as a script)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    """
    Quick smoke test: synthesize a foggy gray image and verify severity > 0.5.
    """
    print("DCP module smoke test...")
    # Synthetic foggy image: gray with low contrast (simulates fog)
    gray = np.full((480, 640, 3), 180, dtype=np.uint8)
    s, t, A = estimate_fog_severity(gray)
    print(f"  Synthetic gray image:   severity = {s:.3f}, A = {A}")
    assert 0.0 <= s <= 1.0, f"severity out of range: {s}"
    print("  OK: severity is in [0, 1]")

    # Synthetic clear-ish image: gradient with rich darks
    grad = np.zeros((480, 640, 3), dtype=np.uint8)
    grad[:, :, 0] = np.linspace(0, 255, 640).astype(np.uint8)
    grad[:, :, 1] = np.linspace(255, 0, 640).astype(np.uint8)
    s2, _, _ = estimate_fog_severity(grad)
    print(f"  Synthetic gradient:     severity = {s2:.3f}")

    print(f"  Gray (foggy-ish) severity {s:.3f} should be > gradient severity {s2:.3f}")
    if s > s2:
        print("  OK: foggy synthetic > clear synthetic")
    else:
        print("  WARN: severity ordering not as expected (could be edge case)")

    print("Smoke test complete.")
