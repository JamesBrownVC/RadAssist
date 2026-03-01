"""
Medical Imaging Utilities
==========================

MCP-style TOOL: handles all DICOM image processing and visualization.

Functions:
    - extract_segmentation_findings: DICOM SEG → list of {id, diameter_mm}
    - generate_mip_overlay: CT + SEG → neon-green MIP PNG
    - plot_tumor_kinetics: historical diameters + forecast → evolution PNG
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def extract_segmentation_findings(
    dicom_dir: str | Path,
    seg_file: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """
    Extract nodule measurements from DICOM segmentation files.

    Scans the directory for DICOM SEG files and extracts the
    physical dimensions of each segmented region.

    Args:
        dicom_dir: Path to the folder containing DICOM series
        seg_file: Optional explicit path to a DICOM SEG file

    Returns:
        List of findings: [{id: str, diameter_mm: float, location: str}, ...]
    """
    findings = []

    try:
        import pydicom

        # If explicit seg file provided, use it
        if seg_file and Path(seg_file).exists():
            seg_paths = [Path(seg_file)]
        else:
            # Scan for SEG files
            dicom_path = Path(dicom_dir)
            if not dicom_path.exists():
                logger.warning(f"DICOM directory not found: {dicom_dir}")
                return findings

            seg_paths = []
            for dcm_file in dicom_path.rglob("*.dcm"):
                try:
                    ds = pydicom.dcmread(str(dcm_file), stop_before_pixels=True)
                    if hasattr(ds, 'Modality') and ds.Modality == 'SEG':
                        seg_paths.append(dcm_file)
                except Exception:
                    continue

        # Process each SEG file
        for seg_path in seg_paths:
            try:
                ds = pydicom.dcmread(str(seg_path))
                if not hasattr(ds, 'SegmentSequence'):
                    continue

                pixel_spacing = None
                if hasattr(ds, 'SharedFunctionalGroupsSequence'):
                    shared = ds.SharedFunctionalGroupsSequence[0]
                    if hasattr(shared, 'PixelMeasuresSequence'):
                        pm = shared.PixelMeasuresSequence[0]
                        pixel_spacing = (
                            float(pm.PixelSpacing[0]),
                            float(pm.PixelSpacing[1]),
                        )

                for i, seg in enumerate(ds.SegmentSequence):
                    seg_label = getattr(seg, 'SegmentLabel', f'SEG-{i + 1}')
                    seg_number = getattr(seg, 'SegmentNumber', i + 1)

                    # Extract measurement from tracking identifiers if available
                    diameter = None
                    if hasattr(seg, 'SegmentDescription'):
                        desc = seg.SegmentDescription
                        # Try to parse diameter from description
                        import re
                        match = re.search(r'(\d+\.?\d*)\s*mm', desc, re.IGNORECASE)
                        if match:
                            diameter = float(match.group(1))

                    # Compute from pixel data if no explicit measurement
                    if diameter is None and pixel_spacing:
                        try:
                            pixel_array = ds.pixel_array
                            if pixel_array.ndim == 3:
                                seg_mask = pixel_array[i] if i < pixel_array.shape[0] else pixel_array[0]
                            else:
                                seg_mask = pixel_array

                            if seg_mask.any():
                                rows = np.any(seg_mask, axis=1)
                                cols = np.any(seg_mask, axis=0)
                                rmin, rmax = np.where(rows)[0][[0, -1]]
                                cmin, cmax = np.where(cols)[0][[0, -1]]
                                height_mm = (rmax - rmin) * pixel_spacing[0]
                                width_mm = (cmax - cmin) * pixel_spacing[1]
                                diameter = max(height_mm, width_mm)
                        except Exception as e:
                            logger.debug(f"Could not compute diameter from pixels: {e}")

                    if diameter is None:
                        diameter = 0.0

                    findings.append({
                        "id": f"F{seg_number}",
                        "diameter_mm": round(diameter, 1),
                        "location": seg_label,
                    })

            except Exception as e:
                logger.warning(f"Error processing SEG file {seg_path}: {e}")

    except ImportError:
        logger.warning("pydicom not installed. Cannot process DICOM files.")

    return findings


def generate_mip_overlay(
    ct_dir: str | Path,
    seg_file: str | Path,
    output_path: str | Path = "mip.png",
) -> Optional[str]:
    """
    Generate a Maximum Intensity Projection (MIP) with green segmentation overlay.

    Args:
        ct_dir: Path to CT DICOM series directory
        seg_file: Path to the DICOM SEG file
        output_path: Where to save the output PNG

    Returns:
        Path to the saved image, or None if failed
    """
    try:
        import pydicom
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ct_path = Path(ct_dir)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Load CT slices
        ct_slices = []
        for dcm_file in sorted(ct_path.glob("*.dcm")):
            try:
                ds = pydicom.dcmread(str(dcm_file))
                if hasattr(ds, 'Modality') and ds.Modality == 'CT':
                    ct_slices.append(ds)
            except Exception:
                continue

        if not ct_slices:
            logger.warning("No CT slices found.")
            return None

        # Sort by instance number
        ct_slices.sort(key=lambda s: int(getattr(s, 'InstanceNumber', 0)))

        # Build 3D volume
        ct_volume = np.stack([s.pixel_array.astype(np.float32) for s in ct_slices])

        # Apply HU windowing
        if hasattr(ct_slices[0], 'RescaleSlope'):
            ct_volume = ct_volume * float(ct_slices[0].RescaleSlope) + float(ct_slices[0].RescaleIntercept)

        # MIP projection (coronal view)
        mip_ct = np.max(ct_volume, axis=1)
        mip_ct = np.clip(mip_ct, -1000, 500)

        # Load segmentation
        seg_ds = pydicom.dcmread(str(seg_file))
        seg_volume = seg_ds.pixel_array.astype(np.float32)

        # MIP of segmentation
        if seg_volume.ndim == 3:
            mip_seg = np.max(seg_volume, axis=1) if seg_volume.shape[1] == ct_volume.shape[1] else np.max(seg_volume, axis=0)
        else:
            mip_seg = seg_volume

        # Create overlay
        fig = plt.figure(figsize=(10, 10), facecolor='black')
        ax = fig.add_subplot(111)

        ax.imshow(mip_ct, cmap='gray', interpolation='bicubic')

        # Green overlay with 50% opacity
        overlay = np.zeros((*mip_ct.shape, 4))
        if mip_seg.shape == mip_ct.shape:
            overlay[mip_seg > 0] = [0, 1, 0, 0.5]
        ax.imshow(overlay, interpolation='nearest')

        ax.set_title("MIP CT + Segmentation Overlay", color="white", fontsize=14)
        ax.axis('off')

        plt.savefig(str(output_path), bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=300)
        plt.close(fig)

        logger.info(f"MIP image saved: {output_path}")
        return str(output_path)

    except ImportError as e:
        logger.warning(f"Missing dependency for MIP generation: {e}")
        return None
    except Exception as e:
        logger.warning(f"MIP generation failed: {e}")
        return None


def plot_tumor_kinetics(
    diameter_history: Dict[str, List[float]],
    patient_id: str,
    timepoints: Optional[List[str]] = None,
    forecast: Optional[Dict[str, List[float]]] = None,
    forecast_ci: Optional[Dict[str, Dict[str, List[float]]]] = None,
    output_path: Optional[str | Path] = None,
) -> Optional[str]:
    """
    Plot tumor diameter evolution with optional trajectory forecast.

    Args:
        diameter_history: {lesion_label: [d1, d2, ...]} measurements over time
        patient_id: Patient ID for the title
        timepoints: Optional labels for x-axis (e.g., ["Baseline", "M3", "M6"])
        forecast: Optional {lesion_label: [forecast_d1, ...]} predictions
        forecast_ci: Optional confidence intervals {lesion: {lower: [...], upper: [...]}}
        output_path: Where to save. Defaults to f"evolution_patient_{patient_id}.png"

    Returns:
        Path to saved plot, or None if failed
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if output_path is None:
            output_path = f"evolution_patient_{patient_id}.png"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 6))
        fig.patch.set_facecolor('#0a0e17')
        ax.set_facecolor('#111827')

        colors = ['#00d4aa', '#3b82f6', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899']

        for i, (label, diameters) in enumerate(diameter_history.items()):
            color = colors[i % len(colors)]
            T = len(diameters)
            x_hist = list(range(T))

            ax.plot(x_hist, diameters, 'o-', color=color, linewidth=2,
                    markersize=8, label=label, zorder=3)

            # Add forecast if available
            if forecast and label in forecast:
                f_vals = forecast[label]
                H = len(f_vals)
                x_fore = list(range(T - 1, T + H))
                y_fore = [diameters[-1]] + f_vals

                ax.plot(x_fore, y_fore, '--', color=color, linewidth=2,
                        alpha=0.6, zorder=2)
                ax.scatter(x_fore[1:], f_vals, color=color, marker='D',
                           s=50, alpha=0.6, zorder=3)

                # Confidence intervals
                if forecast_ci and label in forecast_ci:
                    ci = forecast_ci[label]
                    ax.fill_between(
                        x_fore[1:], ci["lower"], ci["upper"],
                        color=color, alpha=0.1, zorder=1
                    )

        # X-axis labels
        max_t = max(len(d) for d in diameter_history.values())
        if forecast:
            max_h = max(len(f) for f in forecast.values())
            max_t += max_h

        if timepoints:
            ax.set_xticks(range(len(timepoints)))
            ax.set_xticklabels(timepoints, fontsize=10, color='#94a3b8')
        else:
            ax.set_xticks(range(max_t))
            labels = [f"T{i}" for i in range(max_t)]
            ax.set_xticklabels(labels, fontsize=10, color='#94a3b8')

        ax.set_xlabel("Timepoint", fontsize=12, color='#94a3b8')
        ax.set_ylabel("Diameter (mm)", fontsize=12, color='#94a3b8')
        ax.set_title(f"Tumor Kinetics — Patient {patient_id}", fontsize=14,
                     color='white', fontweight='bold')

        ax.tick_params(colors='#64748b')
        ax.spines['bottom'].set_color('#333')
        ax.spines['left'].set_color('#333')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.1, color='white')

        # Add forecast region label
        if forecast:
            n_hist = max(len(d) for d in diameter_history.values())
            ax.axvspan(n_hist - 0.5, max_t - 0.5, alpha=0.05, color='#00d4aa',
                       label='Forecast Region')

        ax.legend(loc='upper left', fontsize=10,
                  facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')

        plt.tight_layout()
        plt.savefig(str(output_path), dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)

        logger.info(f"Kinetics plot saved: {output_path}")
        return str(output_path)

    except ImportError as e:
        logger.warning(f"Missing dependency for plotting: {e}")
        return None
    except Exception as e:
        logger.warning(f"Plotting failed: {e}")
        return None
