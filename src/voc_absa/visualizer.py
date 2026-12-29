"""Static 300-dpi distortion-free matplotlib visualizations for VoC & ABSA."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

_NAVY = "#1B2A4A"
_BLUE = "#0F4C81"
_TEAL = "#1B9E77"
_AMBER = "#D97706"
_RED = "#B91C1C"
_SLATE = "#64748B"
_LIGHT_BG = "#F8FAFC"


class VoCVisualizer:
    """Generates five 300-dpi analytical PNG charts without plt.show()."""

    def __init__(self, charts_dir: Path, images_dir: Path | None = None, dpi: int = 300) -> None:
        """Initialize the chart exporter.

        Args:
            charts_dir: Output directory for generated chart PNGs.
            images_dir: Optional tracked portfolio images/ directory for mirroring.
            dpi: Export resolution in dots per inch (default: 300).
        """
        self.charts_dir = Path(charts_dir)
        self.images_dir = Path(images_dir) if images_dir is not None else None
        self.dpi = dpi

    def render_all(self, summary: dict[str, Any]) -> list[Path]:
        """Render all 5 standard VoC charts from the reconciled summary dictionary.

        Args:
            summary: Reconciled dictionary emitted by VoCAnalyzer.

        Returns:
            List of generated PNG file paths inside charts_dir.
        """
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        paths = [
            self._plot_dq_waterfall(summary["cleaning_report"]),
            self._plot_pain_point_matrix(summary["aspect_summary"]),
            self._plot_rating_gap(summary["aspect_summary"]),
            self._plot_monthly_negative_trend(summary["monthly_trends"]),
            self._plot_brand_nss_heatmap(summary["brand_aspect_nss"]),
        ]
        if self.images_dir is not None:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            for src_path in paths:
                shutil.copy2(src_path, self.images_dir / src_path.name)
        logger.info("Rendered %d charts at %d dpi.", len(paths), self.dpi)
        return paths

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """Save figure cleanly and close memory handles."""
        out_path = self.charts_dir / filename
        fig.savefig(out_path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out_path

    def _plot_dq_waterfall(self, report: dict[str, Any]) -> Path:
        """Chart 1: Sequential review cleaning & spam/coin-farming waterfall."""
        raw = int(report["raw_rows"])
        dup = int(report["duplicates_removed"])
        meta = int(report["invalid_meta_removed"])
        short = int(report["empty_or_short_removed"])
        spam = int(report["spam_coin_removed"])
        valid = int(report["valid_rows"])

        labels = [
            "Raw Reviews",
            "Duplicate IDs",
            "Invalid Meta",
            "Empty / <5 Chars",
            "Spam / Coin-Farm",
            "Valid Reviews",
        ]
        steps = [raw, -dup, -meta, -short, -spam, valid]
        bottoms = [
            0,
            raw - dup,
            raw - dup - meta,
            raw - dup - meta - short,
            raw - dup - meta - short - spam,
            0,
        ]
        heights = [abs(v) for v in steps]
        colors = [_BLUE, _AMBER, _AMBER, _RED, _RED, _TEAL]

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        ax.set_facecolor(_LIGHT_BG)
        bars = ax.bar(labels, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white")
        ax.set_ylim(0, raw * 1.15 if raw > 0 else 10)
        ax.set_ylabel("Number of Reviews", fontsize=10, color=_NAVY)
        ax.set_title(
            "Data Quality & Spam Filtering Waterfall (Tiki Reviews)",
            fontsize=13,
            fontweight="bold",
            color=_NAVY,
            pad=12,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35, color=_SLATE)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        for idx, (bar, val) in enumerate(zip(bars, steps)):
            y_pos = bottoms[idx] + heights[idx] + max(raw * 0.018, 1)
            prefix = "-" if idx in (1, 2, 3, 4) and val < 0 else ""
            pct = (abs(val) / raw * 100.0) if raw > 0 else 0.0
            label_txt = f"{prefix}{abs(val):,}\n({pct:.1f}%)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=_NAVY,
                fontweight="bold" if idx in (0, 5) else "normal",
            )
        fig.text(
            0.02,
            0.005,
            "Note: Filtering inspects review 'content' only (ignores Tiki auto-generated title).",
            fontsize=8,
            color=_SLATE,
        )
        plt.xticks(rotation=15, ha="right", fontsize=9)
        fig.subplots_adjust(bottom=0.22)
        return self._save(fig, "01_dq_spam_waterfall.png")

    def _plot_pain_point_matrix(self, aspect_rows: list[dict[str, Any]]) -> Path:
        """Chart 2: Priority scatter matrix (Mention Rate % vs Negative Rate %)."""
        specific = [r for r in aspect_rows if r["aspect_key"] != "Other"]
        if not specific:
            specific = aspect_rows

        mentions = [float(r["mention_rate_pct"]) for r in specific]
        neg_rates = [float(r["negative_rate_pct"]) for r in specific]
        nss_vals = [float(r["nss"]) for r in specific]
        names = [r["aspect_key"].replace("_", " ") for r in specific]
        sizes = [max(120.0, float(r["mention_count"]) * 0.35) for r in specific]

        fig, ax = plt.subplots(figsize=(8.8, 5.4))
        ax.set_facecolor(_LIGHT_BG)
        sc = ax.scatter(
            mentions,
            neg_rates,
            s=sizes,
            c=nss_vals,
            cmap="RdYlGn",
            vmin=-100,
            vmax=100,
            edgecolors=_NAVY,
            linewidths=1.0,
            alpha=0.92,
        )
        med_x = float(np.median(mentions)) if mentions else 0.0
        med_y = float(np.median(neg_rates)) if neg_rates else 0.0
        ax.axvline(med_x, color=_SLATE, linestyle="--", linewidth=1.1, alpha=0.8)
        ax.axhline(med_y, color=_SLATE, linestyle="--", linewidth=1.1, alpha=0.8)

        for x, y, name, row in zip(mentions, neg_rates, names, specific):
            if x >= 60:
                offset_xy, ha = (-14, 24), "right"
            else:
                offset_xy, ha = (10, 8), "left"
            ax.annotate(
                f"{name}\n(n={int(row['mention_count']):,}, NSS={float(row['nss']):+.1f})",
                xy=(x, y),
                xytext=offset_xy,
                textcoords="offset points",
                ha=ha,
                fontsize=8.2,
                color=_NAVY,
                fontweight="semibold",
            )

        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Net Sentiment Score (NSS: -100 to +100)", fontsize=9, color=_NAVY)
        ax.set_xlim(left=0, right=max(mentions) * 1.28 if mentions else 10)
        ax.set_ylim(bottom=0, top=max(neg_rates) * 1.30 if neg_rates else 10)
        ax.set_xlabel("Aspect Mention Rate (% of Valid Reviews)", fontsize=10, color=_NAVY)
        ax.set_ylabel("Aspect Negative Rate (% of Mentions)", fontsize=10, color=_NAVY)
        ax.set_title(
            "Pain Point Priority Matrix: Mention Rate vs. Negative Rate",
            fontsize=13,
            fontweight="bold",
            color=_NAVY,
            pad=12,
        )
        ax.grid(linestyle="--", alpha=0.3, color=_SLATE)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.text(
            0.01,
            0.01,
            "Upper-right quadrant = highest priority (frequently mentioned & negatively rated).",
            fontsize=8,
            color=_SLATE,
        )
        return self._save(fig, "02_pain_point_matrix.png")

    def _plot_rating_gap(self, aspect_rows: list[dict[str, Any]]) -> Path:
        """Chart 3: Star rating gap impact per aspect (negative vs non-negative reviews)."""
        specific = [r for r in aspect_rows if r["aspect_key"] != "Other"]
        ordered = sorted(specific, key=lambda r: float(r["rating_gap"]))
        labels = [r["aspect_key"].replace("_", " ") for r in ordered]
        gaps = [float(r["rating_gap"]) for r in ordered]
        colors = [_RED if g < -1.0 else (_AMBER if g < 0 else _TEAL) for g in gaps]

        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        ax.set_facecolor(_LIGHT_BG)
        bars = ax.barh(labels, gaps, color=colors, height=0.58, edgecolor="white")
        ax.axvline(0, color=_NAVY, linewidth=1.1)
        min_gap = min(gaps) if gaps else -1.0
        max_gap = max(gaps) if gaps else 0.2
        ax.set_xlim(min(min_gap * 1.25, -0.5), max(max_gap * 1.25, 0.25))
        ax.set_xlabel("Star Rating Gap (Negative Group Avg - Non-Negative Group Avg)", fontsize=9.5)
        ax.set_title(
            "Star Rating Impact by Aspect Complaint (Review-Grain Anti-Fan-Out)",
            fontsize=12.5,
            fontweight="bold",
            color=_NAVY,
            pad=12,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.35, color=_SLATE)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        for bar, g, row in zip(bars, gaps, ordered):
            offset = -0.06 if g < 0 else 0.06
            ha = "right" if g < 0 else "left"
            ax.text(
                g + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{g:+.2f}★ (n={int(row['negative_review_count']):,})",
                va="center",
                ha=ha,
                fontsize=8.5,
                color=_NAVY,
                fontweight="semibold",
            )
        return self._save(fig, "03_rating_gap_impact.png")

    def _plot_monthly_negative_trend(self, monthly_rows: list[dict[str, Any]]) -> Path:
        """Chart 4: Monthly negative rate trend for top complained aspects (complete months)."""
        complete = [r for r in monthly_rows if r.get("is_complete_month", True)]
        if not complete:
            complete = monthly_rows

        # Select last 12 complete months with >= 25 total aspect mentions to avoid tiny-n noise.
        month_totals: dict[str, int] = {}
        for row in complete:
            ym = row["year_month"]
            month_totals[ym] = month_totals.get(ym, 0) + int(row["mention_count"])
        active_months = sorted(m for m, tot in month_totals.items() if tot >= 25)
        months = active_months[-12:] if len(active_months) >= 4 else sorted(month_totals)[-12:]
        aspect_totals: dict[str, int] = {}
        for row in complete:
            ak = row["aspect_key"]
            if ak == "Other" or row["year_month"] not in months:
                continue
            aspect_totals[ak] = aspect_totals.get(ak, 0) + int(row["mention_count"])
        top_aspects = [
            k for k, _ in sorted(aspect_totals.items(), key=lambda kv: kv[1], reverse=True)[:4]
        ]

        lookup: dict[tuple[str, str], float] = {
            (r["year_month"], r["aspect_key"]): float(r["negative_rate_pct"]) for r in complete
        }
        palette = [_RED, _BLUE, _AMBER, _TEAL]

        fig, ax = plt.subplots(figsize=(9.6, 5.2))
        ax.set_facecolor(_LIGHT_BG)
        x_idx = np.arange(len(months))
        for color, aspect in zip(palette, top_aspects):
            y_vals = [lookup.get((m, aspect), np.nan) for m in months]
            ax.plot(
                x_idx,
                y_vals,
                marker="o",
                linewidth=2.0,
                markersize=5,
                color=color,
                label=aspect.replace("_", " "),
            )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(months, rotation=30, ha="right", fontsize=8.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Aspect Negative Rate (%)", fontsize=10, color=_NAVY)
        ax.set_title(
            "Monthly Negative Sentiment Trend — Top 4 Aspects (Active Complete Months)",
            fontsize=12.5,
            fontweight="bold",
            color=_NAVY,
            pad=12,
        )
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color=_SLATE)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.text(
            0.02,
            0.005,
            "Includes complete months with >= 25 total aspect mentions; partial boundary excluded.",
            fontsize=8,
            color=_SLATE,
        )
        fig.subplots_adjust(bottom=0.22)
        return self._save(fig, "04_monthly_negative_trend.png")

    def _plot_brand_nss_heatmap(self, brand_rows: list[dict[str, Any]]) -> Path:
        """Chart 5: Brand x Aspect Net Sentiment Score (NSS) matrix heatmap."""
        filtered = [r for r in brand_rows if r["aspect_key"] != "Other"]
        if not filtered:
            filtered = brand_rows

        brand_counts: dict[str, int] = {}
        for r in filtered:
            brand_counts[r["brand"]] = brand_counts.get(r["brand"], 0) + int(r["mention_count"])
        brands = [
            b for b, _ in sorted(brand_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
        ]
        aspects = sorted({r["aspect_key"] for r in filtered})
        nss_lookup = {(r["brand"], r["aspect_key"]): float(r["nss"]) for r in filtered}
        cnt_lookup = {(r["brand"], r["aspect_key"]): int(r["mention_count"]) for r in filtered}

        matrix = np.full((len(brands), len(aspects)), np.nan)
        for i, b in enumerate(brands):
            for j, a in enumerate(aspects):
                if (b, a) in nss_lookup and cnt_lookup[(b, a)] >= 5:
                    matrix[i, j] = nss_lookup[(b, a)]

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        cmap = plt.cm.RdYlGn.with_extremes(bad="#E2E8F0")
        im = ax.imshow(matrix, cmap=cmap, vmin=-100, vmax=100, aspect="auto")

        ax.set_xticks(np.arange(len(aspects)))
        ax.set_xticklabels([a.replace("_", "\n") for a in aspects], fontsize=9, color=_NAVY)
        ax.set_yticks(np.arange(len(brands)))
        ax.set_yticklabels(brands, fontsize=9.5, color=_NAVY)
        ax.set_title(
            "Brand × Aspect Net Sentiment Score (NSS, cells with n ≥ 5)",
            fontsize=12.5,
            fontweight="bold",
            color=_NAVY,
            pad=12,
        )

        for i in range(len(brands)):
            for j in range(len(aspects)):
                val = matrix[i, j]
                if np.isnan(val):
                    txt = "n<5"
                    txt_color = _SLATE
                else:
                    n_cnt = cnt_lookup.get((brands[i], aspects[j]), 0)
                    txt = f"{val:+.0f}\n(n={n_cnt})"
                    txt_color = "#FFFFFF" if abs(val) >= 65 else _NAVY
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=txt_color)

        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("Net Sentiment Score (-100 to +100)", fontsize=9, color=_NAVY)
        return self._save(fig, "05_brand_aspect_nss_heatmap.png")
