"""Responsive CSS styles and lightweight HTML components for PC and mobile viewports."""

from __future__ import annotations

import html
import streamlit as st

CUSTOM_CSS = """
<style>
/* Compact, single-screen layout with generous mobile touch targets */
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
    max-width: 1280px !important;
}

/* Header banner */
.omr-hero {
    background: linear-gradient(135deg, #1b365d 0%, #274c77 55%, #326295 100%);
    color: #ffffff;
    padding: 0.95rem 1.25rem;
    border-radius: 12px;
    margin-bottom: 0.9rem;
    box-shadow: 0 2px 10px rgba(27, 54, 93, 0.14);
}
.omr-hero h1 {
    margin: 0;
    font-size: 1.38rem;
    font-weight: 700;
    line-height: 1.3;
    color: #ffffff;
}
.omr-hero p {
    margin: 0.28rem 0 0 0;
    font-size: 0.9rem;
    color: #e2e8f0;
    line-height: 1.4;
}

/* Section headings */
.omr-section-title {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 1.04rem;
    font-weight: 700;
    color: #1e293b;
    margin: 0.5rem 0 0.45rem 0;
    padding-bottom: 0.25rem;
    border-bottom: 2px solid #e2e8f0;
}

/* Touch-friendly buttons */
.stButton > button,
.stDownloadButton > button {
    min-height: 44px !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    width: 100%;
    transition: transform 0.08s ease, box-shadow 0.15s ease;
}
.stButton > button:active,
.stDownloadButton > button:active {
    transform: scale(0.99);
}

/* Compact KPI cards */
.omr-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.5rem 0 0.85rem 0;
}
.omr-kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    text-align: center;
}
.omr-kpi-label {
    font-size: 0.78rem;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 0.15rem;
}
.omr-kpi-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
}
.omr-kpi-value.ok { color: #15803d; }
.omr-kpi-value.err { color: #b91c1c; }

/* Legend pills for graded sheet */
.omr-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.35rem 0 0.65rem 0;
    font-size: 0.82rem;
}
.omr-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    font-weight: 600;
    border: 1px solid transparent;
}
.omr-pill-ok { background: #dcfce7; color: #166534; border-color: #bbf7d0; }
.omr-pill-wrong { background: #fee2e2; color: #991b1b; border-color: #fecaca; }
.omr-pill-key { background: #dbeafe; color: #1e40af; border-color: #bfdbfe; }
.omr-pill-blank { background: #fef9c3; color: #854d0e; border-color: #fde047; }
.omr-pill-multi { background: #ffedd5; color: #9a3412; border-color: #fed7aa; }

/* Ensure images and tables scale smoothly to container width */
[data-testid="stImage"] img {
    max-width: 100% !important;
    height: auto !important;
    border-radius: 8px;
    border: 1px solid #e2e8f0;
}
[data-testid="stDataFrame"] {
    width: 100% !important;
}

/* Mobile viewport adjustments (<= 768px) */
@media (max-width: 768px) {
    .block-container {
        padding-top: 0.6rem !important;
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }
    .omr-hero {
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
    }
    .omr-hero h1 {
        font-size: 1.12rem;
    }
    .omr-hero p {
        font-size: 0.82rem;
    }
    .omr-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.5rem;
    }
    .omr-kpi-value {
        font-size: 1.1rem;
    }
    .stButton > button,
    .stDownloadButton > button {
        min-height: 48px !important;
        font-size: 0.95rem !important;
    }
}
</style>
"""


def inject_custom_css() -> None:
    """Inject responsive CSS rules into the current Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero_header(title: str, subtitle: str) -> None:
    """Render the compact top header banner."""
    st.markdown(
        f"""
        <div class="omr-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Render a clean section divider header."""
    st.markdown(
        f'<div class="omr-section-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(
    total_pages: int,
    ok_count: int,
    error_count: int,
    avg_score_10: str,
) -> None:
    """Render a responsive 4-card (2x2 on mobile) batch summary KPI strip."""
    st.markdown(
        f"""
        <div class="omr-kpi-grid">
            <div class="omr-kpi-card">
                <div class="omr-kpi-label">Tổng số trang</div>
                <div class="omr-kpi-value">{total_pages}</div>
            </div>
            <div class="omr-kpi-card">
                <div class="omr-kpi-label">Chấm thành công</div>
                <div class="omr-kpi-value ok">{ok_count}</div>
            </div>
            <div class="omr-kpi-card">
                <div class="omr-kpi-label">Bỏ qua do lỗi</div>
                <div class="omr-kpi-value err">{error_count}</div>
            </div>
            <div class="omr-kpi-card">
                <div class="omr-kpi-label">Điểm TB (Thang 10)</div>
                <div class="omr-kpi-value">{html.escape(avg_score_10)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_color_legend() -> None:
    """Render color legend pills matching draw_graded_sheet() annotations."""
    st.markdown(
        """
        <div class="omr-legend">
            <span class="omr-pill omr-pill-ok">● Xanh lá: Tô đúng</span>
            <span class="omr-pill omr-pill-wrong">● Đỏ: Tô sai</span>
            <span class="omr-pill omr-pill-key">● Xanh dương: Đáp án đúng</span>
            <span class="omr-pill omr-pill-blank">● Vàng: Trống / Quá mờ</span>
            <span class="omr-pill omr-pill-multi">● Cam: Tô trùng</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
