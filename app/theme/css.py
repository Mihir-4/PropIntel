"""Global CSS injection."""
from app.theme.styles import COLORS


GLOBAL_CSS = f"""
<style>
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    
    .main .block-container {{
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}
    
    h1 {{
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        font-size: 2.25rem !important;
        letter-spacing: -0.025em;
        margin-bottom: 0.5rem !important;
    }}
    
    h2 {{
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        font-size: 1.5rem !important;
        letter-spacing: -0.02em;
        margin-top: 2rem !important;
        margin-bottom: 1rem !important;
    }}
    
    h3 {{
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        font-size: 1.125rem !important;
        margin-top: 1.5rem !important;
    }}
    
    p, span, div {{
        font-family: 'Inter', sans-serif;
        color: {COLORS["text_secondary"]};
    }}
    
    div[data-testid="stMetric"] {{
        background: {COLORS["bg_secondary"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        transition: all 0.2s ease;
    }}
    
    div[data-testid="stMetric"]:hover {{
        border-color: {COLORS["primary"]};
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
    }}
    
    div[data-testid="stMetricLabel"] {{
        color: {COLORS["text_muted"]} !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    
    div[data-testid="stMetricValue"] {{
        color: {COLORS["text_primary"]} !important;
        font-size: 1.875rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }}
    
    .stButton > button {{
        background: {COLORS["primary"]};
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.625rem 1.25rem;
        font-weight: 600;
        font-size: 0.875rem;
        transition: all 0.15s ease;
    }}
    
    .stButton > button:hover {{
        background: {COLORS["primary_dark"]};
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }}
    
    div[data-baseweb="select"] > div,
    .stTextInput input,
    .stNumberInput input {{
        border-radius: 8px !important;
        border-color: {COLORS["border_dark"]} !important;
    }}
    
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        border: none;
        border-radius: 0;
        padding: 0.75rem 1rem;
        font-weight: 500;
        color: {COLORS["text_secondary"]};
    }}
    
    .stTabs [aria-selected="true"] {{
        color: {COLORS["primary"]} !important;
        border-bottom: 2px solid {COLORS["primary"]} !important;
        background: transparent !important;
    }}
    
    section[data-testid="stSidebar"] {{
        background: {COLORS["bg_secondary"]};
        border-right: 1px solid {COLORS["border"]};
    }}
    
    hr {{
        border-color: {COLORS["border"]} !important;
        margin: 2rem 0 !important;
    }}
    
    .badge {{
        display: inline-block;
        padding: 0.375rem 0.875rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    
    .badge-buy   {{ background: {COLORS["success_light"]}; color: {COLORS["success"]}; }}
    .badge-hold  {{ background: {COLORS["warning_light"]}; color: {COLORS["warning"]}; }}
    .badge-sell  {{ background: {COLORS["danger_light"]}; color: {COLORS["danger"]}; }}
    .badge-high  {{ background: {COLORS["success_light"]}; color: {COLORS["success"]}; }}
    .badge-med   {{ background: {COLORS["warning_light"]}; color: {COLORS["warning"]}; }}
    .badge-low   {{ background: {COLORS["danger_light"]}; color: {COLORS["danger"]}; }}
    
    .info-card {{
        background: {COLORS["bg_secondary"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.75rem 0;
    }}
    
    .info-card-title {{
        font-size: 0.75rem;
        font-weight: 600;
        color: {COLORS["text_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }}
    
    .info-card-value {{
        font-size: 1.5rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        letter-spacing: -0.025em;
    }}
    
    .section-header {{
        font-size: 1.5rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        margin-top: 2rem;
        margin-bottom: 0.5rem;
    }}
    
    .section-subtitle {{
        color: {COLORS["text_muted"]};
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
    }}
        /* ── Dataframe selection radio (the circle on left of each row) ── */
    div[data-testid="stDataFrame"] [role="radio"],
    div[data-testid="stDataFrame"] [type="radio"],
    div[data-testid="stDataFrame"] [type="checkbox"] {{
        accent-color: {COLORS["primary"]} !important;
        width: 18px !important;
        height: 18px !important;
        cursor: pointer !important;
    }}
    
    /* Make the row-selection cell wider and centered */
    div[data-testid="stDataFrame"] [data-testid="stDataFrameCell"]:first-child {{
        background: {COLORS["bg_secondary"]} !important;
    }}
    
    /* ── Custom checkboxes (form checkboxes in Custom Property tab) ── */
    .stCheckbox label > div:first-child {{
        border: 2px solid {COLORS["border_dark"]} !important;
        border-radius: 4px !important;
        background: {COLORS["bg"]} !important;
        transition: all 0.15s ease !important;
    }}
    
    .stCheckbox label > div:first-child:hover {{
        border-color: {COLORS["primary"]} !important;
    }}
    
    /* When checkbox is checked */
    .stCheckbox label [aria-checked="true"] {{
        background: {COLORS["primary"]} !important;
        border-color: {COLORS["primary"]} !important;
    }}
    
    /* Better checkbox label text */
    .stCheckbox label p {{
        color: {COLORS["text_primary"]} !important;
        font-weight: 500 !important;
    }}
    
    /* ── Dataframe toolbar (search/download/fullscreen) buttons ── */
    div[data-testid="stElementToolbar"] button {{
        background: {COLORS["bg_secondary"]} !important;
        border: 1px solid {COLORS["border"]} !important;
        border-radius: 6px !important;
        color: {COLORS["text_primary"]} !important;
        opacity: 1 !important;
    }}
    
    div[data-testid="stElementToolbar"] button:hover {{
        background: {COLORS["primary_light"]} !important;
        border-color: {COLORS["primary"]} !important;
    }}
    
    div[data-testid="stElementToolbar"] button svg {{
        fill: {COLORS["text_primary"]} !important;
        color: {COLORS["text_primary"]} !important;
    }}
    
    /* Dataframe row hover */
    div[data-testid="stDataFrame"] tbody tr:hover {{
        background: {COLORS["primary_light"]} !important;
    }}
    
    /* Selected row */
    div[data-testid="stDataFrame"] tbody tr[aria-selected="true"] {{
        background: {COLORS["primary_light"]} !important;
    }}
    
    /* File uploader */
    section[data-testid="stFileUploader"] {{
        background: {COLORS["bg_secondary"]};
        border: 2px dashed {COLORS["border_dark"]};
        border-radius: 12px;
        padding: 1rem;
    }}
    
    section[data-testid="stFileUploader"]:hover {{
        border-color: {COLORS["primary"]};
        background: {COLORS["primary_light"]};
    }}
    
    /* Download button distinct from primary action */
    .stDownloadButton > button {{
        background: {COLORS["bg"]} !important;
        color: {COLORS["primary"]} !important;
        border: 1px solid {COLORS["primary"]} !important;
    }}
    
    .stDownloadButton > button:hover {{
        background: {COLORS["primary_light"]} !important;
    }}
    
    /* Form submit button stays primary blue */
    button[kind="primaryFormSubmit"],
    button[kind="secondaryFormSubmit"] {{
        background: {COLORS["primary"]} !important;
        color: white !important;
        border: none !important;
    }}
    /* ── Ranking Cards ─────────────────────────────────────────────── */
    .rank-card {{
        background: {COLORS["bg"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.75rem;
        transition: all 0.2s ease;
        display: flex;
        align-items: center;
        gap: 1.5rem;
    }}
    
    .rank-card:hover {{
        border-color: {COLORS["primary"]};
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
        transform: translateY(-1px);
    }}
    
    .rank-number {{
        font-size: 2rem;
        font-weight: 800;
        color: {COLORS["primary"]};
        min-width: 50px;
        letter-spacing: -0.04em;
    }}
    
    .rank-content {{
        flex: 1;
        display: grid;
        grid-template-columns: 2fr 1fr 1fr 1fr 1fr;
        gap: 1rem;
        align-items: center;
    }}
    
    .rank-property-name {{
        font-size: 1rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        line-height: 1.3;
    }}
    
    .rank-property-meta {{
        font-size: 0.8rem;
        color: {COLORS["text_muted"]};
        margin-top: 0.25rem;
    }}
    
    .rank-metric-label {{
        font-size: 0.7rem;
        color: {COLORS["text_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }}
    
    .rank-metric-value {{
        font-size: 1rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
    }}
    
    .rank-metric-value.positive {{
        color: {COLORS["success"]};
    }}
    
    .rank-metric-value.negative {{
        color: {COLORS["danger"]};
    }}
    
    .rank-score-pill {{
        background: {COLORS["primary_light"]};
        color: {COLORS["primary_dark"]};
        padding: 0.5rem 0.875rem;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 700;
        text-align: center;
        min-width: 70px;
    }}
    
    .rank-rec-pill {{
        padding: 0.375rem 0.75rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        text-align: center;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    
    .rank-rec-buy   {{ background: {COLORS["success_light"]}; color: {COLORS["success"]}; }}
    .rank-rec-hold  {{ background: {COLORS["warning_light"]}; color: {COLORS["warning"]}; }}
    .rank-rec-sell  {{ background: {COLORS["danger_light"]}; color: {COLORS["danger"]}; }}
    
    /* Number input styling */
    .stNumberInput > div > div > input {{
        text-align: center !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }}
    
    .stNumberInput button {{
        background: {COLORS["bg_secondary"]} !important;
        border: 1px solid {COLORS["border_dark"]} !important;
    }}
    
    /* Better section spacing */
    .section-header {{
        font-size: 1.5rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        margin-top: 2.5rem !important;
        margin-bottom: 0.5rem !important;
    }}
    
    .section-subtitle {{
        color: {COLORS["text_muted"]};
        font-size: 0.9rem;
        margin-bottom: 1.5rem !important;
    }}
    /* ── Equal-height decision factor cards ────────────────────────── */
    .factor-card {{
        background: {COLORS["bg_secondary"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        height: 160px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: all 0.2s ease;
    }}
    
    .factor-card:hover {{
        border-color: {COLORS["primary"]};
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
    }}
    
    .factor-label {{
        color: {COLORS["text_muted"]};
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    
    .factor-value {{
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -0.02em;
        margin-top: 0.25rem;
        flex: 1;
        display: flex;
        align-items: center;
    }}
    
    .factor-sub {{
        color: {COLORS["text_muted"]};
        font-size: 0.75rem;
        margin-top: 0.25rem;
    }}
</style>
"""


def inject_css(st):
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)