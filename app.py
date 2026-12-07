"""Fandom Intelligence Lab, an interactive synthetic audience workflow."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from modeling import (
    DEFAULT_SEED,
    DEFAULT_SIGNAL,
    DEFAULT_THRESHOLD,
    HIGH_SIGNAL,
    LOW_SIGNAL,
    SEGMENTS,
    SURVEY_COLUMNS,
    behavior_features,
    discover_survey_segments,
    fit_behavior_model,
    select_audience,
    simulate_population,
    threshold_curve,
)


NAVY = "#13273d"
MUTED = "#50657a"
PREDICTION_BLUE = "#28569b"
ACTIVATION_PLUM = "#794878"
GRID = "#e6edf2"
COLORS = ("#4c6888", "#087f76", "#a14e28", "#74549e")
HEAT_SCALE = [(0, "#f1f7fa"), (0.56, "#9edbd2"), (0.80, "#247b72"), (1, "#08675f")]
CONFUSION_SCALE = [(0, "#eef4fc"), (0.50, "#9dbce9"), (0.78, "#3769ac"), (1, PREDICTION_BLUE)]
HEAT_LABELS = ("Narrative", "Attachment", "Collecting", "Community", "Viewing", "New experiences")
STRATEGIES = (
    ("Low-commitment discovery", "Test a short standalone teaser with a clear premise and an easy next step."),
    ("Story-focused trailer", "Test a trailer that opens on a character decision and teases what happens next."),
    ("Collectible announcement", "Test a product reveal that highlights craftsmanship and details from the story world."),
    ("Shared fan experience", "Test an invitation to a watch-along, fan discussion, or community event."),
)

PERSONAS = (
    ("📺", "Tunes in when a title catches their eye or someone recommends it."),
    ("📖", "Follows character arcs and looks for more of the fictional world."),
    ("🧩", "Looks for collectible items with a connection to the franchise."),
    ("👥", "Enjoys sharing reactions and joining conversations or fan events."),
)
VIEWS = (
    ("Discover what to predict", ":material/search:"),
    ("Predict at scale", ":material/monitoring:"),
    ("From prediction to decision", ":material/ads_click:"),
)
VIEW_TITLES = ("Audience Discovery", "Behavioral Prediction", "Audience Activation")
VIEW_ICONS = ("&#128269;", "&#128200;", "&#127919;")
VIEW_GUIDES = (
    ("Compare the segments", "Use the heatmap for survey differences, then scroll to see how those groups overlap in behavior space."),
    ("Try both signal presets", "Compare holdout macro-F1 with survey agreement as you move between Low signal and High signal."),
    ("Explore the cutoff", "Choose an audience and raise the minimum probability. Watch how precision and the number selected change."),
)

PAGE_STYLE = """
<style>
:root { --navy: #13273d; --muted: #50657a; --teal: #087f76; --rule: #dce7ed;
    --workspace-height: clamp(270px, calc(100dvh - 355px), 680px); --pane-padding: .75rem;
    --toolbar-height: 2.75rem; --pane-gap: .65rem;
    --header-background: radial-gradient(ellipse at 12% 120%, var(--teal) 0%, transparent 48%),
        radial-gradient(ellipse at 94% 115%, #794878 0%, transparent 49%),
        radial-gradient(ellipse at 95% -45%, #456398 0%, transparent 60%), #13273d;
    --workflow-background: radial-gradient(ellipse at 12% 120%, #76c6bf 0%, transparent 48%),
        radial-gradient(ellipse at 94% 115%, #dab7d8 0%, transparent 49%),
        radial-gradient(ellipse at 95% -45%, #8ea9d7 0%, transparent 60%), #c7d9ef;
    --workflow-border: #afc6de; --discovery-tile-title-size: 1rem; }
[data-testid="stAppViewContainer"] { background: #eef4f8; }
[data-testid="stHeader"] { background: #ffffff; }
.block-container { max-width: 1380px; padding: 3.0rem 2.4rem 2rem; }
.synthetic-banner {
    position: fixed; top: .68rem; left: 50%; transform: translateX(-50%); z-index: 1000001;
    width: max-content; max-width: calc(100% - 11rem); pointer-events: none; text-align: center;
    padding: .26rem .76rem; background: #e9f6f3; border: 1px solid #c9e8e2; border-radius: .4rem;
    font-size: .78rem; font-weight: 700; letter-spacing: .025em; color: #085c53;
}
.masthead { text-align: center; padding: 1.15rem .8rem 1.2rem; border-radius: 1rem;
    background: var(--header-background);
    box-shadow: 0 9px 23px #19334c1e; }
.masthead h1 { color: #ffffff; font-size: clamp(2rem, 3.5vw, 3.2rem); font-weight: 760;
    letter-spacing: -.055em; line-height: 1.04; margin: 0 0 .34rem; padding: 0; }
.masthead p { color: #e2edf4; font-size: clamp(.94rem, 1.4vw, 1.09rem); margin: 0; }
.steps { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: .4rem .8rem; padding: .58rem .85rem;
    background: var(--workflow-background); border: 1px solid var(--workflow-border); border-radius: .55rem;
    color: #24435b; font-size: .84rem; font-weight: 650; }
.steps span[aria-hidden] { color: #085c53; font-size: 1rem; }
.st-key-masthead [data-testid="stVerticalBlock"], .st-key-steps [data-testid="stVerticalBlock"] { gap: .4rem; }
.st-key-workflow-nav, .st-key-workspace { padding: var(--pane-padding); border: 1px solid var(--rule); border-radius: .85rem;
    background: #ffffff; box-shadow: 0 6px 20px #19334c0c; }
.st-key-workflow-nav { min-height: calc(var(--workspace-height) + var(--toolbar-height) + var(--pane-gap) + 2 * var(--pane-padding) + 2px);
    overflow-y: auto; gap: .65rem; background: var(--workflow-background); border-color: var(--workflow-border); }
.workflow-title { display: flex; align-items: center; justify-content: center; height: var(--toolbar-height); }
.st-key-workflow-nav [class*="st-key-view_"] button {
    justify-content: flex-start; text-align: left; height: 3.65rem;
    color: var(--view-accent); background: var(--view-tint); border-color: var(--view-border);
}
.st-key-view_0, body:has(.workspace-view-0) {
    --view-accent: #086c62; --view-tint: #f0faf7; --view-border: #c5e5de;
}
.st-key-view_1, body:has(.workspace-view-1) {
    --view-accent: #28569b; --view-tint: #f2f7ff; --view-border: #cfdef3;
    --slider-tint: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='tint' x='-25%25' y='-500%25' width='150%25' height='1100%25'%3E%3CfeFlood flood-color='%2328569b'/%3E%3CfeComposite in2='SourceAlpha' operator='in'/%3E%3C/filter%3E%3C/svg%3E#tint");
}
.st-key-view_2, body:has(.workspace-view-2) {
    --view-accent: #794878; --view-tint: #fbf5fb; --view-border: #ead7e8;
    --slider-tint: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='tint' x='-25%25' y='-500%25' width='150%25' height='1100%25'%3E%3CfeFlood flood-color='%23794878'/%3E%3CfeComposite in2='SourceAlpha' operator='in'/%3E%3C/filter%3E%3C/svg%3E#tint");
}
.st-key-workflow-nav button[data-testid="stBaseButton-primary"],
.st-key-workflow-nav [class*="st-key-view_"] button:hover {
    color: white; background: var(--view-accent); border-color: var(--view-accent);
}
.st-key-workflow-nav > [data-testid="stElementContainer"]:has(.workflow-tip) { margin-top: auto; }
.workflow-tip { padding: .78rem; border: 1px solid var(--view-border); border-radius: .65rem;
    height: 8rem; overflow-y: auto; background: var(--view-tint); color: var(--navy); }
.workflow-tip h3 { display: flex; align-items: center; justify-content: center; text-align: center; gap: .4rem;
    font-size: .84rem; padding: 0; margin: 0 0 .45rem; color: var(--view-accent); }
.workflow-tip h3 span { flex: none; }
.workflow-tip p { color: var(--muted); font-size: .79rem; line-height: 1.4; margin: 0; }
.st-key-workspace { gap: var(--pane-gap); }
.st-key-workspace:has([class*="workspace-view-"]) {
    background: var(--view-tint); border-color: var(--view-border);
}
.st-key-workspace .workspace-title { color: var(--view-accent); }
.st-key-workspace-toolbar { position: relative; justify-content: center; height: var(--toolbar-height);
    flex-basis: var(--toolbar-height); }
.st-key-workspace-toolbar .st-key-reset_view { position: absolute; top: 50%; right: 0; transform: translateY(-50%); width: fit-content; }
.st-key-workspace div:has(> [class*="st-key-view_body_"]) {
    height: var(--workspace-height) !important;
    flex-basis: var(--workspace-height) !important;
}
.st-key-workspace [class*="st-key-view_body_"] {
    height: 100% !important;
    min-height: 0;
    overscroll-behavior-y: contain;
    scrollbar-color: var(--view-accent) var(--view-tint);
    scrollbar-width: thin;
}
.st-key-workspace .stButton button[data-testid="stBaseButton-secondary"] {
    color: var(--view-accent); background: transparent; border-color: var(--view-border);
}
.st-key-workspace .stButton button[data-testid="stBaseButton-secondary"]:hover {
    background: var(--view-border); border-color: var(--view-accent);
}
.st-key-workspace [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: var(--view-tint); color: var(--view-accent); border-color: var(--view-border);
}
.st-key-workspace [data-testid="stSelectbox"] [data-baseweb="select"] > div:is(:hover, :focus-within) {
    border-color: var(--view-accent);
}
.st-key-workspace [data-testid="stSelectbox"] [data-baseweb="select"] svg { color: var(--view-accent); }
@media (forced-colors: none) {
    /* Tint the native gradient while preserving its live fill and unfilled track opacity. */
    .st-key-workspace [data-baseweb="slider"] div:has(> [role="slider"]) {
        filter: var(--slider-tint, none);
    }
    .st-key-workspace [data-baseweb="slider"] [role="slider"] { background-color: var(--view-accent); }
    .st-key-workspace [data-testid="stSliderThumbValue"] { color: var(--view-accent); }
}
/* Streamlit renders the open options outside the workspace. */
[data-testid="stSelectboxVirtualDropdown"] { background: var(--view-tint); }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:is(:hover, [aria-selected="true"]) {
    background: var(--view-border); color: var(--view-accent);
}
.section-icon { display: inline-grid; place-items: center; width: 1.9rem; height: 1.9rem;
    margin-right: .42rem; background: #e7f4f2; color: #085c53; border-radius: .5rem; font-size: .93rem; }
.st-key-workspace .section-icon { background: var(--view-border); color: var(--view-accent); }
.workspace-title, .workflow-title { color: var(--navy); font-size: clamp(1.15rem, 2vw, 1.65rem);
    margin: 0; text-align: center; letter-spacing: -.025em; }
.workspace-title { padding: 0 7.5rem; }
.workflow-title { padding: 0; }
.st-key-workspace .section-label, .st-key-workspace .sub-label { text-align: center; }
.st-key-workspace .section-label { font-size: 1.13rem; }
.takeaway { background: var(--view-accent); border-radius: .55rem;
    padding: .62rem .84rem; color: #fff; font-size: .94rem; line-height: 1.35; }
.split-note { margin: 0; color: var(--muted); font-size: .83rem; text-align: center; }
.split-note strong { color: var(--navy); }
.section-label { color: var(--navy); font-size: 1rem; font-weight: 730; margin: 0; }
.sub-label { color: var(--muted); font-size: .80rem; margin: .13rem 0 0; }
.persona-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr)); gap: .65rem; }
.profile { border: 1px solid var(--rule); border-top: 3px solid var(--cluster); border-radius: .65rem;
    padding: .72rem .8rem; background: transparent; }
.profile .profile-title { margin: 0; padding: 0; color: #374151;
    font-size: var(--discovery-tile-title-size); font-weight: 700; }
.profile-icon { display: inline-grid; place-items: center; width: 2rem; height: 2rem;
    border-radius: .5rem; background: #f3f8fa; margin-right: .35rem; }
.profile p { color: var(--muted); font-size: .77rem; margin: .25rem 0 0; line-height: 1.28; }
.profile strong { color: var(--navy); }
[data-testid="stMetric"] { border: 1px solid var(--view-border, var(--rule)); border-radius: .62rem; background: transparent;
    padding: .65rem .85rem .56rem; min-height: 4.75rem; }
[data-testid="stMetricValue"] { color: var(--view-accent, var(--navy)); font-size: clamp(1.18rem, 2.2vw, 1.8rem); font-weight: 750; }
.strategy { background: transparent; border: 1px solid var(--view-border, var(--rule)); border-radius: .55rem; padding: .82rem 1rem; }
.strategy h4 { margin: .15rem 0 .32rem; padding: 0; color: var(--navy); font-size: 1.01rem; font-weight: 700; }
.strategy p { margin: 0; color: #334d62; font-size: .87rem; }
.strategy p + p { margin-top: .68rem; }
.profile, .strategy, .takeaway { text-align: center; }
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    position: relative; display: block; width: 100%; text-align: center;
}
[data-testid="stMetricLabel"] > div:first-child { width: 100%; }
[data-testid="stMetricLabel"] p { color: #374151; text-align: center; white-space: normal; font-weight: 700; }
.st-key-workspace:has(.workspace-view-0) [data-testid="stMetricLabel"] p {
    font-size: var(--discovery-tile-title-size);
}
[data-testid="stMetricLabel"]:has([data-testid="stTooltipIcon"]) { padding-inline: 1.35rem; }
[data-testid="stMetricLabel"] > label:has([data-testid="stTooltipIcon"]) {
    position: absolute; right: 0; top: 50%; transform: translateY(-50%); width: auto; margin: 0;
}
[data-testid="stMetricValue"] { text-align: center; }
.performance-grid { overflow-x: auto; border: 1px solid var(--view-border); border-radius: .65rem; }
.performance-grid table { width: 100%; border-collapse: collapse; font-size: .8rem; font-variant-numeric: tabular-nums; }
.performance-grid th, .performance-grid td { text-align: center; padding: .6rem .45rem; border-bottom: 1px solid var(--rule); }
.performance-grid th { background: var(--view-border); color: var(--view-accent); }
.performance-grid tbody tr:nth-child(even) { background: color-mix(in srgb, var(--view-border) 25%, transparent); }
.performance-grid tbody tr:last-child td { border-bottom: 0; }
@media (max-width: 900px) { .block-container { padding-left: 1.15rem; padding-right: 1.15rem; } }
@media (max-width: 640px) {
    .st-key-workflow-nav { min-height: 0; }
    .st-key-workspace-toolbar { height: auto; flex-basis: auto; }
    .st-key-workspace-toolbar .st-key-reset_view { position: static; transform: none; align-self: center; }
    .workspace-title { padding: 0; }
}
@media (max-width: 550px) { .synthetic-banner { left: 1rem; transform: none;
    max-width: calc(100% - 8rem); font-size: .67rem; } }
@media (max-height: 800px) {
    .block-container { padding-top: 2.75rem; }
    .masthead h1 { font-size: clamp(2rem, 3.55vw, 3.1rem); }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
    .st-key-workflow-nav [data-testid="stVerticalBlock"] { gap: .72rem; }
}
</style>
"""


@st.cache_data(show_spinner=False, max_entries=4)
def survey_run(seed: int):
    population = simulate_population(seed)
    return population, discover_survey_segments(population, seed)


@st.cache_data(show_spinner=False, max_entries=40)
def behavior_run(seed: int, signal: float):
    population, discovery = survey_run(seed)
    return fit_behavior_model(population, discovery, signal, seed)


def set_signal(signal: float) -> None:
    st.session_state.signal = signal


def reset_view() -> None:
    if st.session_state.view == 1:
        st.session_state.signal = DEFAULT_SIGNAL
    elif st.session_state.view == 2:
        st.session_state.segment = SEGMENTS[1]
        st.session_state.threshold = DEFAULT_THRESHOLD
    st.session_state.view_revision += 1


def heading(title: str, subtitle: str = "", *, icon: str = "") -> None:
    subtitle_html = f'<p class="sub-label">{subtitle}</p>' if subtitle else ""
    icon_html = f'<span class="section-icon" aria-hidden="true">{icon}</span>' if icon else ""
    st.html(f'<div><h3 class="section-label">{icon_html}{title}</h3>{subtitle_html}</div>')


def takeaway(message: str) -> None:
    st.html(f'<div class="takeaway">{message}</div>')


def chart(figure: go.Figure, key: str, height: int, **layout) -> None:
    defaults = dict(
        height=height,
        margin=dict(l=5, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", size=12, color=NAVY),
        hoverlabel=dict(bgcolor="#ffffff", font_color=NAVY),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.08, yanchor="bottom",
                    font_size=11, title_text=""),
    )
    figure.update_layout(**(defaults | layout))
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True, title_font_weight=700)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True, title_font_weight=700)
    st.plotly_chart(
        figure, key=key, theme=None, use_container_width=True,
        config={"displaylogo": False, "displayModeBar": "hover", "scrollZoom": False},
    )


def survey_heatmap(discovery) -> None:
    heading("Survey profile heatmap", "Mean response within each discovery group · 1–5 scale", icon="&#x25A6;")
    figure = go.Figure(go.Heatmap(
        x=HEAT_LABELS, y=SEGMENTS, z=discovery.profiles, zmin=1, zmax=5,
        colorscale=HEAT_SCALE, xgap=3, ygap=3, showscale=False,
        customdata=np.broadcast_to(SURVEY_COLUMNS, discovery.profiles.shape),
        hovertemplate="<b>%{y}</b><br>%{customdata}: %{z:.2f} out of 5<extra></extra>",
    ))
    for row, name in enumerate(SEGMENTS):
        for column, dimension in enumerate(HEAT_LABELS):
            value = discovery.profiles[row, column]
            figure.add_annotation(
                x=dimension, y=name, text=f"{value:.1f}", showarrow=False,
                font=dict(color="#ffffff" if value >= 4.1 else NAVY, size=12, weight=700),
            )
    figure.update_yaxes(autorange="reversed", tickfont_weight=700)
    figure.update_xaxes(tickfont_size=11, tickfont_weight=700)
    chart(figure, "survey_heatmap", 208)


def cluster_sizes(discovery) -> None:
    heading("Discovery group sizes", "People assigned by the survey clustering model", icon="&#128202;")
    figure = go.Figure(go.Bar(
        x=discovery.discovery_sizes, y=SEGMENTS, orientation="h",
        marker_color=COLORS, text=[f"{size:,}" for size in discovery.discovery_sizes],
        textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:,} people<extra></extra>",
    ))
    figure.update_xaxes(visible=False, range=[0, discovery.discovery_sizes.max() * 1.23])
    figure.update_yaxes(autorange="reversed", tickfont_weight=700)
    chart(figure, "cluster_sizes", 208)


def projection_chart(key, coordinates, explained, labels, ids) -> None:
    figure = go.Figure()
    for segment, (name, color) in enumerate(zip(SEGMENTS, COLORS)):
        mask = labels == segment
        figure.add_scatter(
            x=coordinates[mask, 0], y=coordinates[mask, 1], mode="markers",
            marker=dict(size=6, color=color, opacity=0.53), name=name,
            customdata=ids[mask], hovertemplate="<b>%{fullData.name}</b><br>%{customdata}<extra></extra>",
        )
    figure.update_xaxes(title=f"PC1 ({explained[0]:.0%})")
    figure.update_yaxes(title=f"PC2 ({explained[1]:.0%})")
    figure.update_layout(legend_font_weight=700)
    chart(figure, key, 295, margin=dict(l=6, r=12, t=31, b=9))


def show_discovery(population, discovery, fitted) -> None:
    takeaway("<strong>Start with motivation.</strong> Cluster survey responses to define the audience segments the behavioral model will learn to predict.")
    st.html(
        f'<p class="split-note"><strong>{len(population.survey):,} survey respondents</strong> · '
        f'{len(population.discovery):,} discovery · {len(population.training):,} training · '
        f'{len(population.evaluation):,} holdout &nbsp; | &nbsp; '
        f'<strong>{len(population.nonrespondents):,} scoring-only people</strong> · Seed {DEFAULT_SEED}</p>'
    )
    survey_heatmap(discovery)
    cluster_sizes(discovery)

    heading("Audience personas", "These illustrative personas are creative interpretations of the survey clusters. Individual motivations can vary within each group.", icon="&#128101;")
    cards = []
    for index, (icon, description) in enumerate(PERSONAS):
        profile = discovery.profiles[index]
        drivers = np.argsort(profile - discovery.profiles.mean(axis=0))[-2:][::-1]
        descriptions = [f"{SURVEY_COLUMNS[i]} {profile[i]:.1f}" for i in drivers]
        copy = " · ".join(descriptions)
        if index == 0:
            copy = f"Lowest mean interest across the six dimensions · {profile.mean():.1f}/5"
        cards.append(
            f'<article class="profile" style="--cluster:{COLORS[index]}">'
            f'<h4 class="profile-title"><span class="profile-icon" aria-hidden="true">{icon}</span>'
            f'{SEGMENTS[index]}</h4><p>{description}</p>'
            f'<p><strong>Survey profile</strong> · {copy}</p></article>'
        )
    st.html(f'<div class="persona-grid">{"".join(cards)}</div>')

    left, right = st.columns(2)
    with left:
        st.metric("Survey segmentation agreement · ARI", f"{discovery.agreement_ari:.3f}",
                  help="Agreement between two independent survey clustering rules on the same holdout people.")
        heading("Survey space", "PCA fitted on discovery survey responses")
        projection_chart("survey_pca", discovery.coordinates, discovery.explained_variance,
                         discovery.evaluation_labels, population.ids[population.evaluation])
    with right:
        st.metric("Behavior-only alignment · ARI", f"{fitted.behavior_ari:.3f}",
                  help="Agreement between behavior-only K-means and the survey rule on the same holdout people.")
        heading("Behavior space", "PCA fitted on training behavior at the current signal")
        projection_chart("behavior_pca", fitted.coordinates, fitted.explained_variance,
                         discovery.evaluation_labels, population.ids[population.evaluation])
    st.caption(
        "Each point represents the same holdout person across plots, colored by the survey-derived segment. "
        "ARI measures agreement beyond chance. PCA displays two dimensions of the original features."
    )
    with st.expander("Synthetic data and model assumptions", icon=":material/science:"):
        st.markdown(
            "The simulation uses a fictional entertainment franchise and four overlapping latent patterns "
            "with 35%, 30%, 22%, and 13% expected prevalence. Six noisy survey dimensions are rounded "
            "and clipped to 1–5. The fitted survey centroids determine the descriptive profile names.\n\n"
            "The behavioral model uses seven synthetic activity proxies in a 30-day observation window. "
            "The signal slider changes the strength of the shared latent influence on those proxies. Class-neutral "
            "activity and noise keep individuals overlapping. At zero signal, the generator removes the latent "
            "component entirely. Survey records, IDs, random draws, and partitions are fixed.\n\n"
            "Discovery survey data fit the frozen scaler and K-means rule. Training survey data fit a second "
            "rule for the agreement check. Training behavior and the frozen survey assignments fit a multinomial "
            "logistic regression. The holdout supplies the displayed evaluation metrics. The scoring-only cohort "
            "has activity features and model scores."
        )


def confusion_chart(fitted) -> None:
    heading("Where predictions land", "Row-normalized confusion matrix · holdout respondents", icon="&#x25A6;")
    row_totals = fitted.confusion.sum(axis=1, keepdims=True)
    shares = np.divide(fitted.confusion, row_totals, out=np.zeros_like(fitted.confusion, dtype=float),
                       where=row_totals != 0)
    figure = go.Figure(go.Heatmap(
        x=SEGMENTS, y=SEGMENTS, z=shares, customdata=fitted.confusion,
        zmin=0, zmax=1, xgap=3, ygap=3, showscale=False, colorscale=CONFUSION_SCALE,
        hovertemplate="Survey: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>%{z:.1%} · %{customdata:,} people<extra></extra>",
    ))
    for row, survey_segment in enumerate(SEGMENTS):
        for column, prediction in enumerate(SEGMENTS):
            share = shares[row, column]
            figure.add_annotation(x=prediction, y=survey_segment, text=f"{share:.0%}", showarrow=False,
                                  font=dict(color="#ffffff" if share >= 0.775 else NAVY, size=12))
    figure.update_xaxes(title="Predicted segment", tickfont_size=11, tickfont_weight=700, tickangle=-35)
    figure.update_yaxes(title="Survey-derived segment", autorange="reversed", tickfont_size=11, tickfont_weight=700)
    chart(figure, "confusion", 285)


def probability_chart(population, fitted) -> None:
    heading("Scores for people outside the survey", "First six scoring-only IDs · four estimated membership probabilities per person", icon="&#128202;")
    ids = population.ids[population.nonrespondents[:6]]
    figure = go.Figure()
    for segment, color in enumerate(COLORS):
        figure.add_bar(
            x=fitted.nonrespondent_probabilities[:len(ids), segment], y=ids, orientation="h",
            marker_color=color, name=SEGMENTS[segment],
            hovertemplate="%{y}<br><b>%{fullData.name}</b>: %{x:.1%}<extra></extra>",
        )
    figure.update_xaxes(tickformat=".0%", range=[0, 1], title="Estimated segment probability")
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(legend_font_weight=700)
    chart(figure, "scoring_probabilities", 245, barmode="stack", margin=dict(l=5, r=14, t=37, b=8))


def show_prediction(population, discovery, fitted) -> None:
    takeaway("<strong>Signal quality changes what can be recovered.</strong> Try 0% signal and watch held-out prediction change while survey agreement stays fixed.")
    slider, low, high = st.columns([4.8, 1, 1], vertical_alignment="bottom")
    with slider:
        st.slider("Behavioral signal strength", 0.0, 1.0, step=0.05, format="%.2f", key="signal",
                  help="Strength of the simulated latent component in observed behavior, on a 0–1 scale.")
    with low:
        st.button("Low signal", icon=":material/signal_cellular_1_bar:", on_click=set_signal, args=(LOW_SIGNAL,), width="stretch")
    with high:
        st.button("High signal", icon=":material/signal_cellular_4_bar:", on_click=set_signal, args=(HIGH_SIGNAL,), width="stretch")

    metrics = (
        ("Holdout macro-F1", f"{fitted.macro_f1:.3f}"),
        ("Majority baseline macro-F1", f"{fitted.majority_f1:.3f}"),
        ("Survey agreement · ARI", f"{discovery.agreement_ari:.3f}"),
        ("Holdout accuracy", f"{fitted.accuracy:.1%}"),
    )
    for column, (label, value) in zip(st.columns(4), metrics):
        column.metric(label, value)

    left, right = st.columns([1, 1.17])
    with left:
        confusion_chart(fitted)
    with right:
        heading("Performance by segment", f"{len(population.evaluation):,} held-out survey respondents · Seed {DEFAULT_SEED}")
        table = fitted.per_class.to_html(index=False, border=0, float_format="{:.2f}".format)
        st.html(f'<div class="performance-grid">{table}</div>')
        st.caption("Macro-F1 weights each segment equally. The baseline always predicts the largest training segment.")
    probability_chart(population, fitted)


def threshold_chart(probabilities, membership, threshold, current) -> None:
    heading("Precision and coverage by threshold", "Held-out survey respondents · hover to inspect the trade-off", icon="&#128200;")
    curve = threshold_curve(probabilities, membership)
    figure = go.Figure()
    for label, dash in (("Precision", "solid"), ("Coverage", "dash")):
        figure.add_scatter(
            x=curve["Threshold"], y=curve[label], mode="lines", name=label,
            line=dict(color=ACTIVATION_PLUM, width=2.7, dash=dash),
            hovertemplate=f"{label}: %{{y:.1%}}<extra></extra>",
        )
    figure.add_vline(x=threshold, line_width=1.3, line_color=ACTIVATION_PLUM, line_dash="dot", opacity=0.55)
    figure.add_scatter(
        x=[threshold, threshold], y=[current.precision, current.coverage], mode="markers",
        marker=dict(color=ACTIVATION_PLUM, symbol=["circle", "diamond"], size=9,
                    line=dict(color="#ffffff", width=1.5)),
        hoverinfo="skip", showlegend=False,
    )
    figure.update_xaxes(title="Minimum segment probability", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(tickformat=".0%", range=[0, 1.04])
    chart(figure, "threshold_curve", 267, hovermode="x unified", margin=dict(l=9, r=9, t=28, b=10))


def show_activation(population, discovery, fitted) -> None:
    takeaway("<strong>Choose a segment and a threshold.</strong> Raising the cutoff reduces or preserves reach. Precision can move in either direction.")
    first, second = st.columns([1, 1.45])
    with first:
        segment = st.selectbox("Audience segment", SEGMENTS, key="segment")
    with second:
        threshold = st.slider("Minimum segment probability", 0.0, 1.0, step=0.01, format="%.2f", key="threshold")
    threshold = round(threshold, 2)
    index = SEGMENTS.index(segment)
    probabilities = fitted.evaluation_probabilities[:, index]
    membership = discovery.evaluation_labels == index
    current = select_audience(probabilities, threshold, membership)
    activation = select_audience(fitted.nonrespondent_probabilities[:, index], threshold)

    heading("Holdout evaluation", f"Survey-derived labels available for {len(population.evaluation):,} people")
    precision = "N/A" if current.precision is None else f"{current.precision:.1%}"
    recall = "N/A" if current.recall is None else f"{current.recall:.1%}"
    metrics = (("Precision", precision), ("Recall", recall), ("Coverage", f"{current.coverage:.1%}"),
               ("Selected people", f"{current.selected:,}"))
    for column, (label, value) in zip(st.columns(4), metrics):
        column.metric(label, value)

    left, right = st.columns([1.5, 1])
    with left:
        threshold_chart(probabilities, membership, threshold, current)
    with right:
        heading("Scoring-only activation", f"{len(population.nonrespondents):,} people without survey labels")
        st.metric("Selected for activation", f"{activation.selected:,} · {activation.coverage:.1%}")
        title, copy = STRATEGIES[index]
        st.html(
            f'<div class="strategy"><p><span aria-hidden="true">{PERSONAS[index][0]}</span> '
            f'<strong>Creative hypothesis · {segment}</strong></p>'
            f'<h4>{title}</h4><p>{copy}</p></div>'
        )
        st.caption("Use a randomized campaign experiment to measure incremental lift.")

    with st.expander("Interpretation and responsible use", icon=":material/policy:"):
        st.markdown(
            "**Sampling.** A real survey panel may systematically differ from the population being scored. "
            "Compare coverage and error patterns across relevant cohorts.\n\n"
            "**Drift.** Monitor changes in survey segments and activity signals over time. A shift can change "
            "the quality of a threshold rule. The demo reports uncalibrated model probabilities.\n\n"
            "**Privacy and responsible use.** Use consented, purpose-limited signals and aggregated reporting. "
            "Assess unintended exclusions, retain only necessary data, and review segment definitions before activation. "
            "This demo uses synthetic IDs and omits demographic attributes.\n\n"
            "**Impact.** The holdout metrics measure recovery of survey-defined labels. Use randomized campaign "
            "experiments to establish incremental advertising performance."
        )


def main() -> None:
    st.set_page_config(page_title="Fandom Intelligence Lab", layout="wide")
    st.html(PAGE_STYLE + '<div class="synthetic-banner">Illustrative synthetic data | Not production metrics</div>')
    if "view" not in st.session_state:
        st.session_state.view = 0
        st.session_state.signal = DEFAULT_SIGNAL
        st.session_state.segment = SEGMENTS[1]
        st.session_state.threshold = DEFAULT_THRESHOLD
    if "view_revision" not in st.session_state:
        st.session_state.view_revision = 0
    # Keep widget values when their view is not rendered.
    for key in ("signal", "segment", "threshold"):
        st.session_state[key] = st.session_state[key]

    with st.container(key="masthead"):
        st.html(
            '<div class="masthead"><h1>Fandom Intelligence Lab</h1>'
            '<p>Discover audience motivations in surveys and predict segment membership from behavior.</p></div>'
        )
    with st.container(key="steps"):
        st.html(
            '<nav class="steps" aria-label="Audience modeling workflow">'
            'Survey discovery <span aria-hidden="true">→</span> Derived labels '
            '<span aria-hidden="true">→</span> Behavioral prediction '
            '<span aria-hidden="true">→</span> Audience activation</nav>'
        )

    population, discovery = survey_run(DEFAULT_SEED)
    # These real fits make the three recording presets responsive after startup.
    for preset in (DEFAULT_SIGNAL, LOW_SIGNAL, HIGH_SIGNAL):
        behavior_run(DEFAULT_SEED, preset)
    fitted = behavior_run(DEFAULT_SEED, round(st.session_state.signal, 2))
    navigation, content = st.columns([1, 4], gap="medium")
    view = st.session_state.view
    with navigation, st.container(key="workflow-nav"):
        st.html('<h2 class="workflow-title"><span class="section-icon" aria-hidden="true">&#x25C7;</span>Workflow</h2>')
        for index, (label, icon) in enumerate(VIEWS):
            st.button(
                label, icon=icon, key=f"view_{index}", width="stretch",
                type="primary" if st.session_state.view == index else "secondary",
                on_click=st.session_state.__setitem__, args=("view", index),
            )
        guide_title, guide_copy = VIEW_GUIDES[view]
        st.html(
            f'<aside class="workflow-tip workflow-tip-{view}">'
            f'<h3><span aria-hidden="true">&#128161;</span>{guide_title}</h3><p>{guide_copy}</p></aside>'
        )
    with content, st.container(key="workspace"):
        with st.container(key="workspace-toolbar"):
            st.html(
                f'<h2 class="workspace-title workspace-view-{view}"><span class="section-icon" aria-hidden="true">'
                f'{VIEW_ICONS[view]}</span>{VIEW_TITLES[view]}</h2>',
            )
            st.button("Reset view", key="reset_view", icon=":material/restart_alt:", on_click=reset_view)
        with st.container(height=500, border=True, key=f"view_body_{view}_{st.session_state.view_revision}"):
            view_renderer = (show_discovery, show_prediction, show_activation)[view]
            view_renderer(population, discovery, fitted)


if __name__ == "__main__":
    main()
