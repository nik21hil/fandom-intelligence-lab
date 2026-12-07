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
    SEGMENT_SHORT,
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
TEAL = "#087f76"
GRID = "#e6edf2"
COLORS = ("#4c6888", "#087f76", "#a14e28", "#74549e")
HEAT_SCALE = [(0, "#f1f7fa"), (0.56, "#9edbd2"), (0.80, "#247b72"), (1, "#08675f")]
HEAT_LABELS = ("Narrative", "Attachment", "Collecting", "Community", "Viewing", "New experiences")
STRATEGIES = (
    ("Low-commitment discovery", "Test a short standalone teaser with a clear premise and an easy next step."),
    ("Story-focused trailer", "Test a trailer that opens on a character decision and teases what happens next."),
    ("Collectible announcement", "Test a product reveal that highlights craftsmanship and details from the story world."),
    ("Shared fan experience", "Test an invitation to a watch-along, fan discussion, or community event."),
)

PAGE_STYLE = """
<style>
:root { --navy: #13273d; --muted: #50657a; --teal: #087f76; --rule: #dce7ed; }
[data-testid="stAppViewContainer"] { background: #ffffff; }
[data-testid="stHeader"] { background: #ffffff; }
.block-container { max-width: 1380px; padding: 3.0rem 2.4rem 2rem; }
.synthetic-banner {
    position: fixed; top: .68rem; left: 50%; transform: translateX(-50%); z-index: 1000001;
    width: max-content; max-width: calc(100% - 11rem); pointer-events: none; text-align: center;
    padding: .26rem .76rem; background: #e9f6f3; border: 1px solid #c9e8e2; border-radius: .4rem;
    font-size: .78rem; font-weight: 700; letter-spacing: .025em; color: #085c53;
}
.masthead { padding: .10rem 0 .1rem; }
.masthead h1 { color: var(--navy); font-size: clamp(2rem, 4.05vw, 3.65rem); font-weight: 760;
    letter-spacing: -.055em; line-height: 1.04; margin: 0 0 .34rem; padding: 0; }
.masthead p { color: var(--muted); font-size: clamp(.94rem, 1.4vw, 1.12rem); margin: 0; }
.steps { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .8rem; padding: .58rem .85rem;
    background: #f3f8fa; border: 1px solid var(--rule); border-radius: .55rem;
    color: #24435b; font-size: .84rem; font-weight: 650; }
.steps span[aria-hidden] { color: var(--teal); font-size: 1rem; }
.st-key-masthead [data-testid="stVerticalBlock"], .st-key-steps [data-testid="stVerticalBlock"] { gap: .4rem; }
[data-testid="stTabs"] [role="tablist"] { gap: 1.65rem; }
[data-testid="stTabs"] [role="tab"] { font-weight: 700; min-height: 2.45rem; white-space: nowrap; }
.takeaway { border-left: 3px solid var(--teal); background: #edf8f5; border-radius: .12rem .5rem .5rem .12rem;
    padding: .62rem .84rem; color: #154a47; font-size: .94rem; line-height: 1.35; }
.split-note { margin: 0; color: var(--muted); font-size: .83rem; }
.split-note strong { color: var(--navy); }
.section-label { color: var(--navy); font-size: 1rem; font-weight: 730; margin: 0; }
.sub-label { color: var(--muted); font-size: .80rem; margin: .13rem 0 0; }
.profile { border: 1px solid var(--rule); border-top: 3px solid var(--cluster); border-radius: .52rem;
    padding: .62rem .74rem; min-height: 5.45rem; background: #fff; }
.profile-title { color: var(--navy); font-size: .90rem; font-weight: 730; }
.profile p { color: var(--muted); font-size: .77rem; margin: .25rem 0 0; line-height: 1.28; }
.profile strong { color: var(--navy); }
[data-testid="stMetric"] { border: 1px solid var(--rule); border-radius: .62rem; background: #f9fbfc;
    padding: .65rem .85rem .56rem; min-height: 4.75rem; }
[data-testid="stMetricValue"] { color: var(--navy); font-size: clamp(1.18rem, 2.2vw, 1.8rem); font-weight: 750; }
[data-testid="stMetricLabel"] { color: var(--muted); }
.strategy { background: #f4f8fa; border: 1px solid var(--rule); border-radius: .55rem; padding: .82rem 1rem; }
.strategy h4 { margin: .15rem 0 .32rem; padding: 0; color: var(--navy); font-size: 1.01rem; }
.strategy p { margin: 0; color: #334d62; font-size: .87rem; }
.strategy p + p { margin-top: .68rem; }
@media (max-width: 900px) { .block-container { padding-left: 1.15rem; padding-right: 1.15rem; }
    [data-testid="stTabs"] [role="tablist"] { gap: .8rem; } }
@media (max-width: 550px) { .synthetic-banner { left: 1rem; transform: none;
    max-width: calc(100% - 8rem); font-size: .67rem; } }
@media (max-height: 800px) {
    .block-container { padding-top: 2.75rem; }
    .masthead h1 { font-size: clamp(2rem, 3.55vw, 3.1rem); }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
    [data-testid="stTabs"] [role="tabpanel"] [data-testid="stVerticalBlock"] { gap: .72rem; }
    [data-testid="stTabs"] [role="tab"] { min-height: 2.15rem; }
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


def reset_demo() -> None:
    st.session_state.signal = DEFAULT_SIGNAL
    st.session_state.segment = SEGMENTS[1]
    st.session_state.threshold = DEFAULT_THRESHOLD


def heading(title: str, subtitle: str = "") -> None:
    subtitle_html = f'<p class="sub-label">{subtitle}</p>' if subtitle else ""
    st.html(f'<div><h3 class="section-label">{title}</h3>{subtitle_html}</div>')


def takeaway(message: str) -> None:
    st.html(f'<div class="takeaway">{message}</div>')


def chart(figure: go.Figure, key: str, height: int, **layout) -> None:
    defaults = dict(
        height=height,
        margin=dict(l=5, r=10, t=10, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, Arial, sans-serif", size=12, color=NAVY),
        hoverlabel=dict(bgcolor="#ffffff", font_color=NAVY),
        legend=dict(orientation="h", x=0, y=1.08, yanchor="bottom", font_size=11, title_text=""),
    )
    figure.update_layout(**(defaults | layout))
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    st.plotly_chart(
        figure, key=key, theme=None, use_container_width=True,
        config={"displaylogo": False, "displayModeBar": "hover", "scrollZoom": False},
    )


def survey_heatmap(discovery) -> None:
    heading("Survey profile heatmap", "Mean response within each discovery group · 1–5 scale")
    figure = go.Figure(go.Heatmap(
        x=HEAT_LABELS, y=SEGMENTS, z=discovery.profiles, zmin=1, zmax=5,
        colorscale=HEAT_SCALE, xgap=3, ygap=3, showscale=False,
        customdata=np.broadcast_to(SURVEY_COLUMNS, discovery.profiles.shape),
        hovertemplate="%{y}<br>%{customdata}: %{z:.2f} out of 5<extra></extra>",
    ))
    for row, name in enumerate(SEGMENTS):
        for column, dimension in enumerate(HEAT_LABELS):
            value = discovery.profiles[row, column]
            figure.add_annotation(
                x=dimension, y=name, text=f"{value:.1f}", showarrow=False,
                font=dict(color="#ffffff" if value >= 4.1 else NAVY, size=12),
            )
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(tickfont_size=11)
    chart(figure, "survey_heatmap", 208)


def cluster_sizes(discovery) -> None:
    heading("Discovery group sizes", "People assigned by the survey clustering model")
    figure = go.Figure(go.Bar(
        x=discovery.discovery_sizes, y=SEGMENT_SHORT, orientation="h",
        marker_color=COLORS, text=[f"{size:,}" for size in discovery.discovery_sizes],
        customdata=SEGMENTS, textposition="outside", cliponaxis=False,
        hovertemplate="%{customdata}<br>%{x:,} people<extra></extra>",
    ))
    figure.update_xaxes(visible=False, range=[0, discovery.discovery_sizes.max() * 1.23])
    figure.update_yaxes(autorange="reversed")
    chart(figure, "cluster_sizes", 208)


def projection_chart(key, coordinates, explained, labels, ids) -> None:
    figure = go.Figure()
    for segment, color in enumerate(COLORS):
        mask = labels == segment
        figure.add_scatter(
            x=coordinates[mask, 0], y=coordinates[mask, 1], mode="markers",
            marker=dict(size=6, color=color, opacity=0.53), name=SEGMENT_SHORT[segment],
            customdata=ids[mask], hovertemplate=f"{SEGMENTS[segment]}<br>%{{customdata}}<extra></extra>",
        )
    figure.update_xaxes(title=f"PC1 ({explained[0]:.0%})")
    figure.update_yaxes(title=f"PC2 ({explained[1]:.0%})")
    chart(figure, key, 295, margin=dict(l=6, r=12, t=31, b=9))


def show_discovery(population, discovery, fitted) -> None:
    takeaway("<strong>Start with motivation.</strong> Cluster survey responses to define the audience segments the behavioral model will learn to predict.")
    st.html(
        f'<p class="split-note"><strong>{len(population.survey):,} survey respondents</strong> · '
        f'{len(population.discovery):,} discovery · {len(population.training):,} training · '
        f'{len(population.evaluation):,} holdout &nbsp; | &nbsp; '
        f'<strong>{len(population.nonrespondents):,} scoring-only people</strong> · Seed {DEFAULT_SEED}</p>'
    )
    left, right = st.columns([1.85, 1])
    with left:
        survey_heatmap(discovery)
    with right:
        cluster_sizes(discovery)

    for index, column in enumerate(st.columns(4)):
        profile = discovery.profiles[index]
        drivers = np.argsort(profile - discovery.profiles.mean(axis=0))[-2:][::-1]
        descriptions = [f"{SURVEY_COLUMNS[i]} {profile[i]:.1f}" for i in drivers]
        copy = " · ".join(descriptions)
        if index == 0:
            copy = f"Lowest mean interest across the six dimensions · {profile.mean():.1f}/5"
        with column:
            st.html(
                f'<div class="profile" style="--cluster:{COLORS[index]}">'
                f'<div class="profile-title">{SEGMENTS[index]}</div><p>{copy}</p></div>'
            )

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
    with st.expander("Synthetic data and model assumptions"):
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
    heading("Where predictions land", "Row-normalized confusion matrix · holdout respondents")
    row_totals = fitted.confusion.sum(axis=1, keepdims=True)
    shares = np.divide(fitted.confusion, row_totals, out=np.zeros_like(fitted.confusion, dtype=float),
                       where=row_totals != 0)
    figure = go.Figure(go.Heatmap(
        x=SEGMENT_SHORT, y=SEGMENT_SHORT, z=shares, customdata=fitted.confusion,
        zmin=0, zmax=1, xgap=3, ygap=3, showscale=False, colorscale=HEAT_SCALE,
        hovertemplate="Survey: %{y}<br>Predicted: %{x}<br>%{z:.1%} · %{customdata:,} people<extra></extra>",
    ))
    for row, survey_segment in enumerate(SEGMENT_SHORT):
        for column, prediction in enumerate(SEGMENT_SHORT):
            share = shares[row, column]
            figure.add_annotation(x=prediction, y=survey_segment, text=f"{share:.0%}", showarrow=False,
                                  font=dict(color="#ffffff" if share >= 0.775 else NAVY, size=12))
    figure.update_xaxes(title="Predicted segment")
    figure.update_yaxes(title="Survey-derived segment", autorange="reversed")
    chart(figure, "confusion", 255)


def probability_chart(population, fitted) -> None:
    heading("Scores for people outside the survey", "First six scoring-only IDs · four estimated membership probabilities per person")
    ids = population.ids[population.nonrespondents[:6]]
    figure = go.Figure()
    for segment, color in enumerate(COLORS):
        figure.add_bar(
            x=fitted.nonrespondent_probabilities[:len(ids), segment], y=ids, orientation="h",
            marker_color=color, name=SEGMENTS[segment],
            hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<extra></extra>",
        )
    figure.update_xaxes(tickformat=".0%", range=[0, 1], title="Estimated segment probability")
    figure.update_yaxes(autorange="reversed")
    chart(figure, "scoring_probabilities", 245, barmode="stack", margin=dict(l=5, r=14, t=37, b=8))


def show_prediction(population, discovery, fitted) -> None:
    takeaway("<strong>Signal quality changes what can be recovered.</strong> Try 0% signal and watch held-out prediction change while survey agreement stays fixed.")
    slider, low, high = st.columns([4.8, 1, 1], vertical_alignment="bottom")
    with slider:
        st.slider("Behavioral signal strength", 0.0, 1.0, step=0.05, format="%.2f", key="signal",
                  help="Strength of the simulated latent component in observed behavior, on a 0–1 scale.")
    with low:
        st.button("Low signal", on_click=set_signal, args=(LOW_SIGNAL,), width="stretch")
    with high:
        st.button("High signal", on_click=set_signal, args=(HIGH_SIGNAL,), width="stretch")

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
        st.dataframe(
            fitted.per_class, hide_index=True, height=179, width="stretch",
            column_config={name: st.column_config.NumberColumn(format="%.2f") for name in ("Precision", "Recall", "F1")},
        )
        st.caption("Macro-F1 weights each segment equally. The baseline always predicts the largest training segment.")
    probability_chart(population, fitted)


def threshold_chart(probabilities, membership, threshold, current) -> None:
    heading("Precision and coverage by threshold", "Held-out survey respondents · hover to inspect the trade-off")
    curve = threshold_curve(probabilities, membership)
    figure = go.Figure()
    for label, color, dash in (("Precision", TEAL, "solid"), ("Coverage", NAVY, "dash")):
        figure.add_scatter(
            x=curve["Threshold"], y=curve[label], mode="lines", name=label,
            line=dict(color=color, width=2.7, dash=dash),
            hovertemplate=f"{label}: %{{y:.1%}}<extra></extra>",
        )
    figure.add_vline(x=threshold, line_width=1.3, line_color="#8496a5", line_dash="dot")
    figure.add_scatter(
        x=[threshold, threshold], y=[current.precision, current.coverage], mode="markers",
        marker=dict(color=[TEAL, NAVY], size=9, line=dict(color="#ffffff", width=1.5)),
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
            f'<div class="strategy"><p><strong>Creative hypothesis · {segment}</strong></p>'
            f'<h4>{title}</h4><p>{copy}</p></div>'
        )
        st.caption("Use a randomized campaign experiment to measure incremental lift.")

    with st.expander("Interpretation and responsible use"):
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
    if "signal" not in st.session_state:
        reset_demo()

    with st.container(key="masthead"):
        title, reset = st.columns([5, 1], vertical_alignment="center")
        with title:
            st.html(
                '<div class="masthead"><h1>Fandom Intelligence Lab</h1>'
                '<p>Discover audience motivations in surveys and predict segment membership from behavior.</p></div>'
            )
        with reset:
            st.button("Reset demo", on_click=reset_demo, width="stretch")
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
    survey_tab, predict_tab, activate_tab = st.tabs(
        ["1  Discover what to predict", "2  Predict at scale", "3  From prediction to decision"]
    )
    with survey_tab:
        show_discovery(population, discovery, fitted)
    with predict_tab:
        show_prediction(population, discovery, fitted)
    with activate_tab:
        show_activation(population, discovery, fitted)


if __name__ == "__main__":
    main()
