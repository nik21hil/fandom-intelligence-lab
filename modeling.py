"""Deterministic synthetic population, independent model fits, and evaluation."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DEFAULT_SEED = 42
DEFAULT_SIGNAL = 0.55
LOW_SIGNAL = 0.10
HIGH_SIGNAL = 0.85
DEFAULT_THRESHOLD = 0.40
PANEL_SIZE = 6_000
SCORING_SIZE = 4_000

SEGMENTS = ("Casual Viewers", "Story Enthusiasts", "Collectors", "Community Fans")
SEGMENT_SHORT = ("Casual", "Story", "Collectors", "Community")
SURVEY_COLUMNS = (
    "Narrative interest",
    "Emotional attachment",
    "Collecting interest",
    "Community participation",
    "Viewing motivation",
    "New experiences",
)
BEHAVIOR_COLUMNS = (
    "Content sessions",
    "Viewing days",
    "Merchandise purchases",
    "Related searches",
    "Days since last visit",
    "Community event interactions",
    "Browsing categories",
)

# The generator uses overlapping latent profiles. Display labels are assigned
# from fitted survey centroids and never copied from these generator rows.
_PREVALENCE = (0.35, 0.30, 0.22, 0.13)
_SURVEY_MEANS = np.array([
    [2.7, 2.2, 1.7, 1.7, 2.9, 2.3],
    [4.5, 4.3, 2.4, 2.4, 4.3, 3.8],
    [3.3, 3.5, 4.6, 2.4, 3.4, 4.0],
    [3.6, 4.0, 2.7, 4.6, 3.7, 4.3],
])
_BEHAVIOR_MEANS = np.array([
    [-0.55, -0.35, -0.45, -0.50, 0.55, -0.35, -0.50],
    [0.75, 0.75, -0.20, 0.55, -0.40, -0.12, 0.30],
    [0.10, -0.05, 1.15, 0.45, 0.02, -0.12, 0.50],
    [0.42, 0.35, 0.23, 0.70, -0.32, 1.30, 0.65],
])
_MEDIANS = np.array([9, 6, 1, 4, 7, 1, 4])
_UPPER_CAPS = np.array([120, 30, 30, 90, 30, 40, 18])
_ACTIVITY_LOADING = np.array([0.52, 0.48, 0.20, 0.36, -0.48, 0.20, 0.42])


@dataclass(frozen=True)
class Population:
    ids: np.ndarray
    survey: np.ndarray
    discovery: np.ndarray
    training: np.ndarray
    evaluation: np.ndarray
    nonrespondents: np.ndarray
    behavior_component: np.ndarray
    behavior_noise: np.ndarray
    shared_activity: np.ndarray
    residual_noise: np.ndarray


@dataclass(frozen=True)
class SurveyDiscovery:
    discovery_sizes: np.ndarray
    profiles: np.ndarray
    training_labels: np.ndarray
    evaluation_labels: np.ndarray
    coordinates: np.ndarray
    explained_variance: np.ndarray
    agreement_ari: float


@dataclass(frozen=True)
class BehavioralFit:
    evaluation_probabilities: np.ndarray
    nonrespondent_probabilities: np.ndarray
    coordinates: np.ndarray
    explained_variance: np.ndarray
    behavior_ari: float
    majority_f1: float
    macro_f1: float
    accuracy: float
    confusion: np.ndarray
    per_class: pd.DataFrame


@dataclass(frozen=True)
class Selection:
    selected: int
    coverage: float
    precision: float | None
    recall: float | None


def simulate_population(seed: int = DEFAULT_SEED) -> Population:
    """Generate respondent surveys and freeze IDs, partitions, and random draws."""
    survey_rng, behavior_rng, split_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
    )
    total = PANEL_SIZE + SCORING_SIZE
    latent = survey_rng.choice(len(SEGMENTS), size=total, p=_PREVALENCE)
    survey_noise = survey_rng.normal(0, 0.74, (PANEL_SIZE, len(SURVEY_COLUMNS)))
    response_style = survey_rng.normal(0, 0.27, (PANEL_SIZE, 1))
    survey = np.rint(_SURVEY_MEANS[latent[:PANEL_SIZE]] + survey_noise + response_style)
    order = split_rng.permutation(PANEL_SIZE)
    first, second = int(0.4 * PANEL_SIZE), int(0.8 * PANEL_SIZE)
    return Population(
        ids=np.array([f"FAN-{i:05d}" for i in range(1, total + 1)]),
        survey=np.clip(survey, 1, 5).astype(np.int8),
        discovery=order[:first],
        training=order[first:second],
        evaluation=order[second:],
        nonrespondents=np.arange(PANEL_SIZE, total),
        behavior_component=_BEHAVIOR_MEANS[latent],
        behavior_noise=behavior_rng.normal(size=(total, len(BEHAVIOR_COLUMNS))),
        shared_activity=behavior_rng.normal(size=(total, 1)),
        residual_noise=behavior_rng.normal(size=(total, len(BEHAVIOR_COLUMNS))),
    )


def behavior_features(population: Population, signal: float) -> np.ndarray:
    """Construct fixed-window activity proxies using aligned, fixed noise draws."""
    if not 0.0 <= signal <= 1.0:
        raise ValueError("Behavioral signal must be between zero and one.")
    standardized = (
        signal * population.behavior_component
        + np.sqrt(1 - signal**2) * population.behavior_noise
        + population.shared_activity * _ACTIVITY_LOADING
        + 0.32 * population.residual_noise
    )
    counts = np.rint((_MEDIANS + 1) * np.exp(0.75 * standardized) - 1)
    return np.clip(counts, 0, _UPPER_CAPS).astype(np.int16)


def _display_order(profiles: np.ndarray) -> np.ndarray:
    """Match descriptive names to the discovery profiles via survey signatures."""
    centered = profiles - profiles.mean(axis=0)
    narrative, emotion, collecting, community, _, _ = centered.T
    scores = np.vstack([
        -centered.mean(axis=1),
        (narrative + emotion) / 2 - 0.30 * (collecting + community) / 2,
        collecting - 0.30 * (narrative + community) / 2,
        community - 0.30 * (narrative + collecting) / 2,
    ])
    order = max(
        permutations(range(len(SEGMENTS))),
        key=lambda candidate: scores[np.arange(len(SEGMENTS)), candidate].sum(),
    )
    return np.array(order)


@threadpool_limits.wrap(limits=1)
def discover_survey_segments(population: Population, seed: int = DEFAULT_SEED) -> SurveyDiscovery:
    """Fit discovery and independent replication rules on disjoint survey subsets."""
    survey = population.survey
    scaler = StandardScaler().fit(survey[population.discovery])
    scaled_discovery = scaler.transform(survey[population.discovery])
    clusters = KMeans(n_clusters=len(SEGMENTS), n_init=16, random_state=seed).fit(scaled_discovery)
    profiles = scaler.inverse_transform(clusters.cluster_centers_)
    order = _display_order(profiles)
    raw_to_display = np.argsort(order)
    training_labels = raw_to_display[clusters.predict(scaler.transform(survey[population.training]))]
    scaled_evaluation = scaler.transform(survey[population.evaluation])
    evaluation_labels = raw_to_display[clusters.predict(scaled_evaluation)]

    replication = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=len(SEGMENTS), n_init=16, random_state=seed + 1),
    ).fit(survey[population.training])
    agreement_ari = adjusted_rand_score(
        evaluation_labels, replication.predict(survey[population.evaluation])
    )
    pca = PCA(n_components=2, svd_solver="full").fit(scaled_discovery)
    sizes = np.bincount(clusters.labels_, minlength=len(SEGMENTS))
    return SurveyDiscovery(
        discovery_sizes=sizes[order],
        profiles=profiles[order],
        training_labels=training_labels,
        evaluation_labels=evaluation_labels,
        coordinates=pca.transform(scaled_evaluation),
        explained_variance=pca.explained_variance_ratio_,
        agreement_ari=float(agreement_ari),
    )


@threadpool_limits.wrap(limits=1)
def fit_behavior_model(
    population: Population,
    discovery: SurveyDiscovery,
    signal: float,
    seed: int = DEFAULT_SEED,
) -> BehavioralFit:
    """Fit on training proxies and frozen survey labels. Score two separate cohorts."""
    features = behavior_features(population, signal)
    train = features[population.training]
    evaluation = features[population.evaluation]
    labels = np.arange(len(SEGMENTS))
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=500)
    ).fit(train, discovery.training_labels)
    evaluation_probabilities = classifier.predict_proba(evaluation)
    nonrespondent_probabilities = classifier.predict_proba(features[population.nonrespondents])
    predictions = classifier.classes_[evaluation_probabilities.argmax(axis=1)]
    truth = discovery.evaluation_labels
    majority_label = np.bincount(discovery.training_labels, minlength=len(SEGMENTS)).argmax()
    majority = np.full(len(truth), majority_label)

    # The behavior-only comparison and projection both fit on training proxies.
    scaler = classifier.named_steps["standardscaler"]
    scaled_train = scaler.transform(train)
    scaled_evaluation = scaler.transform(evaluation)
    behavior_clusters = KMeans(n_clusters=len(SEGMENTS), n_init=16, random_state=seed).fit(scaled_train)
    pca = PCA(n_components=2, svd_solver="full").fit(scaled_train)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, zero_division=0
    )
    return BehavioralFit(
        evaluation_probabilities=evaluation_probabilities,
        nonrespondent_probabilities=nonrespondent_probabilities,
        coordinates=pca.transform(scaled_evaluation),
        explained_variance=pca.explained_variance_ratio_,
        behavior_ari=float(adjusted_rand_score(truth, behavior_clusters.predict(scaled_evaluation))),
        majority_f1=float(f1_score(truth, majority, average="macro", labels=labels)),
        macro_f1=float(f1_score(truth, predictions, average="macro", labels=labels)),
        accuracy=float(accuracy_score(truth, predictions)),
        confusion=confusion_matrix(truth, predictions, labels=labels),
        per_class=pd.DataFrame({
            "Segment": SEGMENTS, "Precision": precision, "Recall": recall, "F1": f1, "Support": support,
        }),
    )


def select_audience(
    probabilities: np.ndarray, threshold: float, membership: np.ndarray | None = None
) -> Selection:
    """Summarize one segment's threshold rule, with labels only when available."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Probability threshold must be between zero and one.")
    if probabilities.ndim != 1 or not probabilities.size:
        raise ValueError("Provide one probability per member of a nonempty audience.")
    if membership is not None and membership.shape != probabilities.shape:
        raise ValueError("Provide one membership value per probability.")
    mask = probabilities >= threshold
    count = int(mask.sum())
    if membership is None:
        return Selection(count, count / mask.size, None, None)
    correct = int(np.count_nonzero(mask & membership))
    positives = int(membership.sum())
    return Selection(
        count, count / mask.size, correct / count if count else None,
        correct / positives if positives else None,
    )


def threshold_curve(probabilities: np.ndarray, membership: np.ndarray) -> pd.DataFrame:
    """Evaluate the same threshold rule on the complete UI slider grid."""
    thresholds = np.arange(101) / 100
    selections = [select_audience(probabilities, threshold, membership) for threshold in thresholds]
    return pd.DataFrame({
        "Threshold": thresholds,
        "Precision": [entry.precision for entry in selections],
        "Coverage": [entry.coverage for entry in selections],
    })
