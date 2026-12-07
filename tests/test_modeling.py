import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from modeling import (
    BEHAVIOR_COLUMNS,
    DEFAULT_SEED,
    DEFAULT_SIGNAL,
    HIGH_SIGNAL,
    PANEL_SIZE,
    SCORING_SIZE,
    SEGMENTS,
    behavior_features,
    discover_survey_segments,
    fit_behavior_model,
    select_audience,
    simulate_population,
    threshold_curve,
)


class ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.population = simulate_population()
        cls.discovery = discover_survey_segments(cls.population)
        cls.fitted = fit_behavior_model(cls.population, cls.discovery, DEFAULT_SIGNAL)

    def test_same_seed_reproduces_splits_labels_scores_and_metrics(self):
        population = simulate_population(DEFAULT_SEED)
        discovery = discover_survey_segments(population, DEFAULT_SEED)
        fitted = fit_behavior_model(population, discovery, DEFAULT_SIGNAL, DEFAULT_SEED)
        for field in ("ids", "survey", "discovery", "training", "evaluation", "nonrespondents"):
            np.testing.assert_array_equal(getattr(population, field), getattr(self.population, field))
        np.testing.assert_array_equal(discovery.training_labels, self.discovery.training_labels)
        np.testing.assert_array_equal(discovery.evaluation_labels, self.discovery.evaluation_labels)
        np.testing.assert_allclose(fitted.evaluation_probabilities, self.fitted.evaluation_probabilities)
        for field in ("macro_f1", "majority_f1", "accuracy", "behavior_ari"):
            self.assertAlmostEqual(getattr(fitted, field), getattr(self.fitted, field))
        self.assertAlmostEqual(discovery.agreement_ari, self.discovery.agreement_ari)

    def test_partitions_and_fits_use_only_permitted_rows(self):
        population = self.population
        partitions = [population.discovery, population.training, population.evaluation, population.nonrespondents]
        self.assertEqual([len(split) for split in partitions], [2400, 2400, 1200, 4000])
        self.assertEqual(len(np.unique(population.ids[np.concatenate(partitions)])), PANEL_SIZE + SCORING_SIZE)
        self.assertEqual(population.survey.shape, (PANEL_SIZE, 6))

        # Capture the actual inputs at every fit, including both PCA models.
        records = {estimator: [] for estimator in (StandardScaler, KMeans, LogisticRegression, PCA)}

        def record_fit(estimator):
            original_fit = estimator.fit

            def recording_fit(instance, features, *args, **kwargs):
                records[estimator].append(np.array(features, copy=True))
                return original_fit(instance, features, *args, **kwargs)

            return recording_fit

        with (
            patch.object(StandardScaler, "fit", record_fit(StandardScaler)),
            patch.object(KMeans, "fit", record_fit(KMeans)),
            patch.object(LogisticRegression, "fit", record_fit(LogisticRegression)),
            patch.object(PCA, "fit", record_fit(PCA)),
        ):
            discovery = discover_survey_segments(population)
            fit_behavior_model(population, discovery, DEFAULT_SIGNAL)
        discovery_survey = population.survey[population.discovery]
        training_survey = population.survey[population.training]
        training_behavior = behavior_features(population, DEFAULT_SIGNAL)[population.training]
        self.assertEqual(len(records[StandardScaler]), 3)
        for actual, expected in zip(records[StandardScaler], (discovery_survey, training_survey, training_behavior)):
            np.testing.assert_array_equal(actual, expected)
        scaled_discovery = StandardScaler().fit_transform(discovery_survey)
        scaled_training_survey = StandardScaler().fit_transform(training_survey)
        scaled_training_behavior = StandardScaler().fit_transform(training_behavior)
        self.assertEqual(len(records[KMeans]), 3)
        for actual, expected in zip(records[KMeans], (scaled_discovery, scaled_training_survey, scaled_training_behavior)):
            np.testing.assert_allclose(actual, expected)
        self.assertEqual(len(records[LogisticRegression]), 1)
        np.testing.assert_allclose(records[LogisticRegression][0], scaled_training_behavior)
        self.assertEqual(len(records[PCA]), 2)
        np.testing.assert_allclose(records[PCA][0], scaled_discovery)
        np.testing.assert_allclose(records[PCA][1], scaled_training_behavior)

    def test_signal_changes_recovery_with_the_survey_fixed(self):
        population = self.population
        neutral = behavior_features(population, 0.0)
        swapped = replace(population, behavior_component=population.behavior_component[::-1].copy())
        np.testing.assert_array_equal(neutral, behavior_features(swapped, 0.0))
        stronger = behavior_features(population, HIGH_SIGNAL)
        self.assertEqual(neutral.shape[1], len(BEHAVIOR_COLUMNS))
        self.assertFalse(np.array_equal(neutral, stronger))
        weak = fit_behavior_model(population, self.discovery, 0.0)
        strong = fit_behavior_model(population, self.discovery, HIGH_SIGNAL)
        self.assertLess(abs(weak.macro_f1 - weak.majority_f1), 0.12)
        self.assertGreater(strong.macro_f1, weak.macro_f1)
        self.assertGreater(strong.macro_f1, strong.majority_f1)
        self.assertNotAlmostEqual(weak.behavior_ari, strong.behavior_ari)
        rerun = discover_survey_segments(population)
        np.testing.assert_array_equal(self.discovery.evaluation_labels, rerun.evaluation_labels)
        np.testing.assert_array_equal(self.discovery.coordinates, rerun.coordinates)
        self.assertEqual(self.discovery.agreement_ari, rerun.agreement_ari)

    def test_probabilities_are_finite_and_normalized_for_both_cohorts(self):
        for scores, size in ((self.fitted.evaluation_probabilities, 1200),
                             (self.fitted.nonrespondent_probabilities, SCORING_SIZE)):
            self.assertEqual(scores.shape, (size, len(SEGMENTS)))
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue(((0 <= scores) & (scores <= 1)).all())
            np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-12)

    def test_confusion_and_per_class_metrics_match_independent_calculation(self):
        actual = self.discovery.evaluation_labels
        predicted = self.fitted.evaluation_probabilities.argmax(axis=1)
        labels = list(range(len(SEGMENTS)))
        expected = classification_report(actual, predicted, labels=labels, target_names=SEGMENTS,
                                         output_dict=True, zero_division=0)
        self.assertEqual(self.fitted.confusion.sum(), len(actual))
        np.testing.assert_array_equal(self.fitted.confusion, confusion_matrix(actual, predicted, labels=labels))
        self.assertAlmostEqual(self.fitted.macro_f1, expected["macro avg"]["f1-score"])
        self.assertAlmostEqual(self.fitted.accuracy, np.mean(actual == predicted))
        for row in self.fitted.per_class.to_dict("records"):
            for column, name in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1-score"), ("Support", "support")):
                self.assertAlmostEqual(row[column], expected[row["Segment"]][name])
        largest = max(labels, key=lambda label: (self.discovery.training_labels == label).sum())
        self.assertAlmostEqual(self.fitted.majority_f1, f1_score(actual, np.full(len(actual), largest), average="macro"))

    def test_threshold_curve_is_monotone_in_coverage_for_each_segment(self):
        for segment in range(len(SEGMENTS)):
            probabilities = self.fitted.evaluation_probabilities[:, segment]
            members = self.discovery.evaluation_labels == segment
            curve = threshold_curve(probabilities, members)
            self.assertEqual(len(curve), 101)
            self.assertTrue(curve["Coverage"].is_monotonic_decreasing)
            self.assertEqual(curve["Coverage"].iloc[0], 1.0)
            self.assertEqual(curve["Coverage"].iloc[-1], 0.0)
            self.assertTrue(np.isnan(curve["Precision"].iloc[-1]))

    def test_selection_counts_and_edge_cases(self):
        probabilities = np.array([0.10, 0.45, 0.67, 0.70])
        members = np.array([False, True, False, True])
        selected = select_audience(probabilities, 0.45, members)
        self.assertEqual((selected.selected, selected.coverage, selected.precision, selected.recall),
                         (3, 0.75, 2 / 3, 1.0))
        unlabelled = select_audience(probabilities, 0.45)
        self.assertEqual((unlabelled.selected, unlabelled.coverage), (3, 0.75))
        self.assertIsNone(unlabelled.precision)
        self.assertIsNone(unlabelled.recall)
        empty = select_audience(probabilities, 1.0, members)
        self.assertEqual((empty.selected, empty.coverage, empty.recall), (0, 0.0, 0.0))
        self.assertIsNone(empty.precision)
        self.assertIsNone(select_audience(probabilities, 0.0, np.zeros(4, dtype=bool)).recall)
        for signal in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                behavior_features(self.population, signal)
            with self.assertRaises(ValueError):
                select_audience(probabilities, signal)
        with self.assertRaises(ValueError):
            select_audience(np.array([]), 0.2)
        with self.assertRaises(ValueError):
            select_audience(probabilities, 0.2, members[:2])


if __name__ == "__main__":
    unittest.main()
