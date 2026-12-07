"""Exercise Streamlit widgets and confirm reruns produce valid Plotly figures."""

import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from modeling import DEFAULT_SIGNAL, DEFAULT_THRESHOLD, HIGH_SIGNAL, LOW_SIGNAL, SEGMENTS


APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def metric(self, app, label):
        return next(entry.value for entry in app.metric if entry.label == label)

    def assert_app_healthy(self, app, chart_count):
        self.assertFalse(list(app.exception), list(app.exception))
        self.assertEqual(sum(button.key in {"view_0", "view_1", "view_2"} for button in app.button), 3)
        charts = app.get("plotly_chart")
        self.assertEqual(len(charts), chart_count)
        for chart in charts:
            self.assertTrue(json.loads(chart.proto.spec)["data"])

    def test_interactive_controls_and_reset(self):
        app = AppTest.from_file(str(APP), default_timeout=25).run()
        self.assert_app_healthy(app, 4)
        self.assertTrue(any("Illustrative synthetic data" in item.proto.body for item in app.get("html")))
        self.assertTrue(any("creative interpretations" in item.proto.body for item in app.get("html")))
        app.button(key="view_1").click().run()
        self.assert_app_healthy(app, 2)
        initial_f1 = self.metric(app, "Holdout macro-F1")
        initial_ari = self.metric(app, "Survey agreement · ARI")

        for label, expected in (("Low signal", LOW_SIGNAL), ("High signal", HIGH_SIGNAL)):
            next(entry for entry in app.button if entry.label == label).click().run()
            self.assert_app_healthy(app, 2)
            self.assertEqual(app.slider(key="signal").value, expected)
            self.assertEqual(self.metric(app, "Survey agreement · ARI"), initial_ari)

        app.slider(key="signal").set_value(0.0).run()
        self.assert_app_healthy(app, 2)
        self.assertNotEqual(self.metric(app, "Holdout macro-F1"), initial_f1)
        self.assertEqual(self.metric(app, "Survey agreement · ARI"), initial_ari)

        app.button(key="view_2").click().run()
        app.selectbox(key="segment").set_value(SEGMENTS[2]).run()
        self.assertTrue(any("Collectible announcement" in item.proto.body for item in app.get("html")))
        app.slider(key="threshold").set_value(0.0).run()
        self.assertEqual(self.metric(app, "Selected people"), "1,200")
        self.assertEqual(self.metric(app, "Selected for activation"), "4,000 · 100.0%")
        app.slider(key="threshold").set_value(1.0).run()
        self.assert_app_healthy(app, 1)
        self.assertEqual(self.metric(app, "Precision"), "N/A")
        self.assertEqual(self.metric(app, "Selected people"), "0")

        app.button(key="view_1").click().run()
        self.assertEqual(app.slider(key="signal").value, 0.0)
        app.button(key="view_2").click().run()
        self.assertEqual(app.slider(key="threshold").value, 1.0)
        self.assertEqual(app.selectbox(key="segment").value, SEGMENTS[2])

        next(entry for entry in app.button if entry.label == "Reset view").click().run()
        self.assert_app_healthy(app, 1)
        self.assertEqual(app.slider(key="threshold").value, DEFAULT_THRESHOLD)
        self.assertEqual(app.selectbox(key="segment").value, SEGMENTS[1])
        app.button(key="view_1").click().run()
        self.assertEqual(app.slider(key="signal").value, 0.0)
        next(entry for entry in app.button if entry.label == "Reset view").click().run()
        self.assert_app_healthy(app, 2)
        self.assertEqual(app.slider(key="signal").value, DEFAULT_SIGNAL)
        self.assertEqual(self.metric(app, "Holdout macro-F1"), initial_f1)


if __name__ == "__main__":
    unittest.main()
