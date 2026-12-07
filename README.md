# Fandom Intelligence Lab

An interactive synthetic reconstruction for the ACM Web Conference 2027 Industry Showcase. Discover audience motivations from simulated surveys, learn their behavioral proxies, and decide which profiles to select at a given probability threshold.

## Run locally

Open the extracted `Fandom_Intelligence_Lab` folder in a terminal. Use 64-bit Python 3.13. From PowerShell on Windows, run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, run:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) if the browser does not open automatically. Press `Ctrl+C` in the terminal to stop. After installation the app runs offline. It generates its data in memory, uses local charts and system fonts, and requires no API keys or external assets.

To run the checks with the virtual environment’s Python:

```bash
python -m unittest discover -s tests -v
```

On Windows you can run the same command with `.\.venv\Scripts\python.exe` in place of `python`. `test_modeling.py` checks data and model invariants. `test_app.py` exercises the widget state, reset, empty selections, and chart output using Streamlit AppTest.

## What the simulation represents

- **People.** Seed 42 generates 6,000 panel respondents and 4,000 scoring-only synthetic people. The simulated latent prevalence is 35% / 30% / 22% / 13%. The generator uses a shared latent influence on behavior and survey answers. A separate person-level shuffle assigns 2,400 respondents to discovery, 2,400 to supervised training, and 1,200 to evaluation. Each person belongs to one partition. The scoring-only cohort receives behavior features and predicted probabilities.
- **Survey constructs.** Narrative interest, emotional attachment, collecting interest, community participation, viewing motivation, and willingness to seek new experiences use overlapping latent means, independent response noise, and a shared response-style term. Rounded responses are clipped to 1–5. The four segment names describe the fitted survey profiles. A one-to-one assignment matches discovery centroid patterns to the four survey signatures, independent of raw cluster numbering and generator archetype IDs.
- **Behavioral proxies.** The observation window is 30 days. Features capture content sessions, viewing days, merchandise purchases, related searches, days since the last visit, community event interactions, and browsing categories. Activity overlaps across profiles. An independent common activity factor induces correlation among proxies. Independent residual noise remains even at maximum signal. Demographic features are omitted.
- **Signal knob.** The continuous proxy before count conversion is `s * latent_mean + sqrt(1 - s**2) * noise + activity * loading + 0.32 * residual_noise`. A monotone exponential transformation, rounding, and bounds turn the proxy into counts or recency. At zero signal, all features come from class-neutral random draws. IDs, partition membership, survey values, and draws remain fixed across signal changes. The observed metrics depend on the seed and finite sample.

## Fit and evaluate

1. Fit a survey scaler and four-cluster K-means rule on discovery respondents. Freeze both and assign survey-derived labels to the training and evaluation respondents. A second scaler and K-means rule fit exclusively on the training surveys, providing an independent agreement check.
2. Fit a separate scaler and multinomial logistic regression on training behavior and the frozen survey-derived labels. Inputs are restricted to aggregated behavioral features. Score the holdout and scoring-only cohort through the same fitted pipeline. The majority baseline uses the largest training label. A behavior-only K-means baseline fits on the scaled training behavior, then assigns clusters to evaluation respondents.
3. Compute every performance and activation number from the resulting assignments or scored probabilities. The app precomputes its three demo signal settings once per cache lifetime. Other settings fit on demand. Changing the activation threshold or selected segment reuses the existing model fits. Survey PCA fits on discovery and behavior PCA fits on training. Both transform the same holdout IDs.

| Readout | Definition |
| --- | --- |
| Holdout macro-F1 | Mean of the four segment F1 scores from argmax predictions. |
| Accuracy and normalized confusion | Share of correct argmax predictions. Each confusion matrix row divides by the corresponding true survey-derived group size. |
| Survey agreement ARI | Adjusted Rand Index between the two independently fitted survey rules on the common holdout. ARI adjusts for chance and is invariant to cluster numbering. |
| Behavior-only ARI | Agreement between behavior-only clusters and the frozen survey assignments on those same holdout respondents. |
| Threshold precision | True members among selected holdout respondents. Displays `N/A` when selection is empty. |
| Threshold recall | Selected true members divided by all true members of the selected survey segment in the holdout. |
| Threshold coverage and count | Number and share of people whose score meets the cutoff. Reported separately for the holdout and the scoring-only cohort. |

PCA compresses each space to two components. Agreement between clustering fits addresses stability under the simulated sampling process. Construct validity and generalization to a real audience require independent evidence. Probability estimates are uncalibrated. Survey participation bias and behavior drift can change recovery and reach. A real application requires consented, purpose-limited data and review of segment definitions and unintended exclusions. The creative examples are hypotheses for randomized campaign experiments. Predictive metrics evaluate audience recovery. Randomized experiments measure incremental campaign impact.

## One-minute recording

Record the app viewport at 1920×1080 or 1280×720. Use a clean browser window, dismiss other notifications, and rehearse using the final screen capture size. Try 90% browser zoom at 720p if you need more vertical room. Use H.264 MP4 and keep the file under 50 MB. The full analysis stays accessible below the first screen.

| Time | On-screen action |
| --- | --- |
| 0–9 s | Start at **Discover what to predict**. Show the title, synthetic-data banner, and workflow. |
| 9–23 s | Hover over a survey heatmap cell and use the fitted profiles to explain how the survey defines prediction targets. |
| 23–36 s | Go to **Predict at scale**. Click **Low signal** and point to holdout F1 and survey ARI. Click **High signal** before moving to activation. |
| 36–49 s | Go to **From prediction to decision**, select **Story Enthusiasts**, and raise the threshold from 0.40 to 0.60. Point to the holdout precision and coverage, then to the separate scoring-only audience size. |
| 49-60 s | Scroll inside the activation pane to show the story-focused trailer hypothesis and the randomized experiment caveat. **Reset view** restores the current view's controls. |

If the probability bars are central to your narration, scroll to them in **Predict at scale** before moving to the activation tab.

**Voiceover draft**

> Two fans can watch the same series for very different reasons. Fandom Intelligence Lab uses synthetic data to show how we can learn those differences from surveys. First, we cluster survey responses into four profiles. Those assignments become the targets for a model trained on viewing, search, purchase, and other activity signals. When I lower the behavioral signal, holdout performance drops while the survey agreement stays the same. I can then choose a segment and raise the probability cutoff to see how precision and reach change. A story-focused trailer is one campaign hypothesis. A randomized experiment can tell us whether it drives incremental results.

## Dependency versions

The verification environment uses 64-bit Python 3.13.5 on Windows, Streamlit 1.50.0, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, Plotly 6.3.0, and threadpoolctl 3.6.0. The resolved numerical dependency is SciPy 1.16.2. Numerical results are generated on launch using the displayed seed.
