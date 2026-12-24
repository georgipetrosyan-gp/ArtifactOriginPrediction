# 🏺 Artifact Origin Prediction

**Predicting a museum artifact's country label from its catalog metadata.**

> Student machine learning project, **UFAR (French University in Armenia), 2026**, supervised by **Varazdat Avetisyan** and **Varuzhan Baghdasaryan**.

On a held-out test set of 12,825 artifacts and 102 countries, a neural network reaches **52.1% accuracy**, **0.328 Macro F1** and **0.949 ROC-AUC**.

```mermaid
flowchart LR
    A[8 collections] --> B[Unified schema] --> C[Cleaning] --> D[Features] --> E[Model benchmark] --> F[Streamlit demo]
```

## Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Data](#data)
- [Training](#training)
- [Evaluation](#evaluation)
- [Pre-trained model](#pre-trained-model)
- [Results](#results)
- [Demo](#demo)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Contributing and license](#contributing-and-license)
- [Acknowledgements](#acknowledgements)

## Overview

Can materials, periods, dates and measurements alone tell us where an artifact comes from? This project treats the question as **supervised multi-class classification**, with a standardized country label (`origin`) as the target.

## Requirements

The notebook is built for **Google Colab** with Google Drive storage.

```bash
pip install aiohttp playwright pycountry geonamescache scikit-learn joblib matplotlib seaborn pandas numpy
playwright install chromium
playwright install-deps chromium
```

To run only the demo app:

```bash
git clone https://github.com/georgipetrosyan-gp/ArtifactOriginPrediction.git
cd ArtifactOriginPrediction
pip install -r requirements.txt
```

## Data

| Source | Collection method |
| :--- | :--- |
| Penn Museum | Web scraping (Playwright) |
| The Metropolitan Museum of Art | Web scraping (Playwright) |
| Wikimedia Commons | MediaWiki API |
| Victoria and Albert Museum | V&A API |
| Cleveland Museum of Art | Open dataset |
| Art Institute of Chicago | Open dataset |
| National Gallery of Art | Open dataset |
| Museum of Modern Art | Open dataset |

All sources share one schema: `origin`, `period`, `material`, `length`, `width`, `height`, `year_start`, `year_end`. Dimensions are in centimeters and BCE years are negative. Records remain subject to each institution's terms of use.

**Getting the data**, in one of two ways:

- place `artifacts_master_merged.csv` in `MyDrive/`, or
- run the collectors, add the open datasets under `/content/bulk_museums/`, and rebuild the merged file.

A rebuild writes `artifacts_master_v2.csv`, while the cleaning cell reads `artifacts_master_merged.csv`, so update that path after rebuilding.

### Cleaning

| Step | Records |
| :--- | ---: |
| Merged dataset (182 country labels) | 249,381 |
| Remove exact duplicates | 249,380 |
| Require a date range and a width or height | 223,160 |
| Keep classes with ≥ 10 records, cap each at 6,000 | **85,500** |

Dates outside −10,000 to 2026 and dimensions outside 0–1,000 cm are treated as missing.

<p align="center">
  <img src="images/eda_univariate.png" alt="Top countries, creation years, heights and missing values" width="800">
  <br><em>Class sizes, dates, heights and missing values.</em>
</p>

<p align="center">
  <img src="images/eda_by_country.png" alt="Box plots of creation year and height by country" width="800">
  <br><em>Egyptian objects are markedly older and smaller than those in most other large classes.</em>
</p>

## Training

Open `ArtifactOrigin_Prediction.ipynb` and run the preparation, EDA and modeling sections in order.

**Split:** stratified 70 / 15 / 15 (59,850 train, 12,825 validation, 12,825 test), seed `42`. Preprocessing is fitted on the training set only.

**Features** (713 after transformation):

| Group | Features |
| :--- | :--- |
| Time | start year, end year, midpoint, duration |
| Size | log length, width, height and area; aspect ratio |
| Missingness | one flag per dimension |
| Material | primary material (one-hot), material count, TF-IDF |
| Period or style | TF-IDF |

Country names and many demonyms are removed from the text fields to limit target leakage.

**Hyperparameters searched:**

| Model | Settings |
| :--- | :--- |
| Logistic Regression | `C` ∈ {0.5, 2.0}, balanced class weights |
| Linear SVM | `C` ∈ {0.1, 1.0}, balanced class weights |
| Complement Naive Bayes | `alpha` ∈ {0.1, 1.0} |
| Decision Tree | `max_depth` ∈ {15, 25}, balanced class weights |
| Random Forest | 60 trees, `max_depth` ∈ {15, 22}, balanced class weights |
| k-NN | `k` ∈ {5, 11}, cosine distance |
| Neural Network (MLP) | layers (128, 64), 30 iterations max, early stopping |

## Evaluation

Run notebook section **8.7** to compare models on the validation set, then **8.9** to evaluate the selected model on the test set.

The primary metric is **Macro F1**, which weights every country equally. **Selection rule:** among models with a train/validation Macro F1 gap below 0.20, take the highest validation Macro F1.

## Pre-trained model

The demo app loads [`model.joblib`](model.joblib) from the repository root. Only load `joblib` files from sources you trust, with a compatible scikit-learn version.

## Results

### Selected model

| Metric | Validation | Test |
| :--- | ---: | ---: |
| Accuracy | 0.519 | **0.521** |
| Macro precision | 0.396 | **0.417** |
| Macro recall | 0.305 | **0.303** |
| Macro F1 | 0.327 | **0.328** |
| ROC-AUC (one-vs-rest, macro) | 0.946 | **0.949** |

The model ranks countries well (high ROC-AUC), but naming the single correct country remains hard, especially for rare classes.

### Model comparison (validation)

| Model | Accuracy | Macro F1 | Train F1 | Gap |
| :--- | ---: | ---: | ---: | ---: |
| k-NN (k=11)¹ | 0.510 | 0.345 | 0.998 | 0.654 |
| **Neural Network** | **0.519** | **0.327** | **0.413** | **0.085** |
| Logistic Regression | 0.375 | 0.271 | 0.346 | 0.075 |
| Linear SVM | 0.389 | 0.269 | 0.368 | 0.099 |
| Decision Tree | 0.255 | 0.255 | 0.379 | 0.125 |
| Random Forest | 0.341 | 0.231 | 0.288 | 0.057 |
| Complement Naive Bayes | 0.392 | 0.150 | 0.161 | 0.011 |
| Baseline (most frequent) | 0.070 | 0.001 | 0.001 | 0.000 |

¹ Trained on a 15,000-row subset; rejected for overfitting.

<p align="center">
  <img src="images/model_comparison.png" alt="Accuracy, Macro F1 and ROC-AUC of all models" width="800">
</p>

### Additional experiments

- **Larger MLP:** with up to 100 iterations, layers (256, 128) reached **0.390** validation Macro F1 and (128, 64) reached 0.344. These were run after selection and were not tested.
- **3-fold cross-validation** on 15,000 training rows: Macro F1 **0.197 ± 0.008**. This sample leaves very few examples of rare classes.
- **Learning curve:** validation Macro F1 rose from 0.150 to 0.327 as training data grew.

<p align="center">
  <img src="images/learning_curve.png" alt="Learning curve of the neural network" width="800">
</p>

### Error analysis

Among the ten largest classes, China is recognized best (86%) and France worst (37%). Objects from several countries are often mistaken for United States objects, and 14% of Dutch objects are predicted as Italian.

<p align="center">
  <img src="images/confusion_matrix.png" alt="Confusion matrix for the ten largest countries" width="800">
</p>

### Feature importance

In the Random Forest benchmark (not the selected network), date features rank highest, followed by size and shape.

<p align="center">
  <img src="images/feature_importance.png" alt="Top 20 features of the Random Forest" width="800">
</p>

## Demo

```bash
streamlit run app.py
```

Enter a material, period, date range and dimensions (at least a width or height) to see the **five highest-scoring countries**.

## Limitations

**Intended use:** learning and research. **Not** for authentication, provenance decisions or repatriation claims.

- `origin` may mean find-spot, geography, culture or artist's nationality, depending on the source.
- Automatic country resolution produces some implausible labels.
- The model may partly learn which museum a record came from.
- Dynasty, region and city names can still point strongly to one country.
- The data is imbalanced (600 : 1 between the largest and smallest class).
- No Armenian records survived cleaning, so the model cannot predict Armenia.
- Images are not used.

## Project structure

```text
├── ArtifactOrigin_Prediction.ipynb   # Data collection, analysis and modeling
├── app.py                            # Streamlit demo
├── model.joblib                      # Model bundle used by the app
├── requirements.txt                  # App dependencies
├── assets/                           # App artwork
└── images/                           # README figures
```

## Contributing and license

Issues and suggestions are welcome. No license has been specified yet.

## Acknowledgements

Supervised by **Varazdat Avetisyan** and **Varuzhan Baghdasaryan** at **UFAR**, 2026.

Thanks to the museums and Wikimedia contributors who make their collection data accessible.
