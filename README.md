# ArtifactOriginPrediction
Predicting the country of origin of museum artifacts from their date, size, material and period using machine learning

# Predicting the Country of Origin of Museum Artifacts

An end-to-end machine learning project that predicts the country of origin of museum artifacts from their creation date, dimensions, material and period.

# ! THIS IS AN EDUCATIONAL PROJECT SUPERVISED BY PROF. AVETISYAN !

Deployed link: https://artifactoriginprediction-jax7tow62sbtu4j8pmcarq.streamlit.app/#discover-the-originof-any-artifact 
## Contents
- [Overview](#overview)
- [Data](#data)
- [Methodology](#methodology)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Comparison](#model-comparison)
- [Final Model](#final-model)
- [Limitations](#limitations)
- [Future Work](#future-work)

## Overview

Information about an artifact's origin may be missing, uncertain or inconsistently recorded. This project investigates whether commonly available catalog metadata can be used to predict that origin.

The task is formulated as a supervised multiclass classification problem with approximately 48 target countries.

## Data

| Source | Collection method |
|:---|:---|
| Penn Museum | Web scraping |
| The Metropolitan Museum of Art | Web scraping |
| Wikimedia Commons | API |
| Cleveland Museum of Art | Open dataset |
| Art Institute of Chicago | Open dataset |
| National Gallery of Art | Open dataset |
| Museum of Modern Art (MoMA) | Open dataset |

## Methodology

```mermaid
flowchart LR
    A[Data collection] --> B[Data cleaning]
    B --> C[Exploratory analysis]
    C --> D[Feature engineering]
    D --> E[Model training]
    E --> F[Evaluation]
    F --> G[Deployment]
```

1. **Cleaning:** Removal of duplicates, standardization of country names and treatment of impossible values as missing.
2. **Parsing:** Conversion of dimensions to centimeters and dates to numerical years, with BCE represented as negative values.
3. **Class filtering:** Retention of countries with at least 150 dated and measured artifacts.
4. **Feature engineering:** Construction of area, aspect ratio, date range and missing-value indicators.
5. **Preprocessing:** Median imputation, min-max scaling, one-hot encoding and TF-IDF vectorization, fitted on the training set.
6. **Validation:** Stratified 70/15/15 split into training, validation and test sets.

## Exploratory Data Analysis

### Dataset Overview
The dataset is highly imbalanced, with approximately 85,000 artifacts from the United States. Most artifacts date from recent centuries, and length is missing for about 90% of records.

![Dataset overview](images/eda_1_univariate.png)

### Creation Date and Height by Country
Creation date distinguishes several countries, with Egyptian artifacts being considerably older than most. Height distributions generally show greater overlap.

![Creation year and height by country](images/eda_2_bivariate.png)

### Width and Height
Width and height are strongly positively related. The six largest classes overlap substantially, indicating that size alone is insufficient to determine origin.

![Width and height by country](images/eda_3_multivariate.png)

### Feature Correlations
The three year features are almost perfectly correlated, and area is strongly correlated with width and height. Earlier start years are associated with wider date ranges.

![Correlation heatmap](images/eda_4_correlation.png)

### Temporal Distribution
Most artifacts from the six largest countries were made after 1500. The United States shows a pronounced peak in the 1900s, while the United Kingdom peaks in the 1800s.

![Artifacts per century](images/eda_5_trends.png)

## Model Comparison

Seven classifiers were compared against a majority-class baseline. Macro F1 was used as the primary metric because of the class imbalance.

| Model | Accuracy | Macro F1 | ROC-AUC |
|:---|---:|---:|---:|
| **Neural Network (MLP)** | **0.625** | **0.367** | 0.898 |
| k-Nearest Neighbors | 0.596 | 0.357 | 0.725 |
| Decision Tree | 0.426 | 0.345 | 0.822 |
| Linear SVM | 0.409 | 0.285 | **0.905** |
| Logistic Regression | 0.281 | 0.274 | **0.905** |
| Random Forest | 0.298 | 0.266 | 0.900 |
| Complement Naive Bayes | 0.514 | 0.216 | 0.831 |
| Baseline | 0.387 | 0.012 | 0.500 |

*Results are reported on the validation set. Training sample sizes differed between models due to computational constraints.*

![Model comparison](images/model_comparison.png)

## Final Model

The Multilayer Perceptron was selected based on its validation Macro F1 and train-validation gap. On the held-out test set, it achieved a **Macro F1 of 0.356** and a **ROC-AUC of 0.903**.

### Learning Curve
At 40,000 training samples, the gap between training and validation Macro F1 is approximately 0.07. The relatively low training score suggests some underfitting, while the upward validation trend suggests that additional data could improve performance.

![Learning curve](images/learning_curve.png)

### Error Analysis
Among the 10 largest classes, recall is highest for the United States (86%), China (81%) and Japan (75%). Misclassification as the United States is a major source of error, affecting 44% of Mexican and 43% of German artifacts.

![Confusion matrix](images/confusion_matrix.png)

### Feature Importance
As the MLP does not provide native feature importance scores, the Random Forest was used as an auxiliary model for interpretation. Temporal features ranked highest, followed by other numerical attributes and culturally specific terms. These scores describe the Random Forest and may not reflect how the MLP makes its predictions.

![Feature importance](images/feature_importance.png)

## Limitations

- Severe class imbalance biases predictions towards well-represented countries.
- Culturally specific terms, such as *Asante*, may indirectly reveal the target.
- The model may partly learn institution-specific cataloging conventions.
- Modern national borders do not always correspond to historical origins.
- Automated parsing of free-text dates and dimensions can introduce errors.

## Future Work

- Expand data coverage for underrepresented countries.
- Evaluate generalization to a museum excluded from training.
- Incorporate image-based features.
- Explore gradient boosting and more extensive hyperparameter optimization.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Playwright, Matplotlib, Seaborn, Google Colab, Streamlit
