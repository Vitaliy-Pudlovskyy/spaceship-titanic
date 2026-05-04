# 🚀 Spaceship Titanic — Classification

Predicting which passengers were transported to another dimension on the Spaceship Titanic, using the [Kaggle Spaceship Titanic competition](https://www.kaggle.com/competitions/spaceship-titanic).

A learning project focused on EDA, domain-knowledge imputation, feature engineering, hyperparameter tuning with Optuna, and ensemble methods.

> Built with guidance from Claude AI as a learning tool — most code written independently, with the final advanced version (`main_pro.py`) developed with assistance from Gemini AI.

## 📊 Dataset

- **Source:** Kaggle — Spaceship Titanic
- **Train:** 8693 passengers, 13 features
- **Test:** 4277 passengers
- **Target:** `Transported` (True/False) — was the passenger transported to another dimension

> Data files are not included. Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/spaceship-titanic/data) and place them in the project root.

## 🎯 Results

| Version | Approach | Kaggle Score |
|---------|----------|-------------|
| v1 — Baseline | 6 models comparison, best selected automatically | 0.79284 |
| v2 — Advanced | Pipeline (StandardScaler + LogReg) + 3-model ensemble + Optuna for weights | 0.80079 |
| **v3 — Pro** | OOF predictions + 4-model ensemble + advanced feature engineering | **0.80430** |

## 📁 Structure

```
spaceship-titanic/
├── main.py                  # baseline: 6 models comparison
├── main_advanced.py         # ensemble: LightGBM + LogReg + RF
├── main_pro.py              # advanced: OOF + 4-model ensemble
├── submission.csv           # baseline predictions
├── submission_advanced.csv  # ensemble predictions
├── submission_pro.csv       # best predictions
├── requirements.txt
├── README.md
└── README_UA.md
```

## 🔍 EDA — Key Findings

The most important patterns discovered before modeling:

| Feature | Insight |
|---------|---------|
| **CryoSleep** | True → 82% transported, False → 33% (50% spread — strongest signal) |
| **HomePlanet** | Europa 66%, Mars 52%, Earth 42% |
| **GroupSize** | Solo passengers: 45%, in groups of 3-6: 60-65% |
| **Age** | Children (<13): 63% transported, adults: 48% |
| **VIP** | False: 51%, True: 38% |
| **TotalSpend** | Correlation with Transported: -0.20 |

**Critical insight:** Passengers in CryoSleep have all spending = 0. This was used for both imputing missing CryoSleep values and filling missing spending values.

## 🔧 Pipeline (main_pro.py)

**1. Train + Test Concat**
Both datasets are merged before processing — ensures identical feature columns and statistics.

**2. Feature Engineering**

| Feature | Description |
|---------|-------------|
| `Deck`, `Num`, `Side` | Parsed from `Cabin` (e.g., `G/318/P`) |
| `GroupId`, `GroupSize` | Parsed from `PassengerId` |
| `LastName`, `FamilySize` | Extracted from `Name` to find relatives |
| `TotalSpend` | Sum of all 5 spending columns |
| `HasSpent` | Binary — did the passenger spend anything |
| `IsChild` | Age < 13 |
| `IsElderly` | Age > 60 |

**3. Smart Imputation (3 levels)**

For categorical columns (`HomePlanet`, `Destination`, `Deck`, `Side`):
```python
df[col] = df.groupby('GroupId')[col].transform(lambda x: x.ffill().bfill())   # group first
df[col] = df.groupby('LastName')[col].transform(lambda x: x.ffill().bfill())  # then family
df[col] = df[col].fillna(df[col].mode()[0])                                   # finally — mode
```

The logic: passengers in the same group/family usually share the same planet, destination, etc. This gives much more accurate imputation than global mode.

**CryoSleep imputation:** if total spending > 0, the passenger was awake. Otherwise — assumed to be in CryoSleep.

**4. Models (4-model ensemble)**

```python
LightGBM   (n=500, lr=0.01, leaves=31)
XGBoost    (n=500, lr=0.01, depth=5)
CatBoost   (iter=500, lr=0.01, depth=6)
RandomForest (n=300, depth=10)
```

**5. OOF Predictions (Out-of-Fold)**

Instead of `train_test_split`, predictions are generated for the entire training set using 5-fold cross-validation. Each row gets a prediction from a model that didn't see it during training. This gives stable weight optimization without overfitting on a single validation split.

**6. Optuna for Weights**

Optuna searches for optimal blending weights using OOF predictions:
```
Final = (w1 × LightGBM + w2 × XGBoost + w3 × CatBoost + w4 × RF) / total
```

## ⚙️ How to Run

```bash
pip install -r requirements.txt

# Baseline — 6 models comparison
python main.py

# Advanced — 3-model ensemble with Optuna weights
python main_advanced.py

# Pro — OOF + 4-model ensemble (best result)
python main_pro.py
```

## 🛠 Tech Stack

- **pandas, numpy** — data processing
- **scikit-learn** — Pipeline, StandardScaler, StratifiedKFold, RandomForest, LogisticRegression
- **XGBoost / LightGBM / CatBoost** — gradient boosting
- **Optuna** — hyperparameter and weight optimization

## 💡 Key Findings

**Domain knowledge beats statistics.** Filling spending columns with median works, but using the rule "if CryoSleep then spending = 0" gives much cleaner data.

**Smart imputation by groups + families.** Passengers traveling together share home planets, decks, and destinations. Three-level fallback (group → family → mode) outperforms simple mode imputation.

**OOF predictions are more stable than single train/val split.** A single 80/20 split can give misleading optimal weights. OOF uses every row as validation exactly once — much more reliable for weight tuning.

**More models in ensemble can help when they're diverse.** Combining LightGBM (boosting), XGBoost (boosting), CatBoost (boosting), and Random Forest (bagging) gave the best result — different algorithms make different mistakes.
