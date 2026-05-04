# 🚀 Spaceship Titanic — Класифікація

Передбачення яких пасажирів телепортувало в іншу димензію на космічному кораблі Titanic, на основі [Kaggle конкурсу Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic).

Навчальний проект з фокусом на EDA, заповнення пропусків з доменним знанням, feature engineering, тюнінг гіперпараметрів через Optuna і ансамблювання моделей.

> Розроблено з використанням Claude AI як навчального інструмента — більшість коду написано самостійно, фінальна версія (`main_pro.py`) розроблена з допомогою Gemini AI.

## 📊 Дані

- **Джерело:** Kaggle — Spaceship Titanic
- **Train:** 8693 пасажирів, 13 ознак
- **Test:** 4277 пасажирів
- **Ціль:** `Transported` (True/False) — чи був пасажир телепортований в іншу димензію

> Файли даних не включені. Завантаж `train.csv` і `test.csv` з [Kaggle](https://www.kaggle.com/competitions/spaceship-titanic/data) і поклади в корінь проекту.

## 🎯 Результати

| Версія | Підхід | Kaggle Score |
|--------|--------|-------------|
| v1 — Baseline | Порівняння 6 моделей, найкраща вибирається автоматично | 0.79284 |
| v2 — Advanced | Pipeline (StandardScaler + LogReg) + ансамбль 3 моделей + Optuna для ваг | 0.80079 |
| **v3 — Pro** | OOF передбачення + ансамбль 4 моделей + покращений feature engineering | **0.80430** |

## 📁 Структура

```
spaceship-titanic/
├── main.py                  # базовий: порівняння 6 моделей
├── main_advanced.py         # ансамбль: LightGBM + LogReg + RF
├── main_pro.py              # розширений: OOF + ансамбль 4 моделей
├── submission.csv           # базові передбачення
├── submission_advanced.csv  # ансамбль передбачення
├── submission_pro.csv       # найкращі передбачення
├── requirements.txt
├── README.md
└── README_UA.md
```

## 🔍 EDA — Головні Інсайти

Найважливіші патерни знайдені до моделювання:

| Ознака | Інсайт |
|--------|--------|
| **CryoSleep** | True → 82% телепортовано, False → 33% (різниця 50% — найсильніший сигнал) |
| **HomePlanet** | Europa 66%, Mars 52%, Earth 42% |
| **GroupSize** | Самотні: 45%, в групах 3-6: 60-65% |
| **Age** | Діти (<13): 63% телепортовано, дорослі: 48% |
| **VIP** | False: 51%, True: 38% |
| **TotalSpend** | Кореляція з Transported: -0.20 |

**Критичний інсайт:** Пасажири в кріосні мають всі витрати = 0. Це використано і для заповнення пропусків CryoSleep, і для заповнення витрат.

## 🔧 Pipeline (main_pro.py)

**1. Об'єднання Train + Test**
Обидва датасети об'єднуються перед обробкою — гарантує однакові колонки і статистики.

**2. Feature Engineering**

| Ознака | Опис |
|--------|------|
| `Deck`, `Num`, `Side` | Розпарсено з `Cabin` (наприклад `G/318/P`) |
| `GroupId`, `GroupSize` | Розпарсено з `PassengerId` |
| `LastName`, `FamilySize` | Витягнуто з `Name` для пошуку родичів |
| `TotalSpend` | Сума всіх 5 колонок витрат |
| `HasSpent` | Бінарна — чи витрачав пасажир щось |
| `IsChild` | Age < 13 |
| `IsElderly` | Age > 60 |

**3. Розумне Заповнення (3 рівні)**

Для категоріальних колонок (`HomePlanet`, `Destination`, `Deck`, `Side`):
```python
df[col] = df.groupby('GroupId')[col].transform(lambda x: x.ffill().bfill())   # спочатку група
df[col] = df.groupby('LastName')[col].transform(lambda x: x.ffill().bfill())  # потім сім'я
df[col] = df[col].fillna(df[col].mode()[0])                                   # нарешті — мода
```

Логіка: пасажири в одній групі/родині зазвичай мають одну й ту ж планету, призначення тощо. Це дає набагато точніше заповнення ніж глобальна мода.

**Заповнення CryoSleep:** якщо TotalSpend > 0 — пасажир не спав. Інакше — припускаємо що в кріосні.

**4. Моделі (ансамбль 4 моделей)**

```python
LightGBM   (n=500, lr=0.01, leaves=31)
XGBoost    (n=500, lr=0.01, depth=5)
CatBoost   (iter=500, lr=0.01, depth=6)
RandomForest (n=300, depth=10)
```

**5. OOF Передбачення (Out-of-Fold)**

Замість `train_test_split`, передбачення генеруються для всього тренувального набору через 5-fold крос-валідацію. Кожен рядок отримує передбачення від моделі яка його не бачила під час навчання. Це дає стабільну оптимізацію ваг без перенавчання на окремий val розбиття.

**6. Optuna для Ваг**

Optuna шукає оптимальні ваги для blending використовуючи OOF передбачення:
```
Фінал = (w1 × LightGBM + w2 × XGBoost + w3 × CatBoost + w4 × RF) / total
```

## ⚙️ Запуск

```bash
pip install -r requirements.txt

# Базовий — порівняння 6 моделей
python main.py

# Розширений — ансамбль 3 моделей з Optuna
python main_advanced.py

# Pro — OOF + ансамбль 4 моделей (найкращий результат)
python main_pro.py
```

## 🛠 Технології

- **pandas, numpy** — обробка даних
- **scikit-learn** — Pipeline, StandardScaler, StratifiedKFold, RandomForest, LogisticRegression
- **XGBoost / LightGBM / CatBoost** — градієнтний бустинг
- **Optuna** — оптимізація гіперпараметрів і ваг

## 💡 Головні Висновки

**Доменне знання важливіше за статистику.** Заповнення витрат медіаною працює, але правило "якщо CryoSleep то витрати = 0" дає набагато чистіші дані.

**Розумне заповнення по групах і сім'ях.** Пасажири що подорожують разом мають одну планету, палубу і призначення. Три рівні fallback (група → сім'я → мода) перевершує просте заповнення модою.

**OOF передбачення стабільніші за один train/val split.** Один 80/20 split може дати оманливі оптимальні ваги. OOF використовує кожен рядок як val рівно один раз — набагато надійніше для тюнінгу ваг.

**Більше моделей в ансамблі допомагає коли вони різноманітні.** Комбінація LightGBM (boosting), XGBoost (boosting), CatBoost (boosting) і Random Forest (bagging) дала найкращий результат — різні алгоритми роблять різні помилки.
