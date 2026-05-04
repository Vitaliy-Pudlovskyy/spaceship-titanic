import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import optuna

df = pd.read_csv('train.csv')
df[['deck', 'num', 'side']] = df['Cabin'].str.split('/', expand=True)
df[['Group', 'GroupNum']] = df['PassengerId'].str.split('_', expand=True)
df['Group'] = df['Group'].astype(int)
df['GroupNum'] = df['GroupNum'].astype(int)
df['GroupSize'] = df.groupby('Group')['Group'].transform('count')
df['IsAlone'] = (df['GroupSize'] == 1).astype(int)
spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
df['TotalSpend'] = df[spend_cols].sum(axis=1)
mask = df['CryoSleep'].isna()
df.loc[mask, 'CryoSleep'] = np.where(df.loc[mask, 'TotalSpend'] > 0, False, True)
spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
for col in spend_cols:
    df.loc[df['CryoSleep'] == True, col] = df.loc[df['CryoSleep'] == True, col].fillna(0)
df['Age']= df['Age'].fillna(df['Age'].median())
df['HomePlanet']= df['HomePlanet'].fillna(df['HomePlanet'].mode()[0])
df['Destination']= df['Destination'].fillna(df['Destination'].mode()[0])
df['VIP']= df['VIP'].fillna(df['VIP'].mode()[0])
df = df.drop('Name', axis=1)
df = df.drop('Cabin', axis=1)
df = df.drop('PassengerId', axis=1)
for col in spend_cols:
    # 1. Знайти медіану серед тих хто не спав
    median_value = df.loc[df['CryoSleep'] == False, col].median()

    # 2. Заповнити пропуски тільки в рядках де CryoSleep=False
    mask = (df['CryoSleep'] == False) & (df[col].isna())
    df.loc[mask, col] = median_value

df['side']= df['side'].fillna(df['side'].mode()[0])
df['num']= df['num'].fillna(df['num'].mode()[0])
df['deck']= df['deck'].fillna(df['deck'].mode()[0])
df = df.drop('num', axis=1)
df['CryoSleep'] = df['CryoSleep'].astype(int)
df['VIP'] = df['VIP'].astype(int)

homeplanet_mode = df['HomePlanet'].mode()[0]
destination_mode = df['Destination'].mode()[0]
vip_mode = df['VIP'].mode()[0]
age_median = df['Age'].median()
side_mode = df['side'].mode()[0]
deck_mode = df['deck'].mode()[0]




df = pd.get_dummies(df)

bool_cols = df.select_dtypes(exclude='number').columns
df[bool_cols] = df[bool_cols].astype(int)

X = df.drop('Transported', axis=1)
y = df['Transported']

print(X.dtypes.value_counts())
models = {
     'Logistic Regression': Pipeline([
         ('scaler', StandardScaler()),
         ('logreg', LogisticRegression(max_iter=1000))
     ]),
     'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    # 'Gradient Boosting': GradientBoostingClassifier(n_estimators=300, learning_rate=0.01,
    #                                                 max_depth=3, random_state=42),
    # 'XGBoost': XGBClassifier(n_estimators=322, learning_rate=0.007073508861132857,
    #                          max_depth=3, random_state=42, verbosity=0, reg_lambda =1.6650257494292422 ),
    'LightGBM': LGBMClassifier(n_estimators=150, learning_rate=0.01332021851166702,
                               num_leaves=8, random_state=42, verbose=-1, reg_lambda=3.366568078703007),
    # 'CatBoost': CatBoostClassifier(iterations=366, learning_rate=0.0056657553160895215,
    #                                depth=6, random_seed=42, verbose=False, l2_leaf_reg = 9.953475658778805),

}
results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    accuracy = scores.mean()
    results[name] = accuracy
    print(f"  {name:25s} accuracy: {accuracy:.4f}")

best_name = max(results, key=results.get)
print(f"\n  Найкраща модель: {best_name} → {results[best_name]:.4f}")


# ============================================================
# 8 — SUBMISSION З НАЙКРАЩОЮ МОДЕЛЛЮ
# ============================================================

# === SUBMISSION ===

test = pd.read_csv('test.csv')
test_ids = test['PassengerId']  # зберегли для фінального файлу

test[['deck', 'num', 'side']] = test['Cabin'].str.split('/', expand=True)

test[['Group', 'GroupNum']] = test['PassengerId'].str.split('_', expand=True)

test['GroupSize'] = test.groupby('Group')['Group'].transform('count')
test['IsAlone'] = (test['GroupSize'] == 1).astype(int)

test['TotalSpend'] = test[spend_cols].sum(axis=1)

# 5. Заповнити CryoSleep через TotalSpend
mask = test['CryoSleep'].isna()
test.loc[mask, 'CryoSleep'] = np.where(test.loc[mask, 'TotalSpend'] > 0, False, True)

# 6. Витрати = 0 якщо CryoSleep
for col in spend_cols:
    test.loc[test['CryoSleep'] == True, col] = test.loc[test['CryoSleep'] == True, col].fillna(0)

# 7. Заповнити решту пропусків
test['Age'] = test['Age'].fillna(age_median)  # використовуємо медіану TRAIN, не test!
test['HomePlanet'] = test['HomePlanet'].fillna(homeplanet_mode)
test['Destination']= test['Destination'].fillna(destination_mode)
test['VIP']= test['VIP'].fillna(vip_mode)

# 8. Витрати медіаною (для тих хто не спав)
for col in spend_cols:
    median_value = df.loc[df['CryoSleep'] == False, col].median()  #  медіана TRAIN
    mask = (test['CryoSleep'] == False) & (test[col].isna())
    test.loc[mask, col] = median_value

# 9. side, deck (мода train)
test['side']= test['side'].fillna(side_mode)
test['deck']= test['deck'].fillna(deck_mode)

# 10. Видалити Name, Cabin, PassengerId, num
test = test.drop('num', axis=1)
test = test.drop('Name', axis=1)
test = test.drop('Cabin', axis=1)
test = test.drop('PassengerId', axis=1)
test['CryoSleep'] = test['CryoSleep'].astype(int)
test['VIP'] = test['VIP'].astype(int)
test['Group'] = test['Group'].astype(int)
test['GroupNum'] = test['GroupNum'].astype(int)
# 12. get_dummies
test = pd.get_dummies(test)

# Беремо 3 найкращі моделі
lgb     = models['LightGBM']
logreg  = models['Logistic Regression']
rf      = models['Random Forest']


from sklearn.model_selection import train_test_split

# Розділяємо train ще раз
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Тренуємо моделі на train2
lgb.fit(X_tr, y_tr)
logreg.fit(X_tr, y_tr)
rf.fit(X_tr, y_tr)

# Отримуємо proba на val (одноразово!)
val_lgb = lgb.predict_proba(X_val)[:, 1]
val_logreg = logreg.predict_proba(X_val)[:, 1]
val_rf = rf.predict_proba(X_val)[:, 1]


def objective(trial):
    # 3 ваги які сумарно дають 1
    w1 = trial.suggest_float('w1', 0, 1)
    w2 = trial.suggest_float('w2', 0, 1)
    w3 = trial.suggest_float('w3', 0, 1)

    # Нормалізуємо щоб сума = 1
    total = w1 + w2 + w3
    w1, w2, w3 = w1 / total, w2 / total, w3 / total

    # Зважене передбачення
    proba = w1 * val_lgb + w2 * val_logreg + w3 * val_rf
    preds = proba > 0.5

    # Accuracy на val
    return (preds == y_val).mean()


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)

print(f"Найкращі ваги: {study.best_params}")
print(f"Точність на val: {study.best_value:.4f}")


# Ваги з Optuna
w1 = study.best_params['w1']
w2 = study.best_params['w2']
w3 = study.best_params['w3']
total = w1 + w2 + w3
w1, w2, w3 = w1/total, w2/total, w3/total

# Тренуємо на повному train
lgb.fit(X, y)
logreg.fit(X, y)
rf.fit(X, y)

# Передбачаємо ймовірності на test
# proba повертає 2 стовпці: [proba_False, proba_True]
# нам треба тільки True - беремо [:, 1]
proba_lgb    = lgb.predict_proba(test)[:, 1]
proba_logreg = logreg.predict_proba(test)[:, 1]
proba_rf     = rf.predict_proba(test)[:, 1]

# Ансамбль з рівними вагами
final_proba = w1 * proba_lgb + w2 * proba_logreg + w3 * proba_rf

# Перетворюємо ймовірності в True/False (поріг 0.5)
final_preds = final_proba > 0.5

# Submission
submission = pd.DataFrame({'PassengerId': test_ids, 'Transported': final_preds})
submission.to_csv('submission_advanced.csv', index=False)
print(f"Ансамбль готовий: {submission.shape}")



