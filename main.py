import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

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


X = df.drop('Transported', axis=1)
y = df['Transported']


models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                    max_depth=4, random_state=42),
    'XGBoost':           XGBClassifier(n_estimators=100, learning_rate=0.05,
                                      max_depth=4, random_state=42, verbosity=0),
    'LightGBM':          LGBMClassifier(n_estimators=100, learning_rate=0.05,
                                       num_leaves=31, random_state=42, verbose=-1),
    'CatBoost':          CatBoostClassifier(iterations=100, learning_rate=0.05,
                                           depth=4, random_seed=42, verbose=False),
}
print("=" * 45)
print("  ПОРІВНЯННЯ МОДЕЛЕЙ (5-fold CV)")
print("=" * 45)

results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    accuracy = scores.mean()
    results[name] = accuracy
    print(f"  {name:25s} accuracy: {accuracy:.4f}")

best_name = max(results, key=results.get)
print(f"\n  Найкраща модель: {best_name} → {results[best_name]:.4f}")
print("=" * 45)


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

# 13. Натренувати найкращу модель і передбачити
best_model = models[best_name]
best_model.fit(X, y)
preds = best_model.predict(test)

# 14. Зберегти submission
submission = pd.DataFrame({'PassengerId': test_ids, 'Transported': preds})
submission.to_csv('submission.csv', index=False)
print(f"Submission готовий: {submission.shape}")




