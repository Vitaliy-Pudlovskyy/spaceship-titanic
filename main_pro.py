import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import optuna

# 1. ЗАВАНТАЖЕННЯ
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
target = train['Transported']
test_ids = test['PassengerId']
train.drop('Transported', axis=1, inplace=True)

# Об'єднуємо для однакової обробки
df = pd.concat([train, test], axis=0).reset_index(drop=True)


def preprocess(df):
    # 1. РОБОТА З КАБІНОЮ
    df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)
    df['Num'] = df['Num'].astype(float)  # Номер каюти як число може бути корисним (порядок кают)

    # 2. РОБОТА З ІМЕНАМИ ТА РОДИНАМИ
    # Витягуємо прізвище
    df['LastName'] = df['Name'].str.split().str[-1]

    # Групи з PassengerId
    df['GroupId'] = df['PassengerId'].apply(lambda x: x.split('_')[0])

    # Скільки людей у цій групі (GroupId)
    df['GroupSize'] = df.groupby('GroupId')['GroupId'].transform('count')

    # Скільки людей з таким самим прізвищем летить на кораблі
    df['FamilySize'] = df.groupby('LastName')['LastName'].transform('count')
    df['FamilySize'] = df['FamilySize'].fillna(1)  # Якщо немає імені

    # 3. ВИТРАТИ (ГЛИБОКИЙ АНАЛІЗ)
    spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df[spend_cols] = df[spend_cols].fillna(0)
    df['TotalSpend'] = df[spend_cols].sum(axis=1)

    # Чи витрачав пасажир гроші взагалі? (Binary features)
    df['HasSpent'] = (df['TotalSpend'] > 0).astype(int)

    # Логічне заповнення CryoSleep
    mask = df['CryoSleep'].isna()
    df.loc[mask, 'CryoSleep'] = df.loc[mask, 'TotalSpend'] == 0
    df['CryoSleep'] = df['CryoSleep'].astype(int)

    # 4. РОЗУМНЕ ЗАПОВНЕННЯ (Групи та Сім'ї)
    # Пріоритет: спочатку заповнюємо по GroupId, потім по LastName
    for col in ['HomePlanet', 'Destination', 'Deck', 'Side']:
        # По групі
        df[col] = df.groupby('GroupId')[col].transform(lambda x: x.ffill().bfill())
        # По прізвищу (якщо група не допомогла)
        df[col] = df.groupby('LastName')[col].transform(lambda x: x.ffill().bfill())
        # Залишки - модою
        df[col] = df[col].fillna(df[col].mode()[0])

    # 5. ВІК ТА ТИП ПАСАЖИРА
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['IsChild'] = (df['Age'] < 13).astype(int)
    df['IsElderly'] = (df['Age'] > 60).astype(int)  # Люди похилого віку теж можуть мати інший пріоритет

    # 6. VIP
    df['VIP'] = df['VIP'].fillna(df['VIP'].mode()[0]).astype(int)

    # ВИДАЛЯЄМО СЛУЖБОВІ КОЛОНКИ
    # Залишаємо Num як число, бо воно може корелювати з розташуванням на палубі
    cols_to_drop = ['PassengerId', 'Cabin', 'Name', 'LastName', 'GroupId']
    df.drop(cols_to_drop, axis=1, inplace=True)

    # 7. ENCODING
    df = pd.get_dummies(df, columns=['HomePlanet', 'Destination', 'Deck', 'Side'])

    # Перетворення bool на int для LightGBM
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(int)

    return df

df_processed = preprocess(df)

# Розділяємо назад
X = df_processed[:len(train)].copy()
X_test = df_processed[len(train):].copy()

# 3. МОДЕЛІ З ТЮНІНГОМ (Близько до оптимальних для цього завдання)
models = {
    'lgb': LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=31, random_state=42, verbose=-1),
    'xgb': XGBClassifier(n_estimators=500, learning_rate=0.01, max_depth=5, random_state=42),
    'cat': CatBoostClassifier(iterations=500, learning_rate=0.01, depth=6, random_seed=42, verbose=False),
    'rf': RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
}

# 4. OPTUNA ДЛЯ ВАГ АНСАМБЛЮ (Через Cross-Validation)
print("Починаємо пошук ваг ансамблю...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Словник для зберігання OOF передбачень
oof_preds = {name: np.zeros(len(X)) for name in models.keys()}

for name, model in models.items():
    print(f"Тренуємо {name} для OOF...")
    for train_idx, val_idx in skf.split(X, target):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = target.iloc[train_idx], target.iloc[val_idx]

        model.fit(X_tr, y_tr)
        oof_preds[name][val_idx] = model.predict_proba(X_val)[:, 1]


def objective(trial):
    w1 = trial.suggest_float('w1', 0, 1)
    w2 = trial.suggest_float('w2', 0, 1)
    w3 = trial.suggest_float('w3', 0, 1)
    w4 = trial.suggest_float('w4', 0, 1)

    total = w1 + w2 + w3 + w4
    final_oof = (w1 * oof_preds['lgb'] + w2 * oof_preds['xgb'] + w3 * oof_preds['cat'] + w4 * oof_preds['rf']) / total
    preds = final_oof > 0.5
    return (preds == target).mean()


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

# 5. ФІНАЛЬНИЙ ПРОГНОЗ
print(f"Найкраща точність ансамблю: {study.best_value:.4f}")
weights = study.best_params
total_w = sum(weights.values())

final_test_proba = np.zeros(len(X_test))
for name, model in models.items():
    model.fit(X, target)  # Вчимо на всіх даних
    weight = weights[f'w{list(models.keys()).index(name) + 1}']
    final_test_proba += (weight / total_w) * model.predict_proba(X_test)[:, 1]

final_preds = final_test_proba > 0.5

# 6. ЗБЕРЕЖЕННЯ
submission = pd.DataFrame({'PassengerId': test_ids, 'Transported': final_preds})
submission.to_csv('submission_pro.csv', index=False)
print("Файл 'submission_pro.csv' готовий!")