import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Загрузка датасета
df = pd.read_csv("titanic.csv")

# 2. Выбор признаков и целевой переменной
features = ["Pclass", "Sex", "Age", "SibSp", "Parch"]

X = df[features].copy()
y = df["Fare"]

# 3. Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 4. Заполнение пропусков возраста медианой
age_median = X_train["Age"].median()

X_train["Age"] = X_train["Age"].fillna(age_median)
X_test["Age"] = X_test["Age"].fillna(age_median)

# 5. Кодирование категориального признака Sex
X_train = pd.get_dummies(
    X_train, columns=["Sex"], dtype=int
)

X_test = pd.get_dummies(
    X_test, columns=["Sex"], dtype=int
)

X_test = X_test.reindex(
    columns=X_train.columns, fill_value=0
)

# 6. Обучение модели
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Оценка качества модели
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Размер датасета: {len(df)}")
print(f"Обучающая выборка: {len(X_train)}")
print(f"Тестовая выборка: {len(X_test)}")
print(f"Медианный возраст: {age_median}")
print(f"MAE: {mae:.2f}")
print(f"R2: {r2:.4f}")

# 8. Сохранение модели
with open("model.pkl", "wb") as file:
    pickle.dump({
        "model": model,
        "features": X_train.columns.tolist(),
        "age_median": float(age_median)
    }, file)

print("Модель успешно сохранена в model.pkl")