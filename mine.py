import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


data = pd.read_csv('passenger_traffic.csv')

data = data.drop(columns=["year_month","load_factor_pct"])

data = pd.get_dummies(data,columns=["region"],dtype=int)
# print(data.head())

cols_to_scale = [
    "year","month","ask_billions"
]
x = data.drop(columns=["rpk_billions"])
y = data["rpk_billions"]

x_train , x_test = x.iloc[:int(len(x)*0.8)], x.iloc[int(len(x)*0.8):].copy()
y_train , y_test = y.iloc[:int(len(y)*0.8)], y.iloc[int(len(y)*0.8):]

scaler = StandardScaler()
x_train[cols_to_scale] = scaler.fit_transform(x_train[cols_to_scale])
x_test[cols_to_scale] = scaler.transform(x_test[cols_to_scale])

# C = [0.1, 1, 10, 100, 150, 200]
# gammas = [0.001, 0.01, 0.05, 0.1, 0.5, 1]
# epsilons = [0.01, 0.05, 0.1, 0.2, 0.5, 1]
best_r2 = -float("inf")
best_mae = float("inf")
best_rmse = float("inf")
best_c = None
best_gamma = None

model = SVR(C=150, gamma=0.01, epsilon=0.1)

model.fit(x_train, y_train)

predictions = model.predict(x_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

r2 = r2_score(y_test, predictions)
    
    # print(f"C = 150")
    # print(f"Gamma = 0.01")
    # print(f"Epsilon = {c}")
    # print("MAE:", mae)
    # print("RMSE:", rmse)
    # print("R² Score:", r2)
    # print("------------------")

# if r2 > best_r2:
#         best_r2 = r2
#         best_mae = mae
#         best_rmse = rmse
#         best_c = 150
#         best_gamma = 0.01
#         best_epsilon = c

# print(f"Best C: 150")
# print(f"Best Gamma: 0.01")
# print(f"Best Epsilon: {best_epsilon}")
# print(f"Best R²: {best_r2}")
# print(f"Best MAE: {best_mae}")
# print(f"Best RMSE: {best_rmse}")
# print(f"Test Results: {test_results* 100:.2f}%")

joblib.dump(model, "svm_model.pkl")

joblib.dump(scaler, "scaler.pkl")

joblib.dump(cols_to_scale, "cols_to_scale.pkl")

joblib.dump(x_train.columns.tolist(), "feature_columns.pkl")