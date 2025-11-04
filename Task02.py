import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt
import pickle

input_file = 'data_regr_2.txt'
data = np.loadtxt(input_file, delimiter=',')

X, y = data[:, :-1], data[:, -1]

num_training = int(0.8 * len(X))
num_test = len(X) - num_training

X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_test_pred = regressor.predict(X_test)

plt.scatter(X_test, y_test, color='green', label='Тестові дані')
plt.plot(X_test, y_test_pred, color='black', linewidth=3, label='Лінія регресії')
plt.title('Лінійна регресія (варіант 2)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()

print("=== Результати моделі лінійної регресії ===")
print("Середня абсолютна похибка (MAE):", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Середньоквадратична похибка (MSE):", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("Медіанна абсолютна похибка:", round(sm.median_absolute_error(y_test, y_test_pred), 2))
print("Пояснена дисперсія:", round(sm.explained_variance_score(y_test, y_test_pred), 2))
print("Коефіцієнт детермінації (R2):", round(sm.r2_score(y_test, y_test_pred), 2))

output_model_file = 'model_var2.pkl'
with open(output_model_file, 'wb') as f:
    pickle.dump(regressor, f)

with open(output_model_file, 'rb') as f:
    loaded_model = pickle.load(f)

y_test_pred_new = loaded_model.predict(X_test)

print("\nПеревірка після завантаження моделі:")
print("Середня абсолютна похибка:", round(sm.mean_absolute_error(y_test, y_test_pred_new), 2))
