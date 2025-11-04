import matplotlib.pyplot as plt
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=0
)

regression = linear_model.LinearRegression()
regression.fit(X_train, y_train)

y_pred = regression.predict(X_test)

print("=== Linear regressor performance ===")
print("Коефіцієнти моделі:", regression.coef_)
print("Зсув (intercept):", round(regression.intercept_, 2))
print("R2 score =", round(r2_score(y_test, y_pred), 4))
print("Mean absolute error =", round(mean_absolute_error(y_test, y_pred), 2))
print("Mean squared error =", round(mean_squared_error(y_test, y_pred), 2))

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(y_test, y_pred, edgecolors=(0, 0, 0), color='skyblue', label="Прогнози")
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=3, label="Ідеальна лінія")

ax.set_xlabel('Реальні значення')
ax.set_ylabel('Передбачені значення')
ax.set_title('Регресія багатьох змінних (Diabetes dataset)', fontsize=13)
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()
