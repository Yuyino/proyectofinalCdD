import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt                      # Paso 18 y 21 (gráficas)
from statsmodels.stats.stattools import durbin_watson   # Paso 19
from statsmodels.stats.diagnostic import het_breuschpagan # Paso 20
import scipy.stats as stats                         # Paso 21 (QQ-plot)

# Cargar datos
df = pd.read_csv(r"C:\avanceproj_CdD\airbnb_limpio.csv")

# Separar variables
X = df[["accommodates", "bedrooms"]]
y = df["price_usd"]

df = pd.read_csv(r"C:\avanceproj_CdD\airbnb_limpio.csv")

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(subset=["accommodates","bedrooms","price_usd"])

X = df[["accommodates", "bedrooms"]]
y = df["price_usd"]

print("\n*** Ecuación del modelo ***")


X_const = sm.add_constant(X)

modelo = sm.OLS(y, X_const).fit()

a = modelo.params["const"]
b1 = modelo.params["accommodates"]
b2 = modelo.params["bedrooms"]

# Paso 8 Ecuación final
print(f"\nY = {a:.2f} + {b1:.2f}*X1 + {b2:.2f}*X2")

# Paso 9 Predicciones con la ecuación
print("\n*** ETAPA O FASE 4 Predecir")

predicciones = modelo.predict(X_const)
print("\nPredicciones:", predicciones.values)

print("\n*** ETAPA O FASE 5 Evaluar")

# Paso 11 Residuales
residuales = y - predicciones
print("\nPaso 11 Residuales:", residuales.values)

# Paso 12 Desviación estándar de los residuales
print("\nPaso 12 Desviación estándar residuales ejemplo1:", residuales.std())

# Paso 13 Correlación de Pearson
print("\nCorrelación de Pearson ejemplo1:")
print(df[["accommodates", "bedrooms", "price_usd"]].corr())

# Paso 14 R²
print("\nR²:", modelo.rsquared)

# Paso 15 RMSE
rmse = np.sqrt(mean_squared_error(y, predicciones))
print("RMSE ejemplo1:", rmse)

# Pasos 16 y 17 Coeficientes, P>|t|, F-statistic, R² ajustado
print("\n")
print(modelo.summary())

print("\n*** ETAPA O FASE 7 Predicción con nuevos valores X1 y X2 ***")

# Crear ejemplos de valores X1 y X2 para predicción
print("\nEjemplos de predicción con nuevos valores:")
print("-" * 60)

def predecir(accommodates, bedrooms):
    nuevo = pd.DataFrame([[1, accommodates, bedrooms]], columns=X_const.columns)
    return modelo.predict(nuevo).iloc[0]

print(predecir(2,1))
print(predecir(4,2))
print(predecir(6,3))

print("-" * 60)


print("\n*** ETAPA O FASE 6 Diagnosticar")

# Paso 19 Durbin-Watson (independencia de residuos)
dw = durbin_watson(residuales)
print("\nPaso 19 - Durbin-Watson:", dw)

if dw >= 1.5 and dw <= 2.5:
    print("Los residuos son independientes, el supuesto se cumple")
else:
    print("Los residuos no son independientes, el supuesto falla")

# Paso 20 Breusch-Pagan (homocedasticidad)
bp_test = het_breuschpagan(residuales, X_const)
print("\nPaso 20 - P-value Breusch-Pagan:", bp_test[1])

if bp_test[1] > 0.05:
    print("Hay homocedasticidad, el supuesto se cumple")
else:
    print("Hay heterocedasticidad, el supuesto falla")

# Dashboard de gráficos diagnósticos
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Dashboard de Diagnósticos del Modelo', fontsize=16, fontweight='bold')

# Paso 18 - Residuales vs Predichos (subplot [0,0])
axes[0, 0].scatter(predicciones, residuales, color='steelblue')
axes[0, 0].axhline(y=0, color='red', linestyle='--')
axes[0, 0].set_xlabel('Valores predichos')
axes[0, 0].set_ylabel('Residuales')
axes[0, 0].set_title('Paso 18 - Residuos vs Predichos')
axes[0, 0].grid(True, alpha=0.3)

# Paso 21 - QQ-plot normalidad de residuos (subplot [0,1])
stats.probplot(residuales, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title("Paso 21 - QQ-plot de residuos")
axes[0, 1].grid(True, alpha=0.3)

# Subplot [1,0] - Histograma de residuales para visualizar distribución
axes[1, 0].hist(residuales, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Residuales')
axes[1, 0].set_ylabel('Frecuencia')
axes[1, 0].set_title('Distribución de Residuales')
axes[1, 0].grid(True, alpha=0.3)

# Subplot [1,1] - Valores predichos vs valores reales
axes[1, 1].scatter(y, predicciones, color='steelblue', alpha=0.6)
axes[1, 1].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Predicción perfecta')
axes[1, 1].set_xlabel('Valores reales (Y)')
axes[1, 1].set_ylabel('Valores predichos')
axes[1, 1].set_title('Valores Predichos vs Reales')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()