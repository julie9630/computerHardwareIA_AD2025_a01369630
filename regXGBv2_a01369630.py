import xgboost as xgb
import numpy as np
import pandas as pd
from tkinter import filedialog
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Subir el archivo .data
file_path = filedialog.askopenfilename(
    title="Seleccionar archivo machine.data",
    filetypes=[("Data files", "*.data"), ("All files", "*.*")])

# Cargar el archivo a un dataset
df = pd.read_csv(file_path, names=['VendorName', 'ModelName', 'MYCT', 'MMIN', 'MMAX', 'CACH', 'CHMIN', 'CHMAX', 'PRP', 'ERP'])

# Procesar el data (droppear las columnas que no voy a usar)
df.drop(['VendorName', 'ModelName', 'ERP', 'MYCT', 'MMIN', 'CHMIN', 'CHMAX' ], axis=1, inplace=True)
df.dropna(inplace=True)

# Normalizar las columnas que voy a usar
mean_6000 = df['MMAX'].mean()
std_6000 = df['MMAX'].std()
df['MMAX_normalized'] = (df['MMAX'] - mean_6000) / std_6000

mean_256_1 = df['CACH'].mean()
std_256_1 = df['CACH'].std()
df['CACH_normalized'] = (df['CACH'] - mean_256_1) / std_256_1

mean_198 = df['PRP'].mean()
std_198 = df['PRP'].std()
df['PRP_normalized'] = (df['PRP'] - mean_198) / std_198

# Mezclar el DataFrame aleatoriamente
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Calcular tamaños para cada dataset
total_size = len(df)
train_size = int(0.6 * total_size)  # 60%
val_size = int(0.2 * total_size)    # 20%
test_size = total_size - train_size - val_size  # 20%

# Dividir usando slicing
df_train = df[:train_size].copy()
df_val = df[train_size:train_size + val_size].copy()
df_test = df[train_size + val_size:].copy()

# Preparar datos para XGBoost usando DataFrames con nombres explícitos
X_train_df = pd.DataFrame({
    'MMAX_norm': df_train['MMAX_normalized'].values,
    'CACH_norm': df_train['CACH_normalized'].values
})

X_val_df = pd.DataFrame({
    'MMAX_norm': df_val['MMAX_normalized'].values,
    'CACH_norm': df_val['CACH_normalized'].values
})

X_test_df = pd.DataFrame({
    'MMAX_norm': df_test['MMAX_normalized'].values,
    'CACH_norm': df_test['CACH_normalized'].values
})

y_train = df_train['PRP_normalized'].values
y_val = df_val['PRP_normalized'].values
y_test = df_test['PRP_normalized'].values

# Crear matrices DMatrix con nombres de características 
dtrain = xgb.DMatrix(X_train_df, label=y_train, feature_names=X_train_df.columns.tolist())
dval = xgb.DMatrix(X_val_df, label=y_val, feature_names=X_val_df.columns.tolist())
dtest = xgb.DMatrix(X_test_df, label=y_test, feature_names=X_test_df.columns.tolist())

# Configurar parámetros del modelo
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'eta': 0.1,
    'max_depth': 6,
    'seed': 42  # Para reproducibilidad
}

num_boost_round = 1000

print("XGBoost parameters and number of boosting rounds have been set.")
print("Parameters:", params)
print("Number of boosting rounds:", num_boost_round)

# Entrenar el modelo
evals = [(dtrain, 'train'), (dval, 'validation')]

model = xgb.train(
    params,
    dtrain,
    num_boost_round=num_boost_round,
    evals=evals,
    early_stopping_rounds=50,
    verbose_eval=100  # Mostrar cada 100 iteraciones para menos output
)

# Hacer predicciones en el dataset de test
y_pred_test = model.predict(dtest)

# Calcular el MSE y R²
mse_test = mean_squared_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)

# Imprimir los resultados
print(f"\nTest Set MSE: {mse_test:.6f}")
print(f"Test Set R-squared: {r2_test:.6f}")

# Análisis de Importancia de Características
print("\n" + "="*50)
print("ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS")
print("="*50)

# 1. Importancia por frecuencia de uso (weight)
print("\n1. Importancia por Frecuencia de Uso (weight):")
print("   - Cuántas veces se usó cada variable para dividir nodos")
feature_importances_weight = model.get_score(importance_type='weight')
for feature, importance in feature_importances_weight.items():
    print(f"   {feature}: {importance} divisiones")

# 2. Importancia por ganancia promedio (gain)
print("\n2. Importancia por Ganancia Promedio (gain):")
print("   - Contribución promedio a la reducción de la función de pérdida")
feature_importances_gain = model.get_score(importance_type='gain')
for feature, importance in feature_importances_gain.items():
    print(f"   {feature}: {importance:.4f}")

# 3. Importancia por cobertura (cover)
print("\n3. Importancia por Cobertura (cover):")
print("   - Número promedio de instancias afectadas por las divisiones")
feature_importances_cover = model.get_score(importance_type='cover')
for feature, importance in feature_importances_cover.items():
    print(f"   {feature}: {importance:.1f} instancias")

# 4. Información adicional del modelo
print("\n5. Información Adicional del Modelo:")
print(f"   - Mejor iteración: {model.best_iteration}")
print(f"   - Mejor score de validación: {model.best_score:.6f}")

# 5. Predicción de ejemplo con interpretación
print("\n6. Predicción de Ejemplo:")
print("   Primera instancia del conjunto de test:")
print(f"   - MMAX_normalized: {X_test_df['MMAX_norm'].iloc[0]:.3f}")
print(f"   - CACH_normalized: {X_test_df['CACH_norm'].iloc[0]:.3f}")
print(f"   - Valor real (PRP_normalized): {y_test[0]:.3f}")
print(f"   - Predicción del modelo: {y_pred_test[0]:.3f}")
print(f"   - Error: {abs(y_test[0] - y_pred_test[0]):.3f}")