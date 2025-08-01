import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# --- 1. Carregar os datasets originais ---
try:
    df_treinamento = pd.read_csv('diabetes_dataset.csv')
    df_app = pd.read_csv('diabetes_app.csv')
    print(' - Datasets originais carregados com sucesso.')
except FileNotFoundError:
    print("Erro: Certifique-se de que 'diabetes_dataset.csv' e 'diabetes_app.csv' estão no mesmo diretório.")
    exit()

feature_cols = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'BMI', 'DiabetesPedigreeFunction', 'Age'
] # Removido 'Insulin' para evitar problemas com NaNs

# Separar X e y para o conjunto de treinamento, e X para o conjunto de aplicação
x_treinamento_original = df_treinamento[feature_cols].copy()
y_treinamento_original = df_treinamento['Outcome'].copy()
x_app_original = df_app[feature_cols].copy()

# --- 2. Descarta linhas com >2 valores ausentes ---
print(' - Limpando linhas com 2 ou mais valores ausentes...')
# Para o conjunto de treino
mascara_treinamento = x_treinamento_original.isna().sum(axis=1) <= 2
x_treinamento_limpo = x_treinamento_original[mascara_treinamento].copy()
y_treinamento_limpo = y_treinamento_original[mascara_treinamento].copy()

# Para o conjunto de aplicação
mascara_app = x_app_original.isna().sum(axis=1) <= 2
x_app_limpo = x_app_original[mascara_app].copy()

# --- 3. Imputação iterativa dos valores faltantes restantes ---
print(' - Imputando valores ausentes restantes com IterativeImputer...')
imputer = IterativeImputer(max_iter=10, random_state=0)

# Fit e transform no conjunto de treino, e apenas transform no conjunto de aplicação
x_treinamento_imputado = pd.DataFrame(imputer.fit_transform(x_treinamento_limpo), columns=feature_cols)
x_app_imputado = pd.DataFrame(imputer.transform(x_app_limpo), columns=feature_cols)

# --- 4. Tratamento de Outliers substituindo por mediana ---
print(' - Tratando outliers (substituindo por mediana)...')
for col in feature_cols:
    Q1 = x_treinamento_imputado[col].quantile(0.25)
    Q3 = x_treinamento_imputado[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    median_value = x_treinamento_imputado[col].median() # Mediana calculada APENAS no conjunto de treino

    # Aplica o tratamento de outliers no conjunto de treino
    x_treinamento_imputado.loc[(x_treinamento_imputado[col] < lower_bound) | (x_treinamento_imputado[col] > upper_bound), col] = median_value
    # Aplica o tratamento de outliers no conjunto de aplicação, usando os limites e a mediana do treino
    x_app_imputado.loc[(x_app_imputado[col] < lower_bound) | (x_app_imputado[col] > upper_bound), col] = median_value

# --- 5. Reconstruir DataFrames Finais para Salvamento ---
# Para o dataset de treino, incluímos a coluna 'Outcome' novamente
# É importante resetar o index de y_train_cleaned para garantir o alinhamento correto
df_dataset_finalizado = pd.DataFrame(x_treinamento_imputado, columns=feature_cols)
df_dataset_finalizado['Outcome'] = y_treinamento_limpo.reset_index(drop=True).values

# Para o dataset de aplicação, mantemos apenas as features
df_app_finalizado = pd.DataFrame(x_app_imputado, columns=feature_cols)

# --- 6. Salvar os datasets pré-processados ---
print('\n - Salvando os datasets pré-processados sobrescrevendo os arquivos CSV originais...')
df_dataset_finalizado.to_csv('diabetes_dataset.csv', index=False) 
df_app_finalizado.to_csv('diabetes_app.csv', index=False)   

print('\nPré-processamento e salvamento concluídos!')
print('As tabelas originais foram sobrescritas no diretório atual:')
print('  - **diabetes_dataset.csv**')
print('  - **diabetes_app.csv** ')
