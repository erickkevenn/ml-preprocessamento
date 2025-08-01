# Atividade 01 – Pré-processamento de Dados para k-NN  
_Disciplina: Machine Learning (UFAL)_  

---

## 🎯 Objetivo  
Implementar um pipeline de pré-processamento de dados que prepare o **Pima Indians Diabetes Data Set** para uso em um classificador k-NN, garantindo robustez e consistência entre o ambiente local e o servidor de avaliação.

---

## 📂 Descrição do Projeto  
Este repositório oferece duas variantes de um mesmo programa em Python, que diferem apenas no formato de entrada:  

1. **`diabetes_csv.py`** – lê arquivos CSV (`diabetes_dataset.csv`, `diabetes_app.csv`)  
2. **`diabetes_xlsx.py`** – lê arquivos Excel (`diabetes_dataset.xlsx`, `diabetes_app.xlsx`)  

---

## 🗄️ Base de Dados  
**Pima Indians Diabetes Data Set**  
> Conjunto original do National Institute of Diabetes and Digestive and Kidney Diseases. Pacientes: mulheres ≥21 anos, descendentes do povo Pima (Arizona, EUA).

| Atributo                 | Descrição                                                    |
|--------------------------|--------------------------------------------------------------|
| Pregnancies              | Nº de gestações anteriores                                   |
| Glucose                  | Concentração plasmática de glicose 2 h após carga (mg/dL)    |
| BloodPressure            | Pressão arterial diastólica (mm Hg)                          |
| SkinThickness            | Espessura da prega cutânea do tríceps (mm)                   |
| Insulin                  | Insulina sérica 2 h após carga (µU/mL)                       |
| BMI                      | Índice de Massa Corporal (kg/m²)                             |
| DiabetesPedigreeFunction | Escore de predisposição genética ao diabetes                 |
| Age                      | Idade em anos completos                                      |
| Outcome                  | Classe alvo: 0 = não diabética, 1 = diabética                |

---

## ⚙️ Requisitos  
- Python 3.8+  
- Pacotes Python:  
    - `pandas`  
    - `numpy`  
    - `scikit-learn` (>=0.24)  
    - `openpyxl` (somente para `.xlsx`)  
    - `requests`  

Instale com:
```bash
pip install pandas numpy scikit-learn openpyxl requests
```

---

## 🚀 Como Executar

Clone o repositório e entre na pasta:

```bash
git clone <seu-repo-url>
cd pre_processamento_knn
```

Execute o script escolhido:

```bash
# para CSV
python diabetes_csv.py

# para Excel
python diabetes_xlsx.py
```

O script imprimirá:

- Quantidade de linhas após limpeza
- Acurácia local (se houver validação interna)
- Resposta do servidor (acurácia final)

---

## 🔄 Pipeline de Pré-processamento

1. **Seleção de colunas**  
     - Remove `Insulin` (≈65% de valores faltantes).
     - Mantém: Pregnancies, Glucose, BloodPressure, SkinThickness, BMI, DiabetesPedigreeFunction, Age.

2. **Filtragem de registros**  
     - Descarta linhas com mais de 2 valores ausentes.

3. **Imputação iterativa**  
     - Preenche faltantes restantes usando `IterativeImputer` (modelo padrão: BayesianRidge).

4. **Tratamento de outliers**  
     - Substitui valores fora de [Q1 − 1,5·IQR, Q3 + 1,5·IQR] pela mediana da coluna.

5. **Treinamento e avaliação**  
     - Modelo k-NN (k=3) sem escalonamento de atributos.
     - Validação local (split treino/teste) e, em seguida, envio das previsões ao servidor de avaliação.

---

## 📈 Resultados

- **Acurácia local (validação interna):** ≈ 79 %
- **Acurácia no servidor:** 66 %

Este pipeline equilibra preservação de informação e robustez contra valores extremos, atendendo ao critério de menor discrepância entre local e servidor.

---
