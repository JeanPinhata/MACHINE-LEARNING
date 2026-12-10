# Classificação de Doença Hepática (ILPD)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.3-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

![Ilustração do Projeto](<imagens/Imagem do WhatsApp de 2025-04-21 à(s) 13.53.20_1a970805.jpg>)

## Descrição do Problema

Este projeto desenvolve e compara modelos de **aprendizado supervisionado para classificação binária** com o objetivo de prever a presença ou ausência de doença hepática em pacientes a partir de exames laboratoriais e dados clínicos (idade, sexo, níveis de bilirrubina, enzimas hepáticas, proteínas totais e albumina).

As doenças hepáticas são um problema de saúde pública mundial e frequentemente evoluem de forma silenciosa até estágios avançados. Um modelo preditivo pode apoiar a triagem inicial, auxiliando equipes médicas e instituições de saúde na identificação ágil de casos suspeitos, além de servir como estudo prático completo do ciclo de Machine Learning — da análise exploratória à seleção e serialização do melhor modelo.

---

## Conjunto de Dados

- **Fonte**: [UCI Machine Learning Repository — ILPD (Indian Liver Patient Dataset)](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset)
- **Arquivo local**: [`dados/dataset.csv`](dados/dataset.csv)
- **Dimensões originais**: 583 registros e 11 colunas (10 variáveis preditoras + variável alvo `Dataset`, renomeada para `Target`).
- **Distribuição de sexo (original)**: 441 pacientes do sexo masculino (`Male` → `0`) e 142 do sexo feminino (`Female` → `1`).
- **Variável alvo (`Target`)**: remapeada de `1` (doença hepática) / `2` (sem doença) para `1` (positivo) / `0` (negativo).

### Variáveis utilizadas após pré-processamento (9 atributos)

| Atributo | Tipo | Observação |
|---|---|---|
| `Age` | `int64` | Idade do paciente (4 a 90 anos) |
| `Gender` | `int64` | Label encoding (`Male = 0`, `Female = 1`) |
| `Total_Bilirubin` | `float64` | Bilirrubina total |
| `Alkaline_Phosphotase` | `int64` | Fosfatase alcalina |
| `Alamine_Aminotransferase` | `int64` | Alanina aminotransferase (ALT/SGPT) |
| `Aspartate_Aminotransferase` | `int64` | Aspartato aminotransferase (AST/SGOT) |
| `Total_Protiens` | `float64` | Proteínas totais |
| `Albumin` | `float64` | Albumina |
| `Albumin_and_Globulin_Ratio` | `float64` | Razão albumina/globulina |

---

## Pipeline de Pré-processamento

```mermaid
flowchart LR
    A["dataset.csv (583 x 11)"] --> B["Remapeamento Target e Gender"]
    B --> C["Remoção de duplicatas (570)"]
    C --> D["Filtro AST <= 2500 (568)"]
    D --> E["Remoção de nulos (564)"]
    E --> F["Remoção de Direct_Bilirubin (9 features)"]
    F --> G["Split Estratificado 75/25 (423 / 141)"]
    G --> H["SMOTE no Treino (602)"]
    H --> I["Padronização Z-score (média/desvio do treino)"]
    I --> J["Treinamento e Seleção (5 Modelos)"]
```

Etapas executadas em [`Classificacao-Doenca-Hepatica.ipynb`](Classificacao-Doenca-Hepatica.ipynb):

1. **Remoção de duplicatas**: eliminação de 13 registros duplicados (`583 → 570`).
2. **Tratamento de outliers**: remoção de 2 valores extremos em `Aspartate_Aminotransferase` (`> 2500`, reduzindo `570 → 568`).
3. **Tratamento de valores ausentes**: remoção de 4 linhas com `NaN` em `Albumin_and_Globulin_Ratio` (`568 → 564`).
4. **Seleção de atributos**: remoção de `Direct_Bilirubin` devido à alta correlação (`0.8746`) com `Total_Bilirubin`.
5. **Divisão treino/teste**: `train_test_split` estratificado (`test_size=0.25`, `random_state=1234`), resultando em **423 registros de treino** (301 positivos, 122 negativos) e **141 de teste**.
6. **Balanceamento de classes**: aplicação de `SMOTE(k_neighbors=2)` exclusivamente no conjunto de treino (`423 → 602`, sendo 301 por classe).
7. **Padronização**: z-score calculado com média e desvio padrão do conjunto de treino e aplicado ao conjunto de teste e a novos pacientes para evitar vazamento de dados (*data leakage*).

---

## Modelos Avaliados e Resultados

Foram treinados e salvos 5 modelos de classificação. Os resultados abaixo foram extraídos diretamente das saídas executadas em [`Classificacao-Doenca-Hepatica.ipynb`](Classificacao-Doenca-Hepatica.ipynb) no conjunto de teste (`n = 141`):

| Versão | Algoritmo | Busca de Hiperparâmetros | Melhor Configuração (Busca) | ROC_AUC (classes)* | AUC (probabilidades) | Acurácia | Arquivo |
|---|---|---|---|---|---|---|---|
| `modelo_v1` | Regressão Logística | `GridSearchCV` (`scoring='roc_auc'`) | `C=1`, `penalty='l2'` | 0.6921 | 0.7384 | 64.54% | [`modelos/modelo_v1.pkl`](modelos/modelo_v1.pkl) |
| **`modelo_v2`** | **Random Forest** | **`RandomizedSearchCV`** (`n_iter=15`, `scoring='roc_auc'`) | `n_estimators=500` | 0.6408 | **0.7428** | **72.34%** | [`modelos/modelo_v2.pkl`](modelos/modelo_v2.pkl) |
| `modelo_v3` | K-Nearest Neighbors (KNN) | Validação cruzada 5-fold (`k` ímpar de 1 a 19) | `n_neighbors=1` | 0.5668 | 0.5668 | 59.57% | [`modelos/modelo_v3.pkl`](modelos/modelo_v3.pkl) |
| `modelo_v4` | Decision Tree | `RandomizedSearchCV` (`n_iter=15`, `scoring='roc_auc'`) | `max_depth=5`, `min_samples_split=5`, `min_samples_leaf=6` | 0.6197 | 0.6598 | 59.57% | [`modelos/modelo_v4.pkl`](modelos/modelo_v4.pkl) |
| `modelo_v5` | SVM (kernel RBF) | `GridSearchCV` 5-fold (`C`, `gamma`) | `C=10`, `gamma=1` (treinado com `C=1`, `gamma=1`) | 0.5515 | 0.6025 | 61.70% | [`modelos/modelo_v5.pkl`](modelos/modelo_v5.pkl) |

*\*Nota: No notebook, `ROC_AUC Score` foi calculado com `roc_auc_score(y_teste, y_pred)` (classes binárias), enquanto `AUC Score` foi calculado sobre a curva ROC com as probabilidades previstas (`y_pred_proba`).*

### Análise do Melhor Modelo (`modelo_v2` — Random Forest)

- Selecionado pelo maior **AUC Score (`0.7428`)** e maior **acurácia (`72.34%`)** no conjunto de teste.
- **Matriz de confusão (teste, `n = 141`)**: `TN = 18`, `FP = 22`, `FN = 17`, `TP = 84` — demonstrando maior sensibilidade para detecção de casos positivos (`84 / 101`), aspecto relevante em cenários de triagem clínica para reduzir falsos negativos.
- **Ordem de importância das variáveis (`modelo_v2`)**:
  1. `Total_Bilirubin`
  2. `Alkaline_Phosphotase`
  3. `Aspartate_Aminotransferase`
  4. `Alamine_Aminotransferase`
  5. `Age`
  6. `Total_Protiens`
  7. `Albumin_and_Globulin_Ratio`
  8. `Albumin`
  9. `Gender`

Esses marcadores bioquímicos (bilirrubina total, fosfatase alcalina e transaminases AST/ALT) são clinicamente associados à avaliação de disfunções hepáticas.

---

## Estrutura do Repositório

```text
MACHINE-LEARNING/
├── Classificacao-Doenca-Hepatica.ipynb   # Notebook completo (EDA, pré-processamento, treino, avaliação e inferência)
├── dados/
│   └── dataset.csv                       # Base ILPD (583 registros)
├── imagens/
│   └── Imagem do WhatsApp de 2025-04-21 à(s) 13.53.20_1a970805.jpg
├── modelos/
│   ├── modelo_v1.pkl                     # Regressão Logística
│   ├── modelo_v2.pkl                     # Random Forest (melhor modelo)
│   ├── modelo_v3.pkl                     # KNN
│   ├── modelo_v4.pkl                     # Decision Tree
│   └── modelo_v5.pkl                     # SVM
└── README.md
```

---

## Como Executar

### Pré-requisitos

- Python 3.x e Jupyter Notebook (ou JupyterLab / VS Code).
- Bibliotecas utilizadas no notebook (versões registradas via `watermark` na execução original):
  - `numpy==1.26.4`
  - `pandas==2.2.3`
  - `scikit-learn==1.5.2`
  - `imbalanced-learn` (`imblearn`)
  - `matplotlib==3.8.4`
  - `seaborn==0.13.2`
  - `joblib==1.4.2`

### Instalação e execução

```bash
git clone https://github.com/JeanPinhata/MACHINE-LEARNING.git
cd MACHINE-LEARNING

pip install numpy pandas scikit-learn imbalanced-learn matplotlib seaborn joblib jupyter
jupyter notebook Classificacao-Doenca-Hepatica.ipynb
```

Execute as células sequencialmente para reproduzir a análise exploratória, o pré-processamento, o treinamento dos 5 modelos e o exemplo de previsão para um novo paciente.

---

## Limitações

- **Consistência entre busca e modelo serializado**: no notebook, `modelo_v2` (Random Forest), `modelo_v4` (Decision Tree) e `modelo_v5` (SVM) foram re-instanciados manualmente antes de serem salvos em `modelos/*.pkl` com hiperparâmetros ligeiramente diferentes dos retornados pela busca (`n_estimators=200, min_samples_split=5, min_samples_leaf=4` para `modelo_v2`; `max_depth=4, min_samples_split=2, min_samples_leaf=6` para `modelo_v4`; `C=1, gamma=1` para `modelo_v5`).
- **Ausência de pipeline/scaler salvo**: a média e o desvio padrão (`treino_mean`, `treino_std`) não são serializados em disco junto aos modelos `.pkl`; para inferência externa, é necessário recalcular ou encapsular o pré-processamento em um `sklearn.pipeline.Pipeline`.
- **Tamanho da amostra e escopo clínico**: o dataset possui 564 registros válidos após limpeza e não substitui diagnóstico médico profissional.
- **Origem educacional**: a célula de `watermark` no notebook indica adaptação de material da Data Science Academy.

## Sugestões de Trabalhos Futuros

- Encapsular SMOTE, padronização e classificador em um `imblearn.pipeline.Pipeline` para evitar qualquer risco de vazamento durante a validação cruzada.
- Avaliar algoritmos adicionais baseados em *gradient boosting* (como XGBoost ou LightGBM) e calibração de probabilidades.
- Adicionar um arquivo `requirements.txt` fixando as versões das dependências e disponibilizar um script de inferência ou API para consumo do modelo.

---

## Autor

Jean Alex Firmino Pinhata — https://github.com/JeanPinhata

## Licença

No license file is currently included in this repository.
