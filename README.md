# CyberGuard ML 🛡️

## Sistema de Detecção de Intrusões em Redes utilizando Machine Learning

## 1. Sobre o projeto

O CyberGuard ML é um projeto de Aprendizagem de Máquina desenvolvido com o objetivo de identificar e classificar possíveis atividades maliciosas em registros de tráfego de rede.

A aplicação utiliza modelos de classificação para analisar características das conexões de rede e identificar padrões associados a diferentes tipos de ataques cibernéticos, além de tráfego normal.

O projeto utiliza o dataset UNSW-NB15 e disponibiliza uma interface interativa desenvolvida com Streamlit, permitindo a análise de registros e a visualização dos resultados do modelo.

## 2. Objetivo

Desenvolver uma solução de Machine Learning capaz de classificar registros de tráfego de rede em diferentes categorias, auxiliando na identificação de possíveis atividades maliciosas.

## 3. Dataset

Foi utilizado o UNSW-NB15, dataset disponibilizado pela UNSW Canberra, desenvolvido para pesquisas relacionadas à detecção de intrusões em redes.

O conjunto de dados contém registros de tráfego normal e diferentes categorias de ataques, incluindo:

- Analysis
- Backdoor
- DoS
- Exploits
- Fuzzers
- Generic
- Reconnaissance
- Shellcode
- Worms
- Normal

O dataset disponibiliza conjuntos separados para treinamento e teste.

**Fonte:** https://research.unsw.edu.au/projects/unsw-nb15-dataset

## 4. Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 5. Preparação dos dados

Durante a preparação dos dados, foram removidas colunas identificadoras e informações que não foram utilizadas na modelagem.

As variáveis numéricas foram preparadas utilizando imputação pela mediana e padronização. As variáveis categóricas passaram por imputação e codificação One-Hot Encoding.

O processamento foi organizado utilizando pipelines do Scikit-learn.

## 6. Modelos utilizados

Foram treinados e comparados dois modelos de classificação:

- Logistic Regression
- Random Forest

O Random Forest foi selecionado como modelo final por apresentar o maior F1-score ponderado entre os modelos avaliados.

## 7. Resultados

Resultados obtidos durante o treinamento e avaliação:

| Modelo | Accuracy | F1-score ponderado |
|---|---:|---:|
| Logistic Regression | 62,03% | 68,46% |
| Random Forest | 74,74% | 78,05% |

O Random Forest apresentou os melhores resultados entre os modelos testados, sendo utilizado na aplicação para realizar as classificações.

## 8. Aplicação

A aplicação desenvolvida com Streamlit disponibiliza:

- Dashboard com informações sobre o dataset.
- Visualização da distribuição das categorias.
- Análise individual de registros de tráfego.
- Classificação de registros utilizando o modelo treinado.
- Visualização das probabilidades por categoria.
- Comparação entre os modelos.
- Matriz de confusão.
- Relatório de classificação.

## 9. Estrutura do projeto

```text
CyberGuard-ML/
├── data/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
│
├── models/
│   └── cyberguard_model.joblib
│
├── reports/
│   └── results.json
│
├── src/
│   └── train.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 10. Como executar

### Pré-requisitos

- Python instalado.
- Dataset UNSW-NB15 baixado e colocado na pasta `data`.

### Instalação

Clone o repositório e entre na pasta do projeto.

```bash
pip install -r requirements.txt
```

### Treinamento

```bash
python src/train.py
```

O treinamento gera o modelo final e os resultados da avaliação.

### Execução da aplicação

```bash
streamlit run app.py
```

A aplicação será disponibilizada localmente pelo Streamlit.

## 11. Limitações

O projeto utiliza um dataset previamente disponibilizado e não realiza monitoramento direto ou em tempo real de redes.

As classificações dependem dos dados utilizados no treinamento, e os resultados podem apresentar erros. Portanto, a aplicação tem finalidade acadêmica e experimental, não substituindo ferramentas profissionais de segurança da informação.

## 12. Considerações finais

O desenvolvimento do CyberGuard ML permitiu aplicar conceitos de Aprendizagem de Máquina em um problema relacionado à segurança de redes, envolvendo preparação de dados, treinamento, comparação de modelos, avaliação e desenvolvimento de uma aplicação interativa.

A comparação entre Logistic Regression e Random Forest demonstrou a importância da avaliação de diferentes algoritmos para a escolha de um modelo adequado ao problema estudado.

## 13. Referências

UNSW. UNSW-NB15 Dataset. Disponível em: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Scikit-learn. Machine Learning in Python. Disponível em: https://scikit-learn.org/

Streamlit. Streamlit Documentation. Disponível em: https://docs.streamlit.io/
