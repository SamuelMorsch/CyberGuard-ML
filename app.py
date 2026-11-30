import os
import json
import random
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "cyberguard_model.joblib")
TEST_PATH = os.path.join(BASE_DIR, "data", "UNSW_NB15_testing-set.csv")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "results.json")

st.set_page_config(
    page_title="CyberGuard ML",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(TEST_PATH)

@st.cache_data
def load_results():
    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

model = load_model()
data = load_data()
results = load_results()

# Preparação para exibição
display_data = data.drop(columns=["id", "label"], errors="ignore")
class_distribution = data["attack_cat"].value_counts()

# Cabeçalho
st.title("🛡️ CyberGuard ML")
st.caption("Sistema inteligente de classificação de tráfego de rede")

st.markdown(
    """
    Aplicação acadêmica de Machine Learning para identificação e classificação
    de possíveis atividades maliciosas em registros de tráfego de rede.
    """
)

st.divider()

# Indicadores
best_name = results["best_model"]
best_metrics = results[best_name]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Modelo selecionado", best_name)
col2.metric("Accuracy", f'{best_metrics["accuracy"] * 100:.2f}%')
col3.metric("F1-score ponderado", f'{best_metrics["f1_weighted"] * 100:.2f}%')
col4.metric("Registros de teste", f'{results["test_samples"]:,}'.replace(",", "."))

st.divider()

# Abas
tab1, tab2, tab3 = st.tabs([
    "📊 Visão geral",
    "🔍 Analisar tráfego",
    "📈 Desempenho dos modelos"
])

# =========================
# VISÃO GERAL
# =========================

with tab1:

    st.header("Distribuição do tráfego")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribuição por categoria")

        distribution_df = class_distribution.reset_index()
        distribution_df.columns = ["Categoria", "Quantidade"]

        st.bar_chart(
            distribution_df.set_index("Categoria"),
            y="Quantidade"
        )

    with col2:
        st.subheader("Resumo dos dados")

        st.write(f"**Registros de treinamento:** {results['train_samples']:,}".replace(",", "."))
        st.write(f"**Registros de teste:** {results['test_samples']:,}".replace(",", "."))
        st.write(f"**Categorias identificadas:** {len(class_distribution)}")
        st.write(f"**Modelo final:** {best_name}")

    st.subheader("Quantidade por categoria")

    st.dataframe(
        distribution_df.sort_values("Quantidade", ascending=False),
        use_container_width=True,
        hide_index=True
    )

# =========================
# ANALISAR TRÁFEGO
# =========================

with tab2:

    st.header("Análise individual de tráfego")

    st.write(
        "Selecione um registro do conjunto de teste para que o modelo "
        "realize uma classificação."
    )

    random_indices = random.sample(
        range(len(display_data)),
        min(1000, len(display_data))
    )

    index = st.selectbox(
        "Registro de tráfego",
        options=random_indices,
        format_func=lambda x: f"Registro {x}"
    )

    sample = display_data.iloc[[index]].drop(columns=["attack_cat"])
    expected = display_data.iloc[index]["attack_cat"]

    st.subheader("Características do registro")

    st.dataframe(
        sample.T.rename(columns={index: "Valor"}),
        use_container_width=True
    )

    if st.button("🔍 Analisar tráfego", type="primary"):

        prediction = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]
        classes = model.classes_

        confidence = max(probabilities) * 100

        st.subheader("Resultado")

        if prediction == "Normal":
            st.success("Tráfego classificado como NORMAL")
        else:
            st.warning(f"Possível ameaça detectada: {prediction}")

        col1, col2 = st.columns(2)

        col1.metric("Classificação prevista", prediction)
        col2.metric("Confiança da previsão", f"{confidence:.2f}%")

        st.subheader("Probabilidades por categoria")

        probability_df = pd.DataFrame({
            "Categoria": classes,
            "Probabilidade (%)": probabilities * 100
        }).sort_values("Probabilidade (%)", ascending=False)

        st.bar_chart(
            probability_df.set_index("Categoria"),
            y="Probabilidade (%)"
        )

        st.subheader("Comparação com a classificação original")

        st.write(f"**Classificação original:** {expected}")

        if prediction == expected:
            st.success("O modelo acertou a classificação.")
        else:
            st.error("O modelo errou a classificação.")

# =========================
# DESEMPENHO
# =========================

with tab3:

    st.header("Comparação dos modelos")

    comparison = pd.DataFrame({
        "Modelo": ["Logistic Regression", "Random Forest"],
        "Accuracy": [
            results["Logistic Regression"]["accuracy"],
            results["Random Forest"]["accuracy"]
        ],
        "F1-score ponderado": [
            results["Logistic Regression"]["f1_weighted"],
            results["Random Forest"]["f1_weighted"]
        ]
    })

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "F1-score ponderado": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Comparação visual")

    chart_df = comparison.set_index("Modelo")
    st.bar_chart(chart_df)

    st.subheader("Matriz de confusão")

    matrix = results["confusion_matrix"]
    class_names = results["class_names"]

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel("Predição")
    ax.set_ylabel("Classe real")
    ax.set_title("Matriz de Confusão — Random Forest")

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Relatório de classificação")

    report = results[best_name]["classification_report"]

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.style.format(precision=3),
        use_container_width=True
    )

st.divider()

st.caption(
    "CyberGuard ML | Projeto acadêmico de Machine Learning | "
    "UNSW-NB15 | Sistema experimental de detecção de intrusões"
)