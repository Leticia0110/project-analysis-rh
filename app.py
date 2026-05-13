import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title='Dashboard RH',
    layout='wide'
)

st.title('Dashboard Inteligente de RH')

# Objetivo
st.markdown("""
Sistema de Inteligência Artificial capaz de prever
o risco de saída de funcionários da empresa.
""")

df = pd.read_csv('./data/dataset_funcionarios.csv')
st.subheader('Base de Dados')

st.dataframe(df.head())

X = df.drop('saida', axis=1)
y = df['saida']

# Dividindo os dados
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Treinamento da IA
modelo = RandomForestClassifier()

modelo.fit(X_train, y_train)


y_pred = modelo.predict(X_test)



acc = accuracy_score(y_test, y_pred)
st.subheader('Acurácia do Modelo')

st.metric(
    label='Precisão',
    value=f'{acc:.2%}'
)

# Matriz de confusão
st.subheader('Matriz de Confusão')

cm = confusion_matrix(y_test, y_pred)

fig_cm, ax_cm = plt.subplots()

ax_cm.imshow(cm)

for i in range(len(cm)):
    for j in range(len(cm)):
        ax_cm.text(
            j,
            i,
            cm[i, j],
            ha='center',
            va='center'
        )

plt.xlabel('Previsto')
plt.ylabel('Real')

st.pyplot(fig_cm)

# Gráfico que exibe os funcionários que saem e os que ficam:
st.subheader('Funcionários que Saem e Ficam')

churn_counts = df['saida'].value_counts()

fig, ax = plt.subplots(figsize=(7,4))

churn_counts.plot(
    kind='bar',
    ax=ax
)

plt.title('Funcionários que Saem e Ficam')
plt.xlabel('Saída')
plt.ylabel('Quantidade')

st.pyplot(fig)

# Exibição das colunas do Modelo
st.subheader('Colunas Utilizadas no Modelo')

st.write(X.columns)

# Área de previsão
st.divider()

st.subheader('Previsão de Risco de Saída')

col1, col2 = st.columns(2)

with col1:

    idade = st.slider(
        'Idade',
        18,
        65,
        30
    )

    salario = st.number_input(
        'Salário',
        min_value=1000.0,
        max_value=50000.0,
        value=3000.0
    )

    satisfacao = st.slider(
        'Satisfação',
        1,
        10,
        5
    )

    tempo_empresa = st.slider(
        'Tempo de Empresa',
        1,
        30,
        5
    )

with col2:

    horas_extras = st.selectbox(
        'Faz Horas Extras?',
        ['Sim', 'Não']
    )

    faltas = st.slider(
        'Quantidade de Faltas',
        0,
        30,
        2
    )

    home_office = st.selectbox(
        'Home Office',
        ['Sim', 'Não']
    )

    projetos = st.slider(
        'Projetos Participados',
        1,
        20,
        5
    )

    promovido = st.selectbox(
        'Foi Promovido?',
        ['Sim', 'Não']
    )


horas_extras = 1 if horas_extras == 'Sim' else 0

home_office = 1 if home_office == 'Sim' else 0

promovido = 1 if promovido == 'Sim' else 0

# DATAFRAME NA ORDEM CORRETA
novo_funcionario = pd.DataFrame(
    [[
        idade,
        salario,
        satisfacao,
        tempo_empresa,
        horas_extras,
        faltas,
        home_office,
        projetos,
        promovido
    ]],
    columns=X.columns
)

# Analisar funcionário
if st.button('Analisar Funcionário'):

    previsao = modelo.predict(
        novo_funcionario
    )[0]

    probabilidade = modelo.predict_proba(
        novo_funcionario
    )[0][1]

    st.subheader('Resultado da IA')

    if previsao == 1:

        st.error(
            f'Funcionário com ALTO risco de saída ({probabilidade:.2%})'
        )

    else:

        st.success(
            f'Funcionário com BAIXO risco de saída ({probabilidade:.2%})'
        )

    st.progress(float(probabilidade))

    # GRÁFICO DE PIZZA
    risco_df = pd.DataFrame({
        'Categoria': [
            'Risco de Saída',
            'Permanência'
        ],
        'Valor': [
            probabilidade,
            1 - probabilidade
        ]
    })

    fig2, ax2 = plt.subplots()

    ax2.pie(
        risco_df['Valor'],
        labels=risco_df['Categoria'],
        autopct='%1.1f%%'
    )

    plt.title('Probabilidade de Saída')

    st.pyplot(fig2)

    st.subheader('Análise Inteligente')

    if probabilidade > 0.7:

        st.warning(
            'Funcionário extremamente propenso a sair da empresa.'
        )

    elif probabilidade > 0.4:

        st.info(
            'Funcionário possui risco moderado de saída.'
        )

    else:

        st.success(
            'Funcionário possui boa chance de permanência.'
        )