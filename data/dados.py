import pandas as pd
import numpy as np

# quantidade de funcionários
n = 3000

np.random.seed(42)

# criando dataset
dados = pd.DataFrame({
    'idade': np.random.randint(18, 60, n),
    
    'salario': np.random.randint(1800, 15000, n),
    
    'tempo_empresa': np.random.randint(1, 15, n),
    
    'satisfacao': np.random.randint(1, 11, n),
    
    'horas_extras': np.random.randint(0, 60, n),
    
    'faltas': np.random.randint(0, 20, n),
    
    'projetos': np.random.randint(1, 10, n),
    
    'promovido': np.random.choice([0, 1], n, p=[0.8, 0.2]),
    
    'home_office': np.random.choice([0, 1], n, p=[0.5, 0.5]),
})

# lógica de saída do funcionário
dados['saida'] = (
    (
        (dados['satisfacao'] <= 4) &
        (dados['horas_extras'] > 30)
    ) |
    (
        (dados['faltas'] > 10)
    ) |
    (
        (dados['tempo_empresa'] < 2) &
        (dados['salario'] < 3000)
    )
).astype(int)

# adicionando dados nulos em 5% das linhas
colunas_nulas = [
    'salario',
    'satisfacao',
    'horas_extras',
    'faltas'
]

for coluna in colunas_nulas:
    dados.loc[
        dados.sample(frac=0.05).index,
        coluna
    ] = np.nan

# visualizar informações
print(dados.head())

print('\nQuantidade de dados nulos:')
print(dados.isnull().sum())

# salvar dataset
dados.to_csv('dataset_funcionarios.csv', index=False)

print('\nDataset criado com sucesso!')