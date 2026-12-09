"""
Analise complementar e exploratoria: nivel socioeconomico (INSE 2019) e
populacao em idade escolar (estimativas RIPSA/Ministerio da Saude).

Le a tabela de indicadores e a serie de matriculas ja salvas na camada Ouro
e grava apenas saidas novas (prefixo socioeconomico_). Nao altera nenhum
indicador nem nenhuma saida existente.

Uso: python analise_socioeconomica.py
(requer main.py e gerar_graficos.py ja executados)
"""

import os

import pandas as pd

from src.config import OURO_DIR
from src.socioeconomico import (
    ALPHA_BONFERRONI_APENDICE,
    N_TESTES_APENDICE,
    executar_e_salvar_analise_socioeconomica,
)
from src.visualizacao import DIR_GRAFICOS, plot_dispersao_postos_socioeconomico


def main():
    caminho_ind = os.path.join(OURO_DIR, 'indicadores_municipios.parquet')
    if not os.path.exists(caminho_ind):
        print(f"Arquivo {caminho_ind} nao encontrado. Rode 'python main.py' antes.")
        return
    indicadores = pd.read_parquet(caminho_ind)

    caminho_serie = os.path.join(OURO_DIR, 'serie_matriculas_dependencia.parquet')
    serie = None
    if os.path.exists(caminho_serie):
        serie = pd.read_parquet(caminho_serie)
    else:
        print(f"AVISO: {caminho_serie} nao encontrado (rode gerar_graficos.py) -- "
              "variacao das matriculas 2017-2019 nao sera calculada.")

    resultado = executar_e_salvar_analise_socioeconomica(indicadores, serie)

    print(f"\nFamilia do apendice: {N_TESTES_APENDICE} testes; "
          f"limiar de Bonferroni = 0,05/{N_TESTES_APENDICE} = {ALPHA_BONFERRONI_APENDICE:.5f}")
    print("\n=== Correlacoes bivariadas (Spearman, IC 95% bootstrap) ===")
    print(resultado['correlacoes'].drop(columns=['x', 'y']).to_string(index=False))
    if not resultado['parciais'].empty:
        print("\n=== Correlacoes parciais do I_rec (exploratorio) ===")
        print(resultado['parciais'].to_string(index=False))
    print("\n=== Regioes ===")
    print(resultado['regioes'].to_string(index=False))
    print("\n=== Totais estaduais ===")
    print(resultado['estado'].to_string(index=False))
    print("\n=== Municipios sem INSE ===")
    print(resultado['sem_inse'].to_string(index=False))

    base = resultado['base']
    if {'inse_2019', 'var_pop_4_17_2021_2024'}.issubset(base.columns):
        caminho = os.path.join(DIR_GRAFICOS, 'socioeconomico_dispersao_postos.png')
        info = plot_dispersao_postos_socioeconomico(base, caminho)
        print(f"\nFigura salva em {caminho}: {info}")


if __name__ == "__main__":
    main()
