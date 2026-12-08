"""
Gera todos os graficos estaticos da Secao 3.10/4.8 do TCC a partir dos dados
ja processados na camada Ouro. Requer que main.py ja tenha sido executado
com sucesso pelo menos uma vez.

Uso: python gerar_graficos.py
"""

import os

import pandas as pd

from src.analysis import (
    calcular_serie_matriculas_regiao,
    gerar_serie_dependencia_ouro,
    gerar_serie_regiao_ouro,
    
)
from src.config import OURO_DIR
from src.visualizacao import (
    DIR_GRAFICOS,
    gerar_mapas_coropleticos,
    gerar_todas_as_dispersoes,
    plot_evolucao_matriculas_regiao,
    plot_evolucao_ead,
    plot_evolucao_ead_enxuta,
    plot_evolucao_ead_paineis,
    plot_distribuicao_irec,
)



def main():
    caminho_indicadores = os.path.join(OURO_DIR, 'indicadores_municipios.parquet')
    if not os.path.exists(caminho_indicadores):
        print(
            f"Arquivo {caminho_indicadores} nao encontrado. "
            f"Rode 'python main.py' antes de gerar os graficos."
        )
        return

    df_indicadores = pd.read_parquet(caminho_indicadores)

    print("Gerando gráficos de dispersão...")
    gerar_todas_as_dispersoes(df_indicadores)

    print("\nGerando histograma do I_rec na escala original...")
    info = plot_distribuicao_irec(df_indicadores, os.path.join(DIR_GRAFICOS, 'distribuicao_i_rec.png'))
    print(f"I_rec: {info['n']} municípios; {info['n_abaixo']} abaixo e {info['n_acima']} acima da faixa exibida")

    print("\nGerando gráfico de evolução de matrículas por região intermediária...")
    serie_regiao = calcular_serie_matriculas_regiao()
    caminho_evolucao = os.path.join(DIR_GRAFICOS, 'evolucao_matriculas_regiao.png')
    plot_evolucao_matriculas_regiao(serie_regiao, caminho_evolucao)

    print("\nGerando mapas coropléticos...")
    gerar_mapas_coropleticos(df_indicadores)

    print("\nGerando série de dependência Ouro...")
    gerar_serie_dependencia_ouro()

    print("\nGerando série de região Ouro...")
    gerar_serie_regiao_ouro()

    print("\nGerando série por dependência e gráfico de evolução do EAD...")
    serie_dep = gerar_serie_dependencia_ouro()
    plot_evolucao_ead(serie_dep, os.path.join(DIR_GRAFICOS, 'evolucao_ead.png'))
    plot_evolucao_ead_enxuta(serie_dep, os.path.join(DIR_GRAFICOS, 'evolucao_ead_enxuta.png'))
    plot_evolucao_ead_paineis(serie_dep, os.path.join(DIR_GRAFICOS, 'evolucao_ead_paineis.png'))

    print(f"\nTodos os gráficos foram salvos em: {DIR_GRAFICOS}")


if __name__ == "__main__":
    main()