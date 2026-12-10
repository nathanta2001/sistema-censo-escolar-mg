"""
Painel interativo (Streamlit) — Censo Escolar MG (Secao 3.10/4.8 do TCC).

Le exclusivamente da camada Ouro (data/ouro/), sem depender de Bronze/Prata
em tempo de execucao -- pensado para ser leve e facil de rodar/compartilhar
com gestores, conforme o objetivo de acessibilidade do trabalho.

Uso:
    streamlit run dashboard.py

Pre-requisitos: rodar main.py, gerar_graficos.py (ou pelo menos as funcoes
gerar_indicadores_ouro, gerar_serie_regiao_ouro, gerar_serie_dependencia_ouro
e executar_e_salvar_analise_estatistica) ao menos uma vez antes, para que os
arquivos parquet existam em data/ouro/.
"""

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st

try:
    import geopandas as gpd
except ImportError:
    gpd = None

from src.config import OURO_DIR, SHAPEFILE_REGIOES_PATH

st.set_page_config(page_title="Painel Censo Escolar MG", layout="wide")


# ---------------------------------------------------------------------------
# Carregamento de dados (cacheado -- so recarrega se os arquivos mudarem)
# ---------------------------------------------------------------------------
ARQUIVOS_OURO = {
    'indicadores': 'indicadores_municipios.parquet',
    'serie_regiao': 'serie_matriculas_regiao.parquet',
    'serie_dependencia': 'serie_matriculas_dependencia.parquet',
    'correlacoes': 'matriz_correlacoes.parquet',
    'regressoes': 'regressoes_i_rec.parquet',
}


def assinatura_ouro():
    """Datas de modificacao dos arquivos da camada Ouro. Usada como argumento
    do cache: se o pipeline for reexecutado e os arquivos mudarem, o painel
    recarrega os dados sozinho, sem precisar reiniciar o Streamlit."""
    return tuple(
        os.path.getmtime(os.path.join(OURO_DIR, arq)) if os.path.exists(os.path.join(OURO_DIR, arq)) else 0.0
        for arq in ARQUIVOS_OURO.values()
    )


@st.cache_data
def carregar_dados(assinatura):
    faltando = [
        nome for nome, arq in ARQUIVOS_OURO.items()
        if not os.path.exists(os.path.join(OURO_DIR, arq))
    ]
    if faltando:
        return None, faltando

    dados = {
        nome: pd.read_parquet(os.path.join(OURO_DIR, arq))
        for nome, arq in ARQUIVOS_OURO.items()
    }
    return dados, []


@st.cache_data
def carregar_geojson(tolerancia_simplificacao: float = 0.005):
    """Carrega o shapefile e converte para GeoJSON, simplificando a
    geometria antes.

    O shapefile do IBGE vem em resolucao de precisao cartografica -- muito
    mais detalhe de contorno (milhares de vertices por poligono) do que o
    necessario para um mapa coropletico em tela. Isso deixa o carregamento
    e a renderizacao no navegador visivelmente mais lentos sem ganho visual
    perceptivel. `simplify()` (algoritmo Douglas-Peucker) reduz o numero de
    vertices preservando a forma geral dos poligonos; `preserve_topology`
    evita que a simplificacao quebre a geometria (auto-intersecoes etc).
    A tolerancia esta em graus (CRS geografico EPSG:4674) -- 0.005 graus
    equivale a aproximadamente 500m, adequado para visualizacao em nivel
    estadual sem distorcer perceptivelmente os contornos.
    """
    if gpd is None or not os.path.exists(SHAPEFILE_REGIOES_PATH):
        return None
    gdf = gpd.read_file(SHAPEFILE_REGIOES_PATH)
    gdf['cod_regiao_interm'] = gdf['CD_RGINT'].astype('int64')
    gdf['geometry'] = gdf['geometry'].simplify(tolerancia_simplificacao, preserve_topology=True)
    gdf = gdf[['cod_regiao_interm', 'NM_RGINT', 'geometry']]
    return json.loads(gdf.to_json())


def logit(serie_percentual: pd.Series) -> pd.Series:
    p = (serie_percentual / 100.0).clip(lower=1e-4, upper=1 - 1e-4)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------
dados, arquivos_faltando = carregar_dados(assinatura_ouro())

st.title("Impacto e Recuperação Educacional em Minas Gerais (2017-2024)")

if dados is None:
    st.error(
        "Não foi possível carregar os dados. Os seguintes arquivos não foram "
        f"encontrados em `{OURO_DIR}`: {', '.join(arquivos_faltando)}.\n\n"
        "Rode `python main.py` e `python gerar_graficos.py` antes de abrir o painel."
    )
    st.stop()

indicadores = dados['indicadores']
serie_regiao = dados['serie_regiao']
serie_dependencia = dados['serie_dependencia']
correlacoes = dados['correlacoes']
regressoes = dados['regressoes']

geojson = carregar_geojson()

regioes_disponiveis = sorted(indicadores['nome_regiao_interm'].dropna().unique())

aba1, aba2, aba3, aba4, aba5 = st.tabs(
    ["Visão Geral Municipal", "Evolução Temporal", "Achados Estatísticos", "Mapas", "Análise complementar"]
)

# ---------------------------------------------------------------------------
# Aba 1 — Visão Geral Municipal
# ---------------------------------------------------------------------------
with aba1:
    regiao_sel = st.multiselect(
        "Região Intermediária", regioes_disponiveis, default=regioes_disponiveis, key="regiao_aba1"
    )
    filtrado = indicadores[indicadores['nome_regiao_interm'].isin(regiao_sel)]

    # I_rec so e definido para municipios com perda entre 2019 e 2021
    # (teve_perda == True); os demais tem I_rec = NaN e sao contados a parte.
    com_perda = filtrado['teve_perda'].astype(bool)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Municípios no filtro", len(filtrado))
    col2.metric("Média de I_imp", f"{filtrado['I_imp'].mean():.2f}%")
    col3.metric(
        "Mediana de I_rec (com perda)",
        f"{filtrado.loc[com_perda, 'I_rec'].median():.2f}%" if com_perda.any() else "—",
    )
    col4.metric(
        "Sem perda (I_rec indefinido)",
        f"{int((~com_perda).sum())} ({(~com_perda).mean() * 100:.1f}%)" if len(filtrado) else "—",
    )

    colunas_tabela = [
        c for c in ['nome_municipio', 'nome_regiao_interm', 'I_imp', 'teve_perda', 'I_rec',
                     'I_EAD', 'I_ERE', 'ICT_2019', 'ICT_2024']
        if c in filtrado.columns
    ]
    st.dataframe(filtrado[colunas_tabela], width='stretch', hide_index=True)
    st.caption("I_rec vazio = município sem perda entre 2019 e 2021 (M2021 ≥ M2019): não há perda a recuperar.")

# ---------------------------------------------------------------------------
# Aba 2 — Evolução Temporal
# ---------------------------------------------------------------------------
with aba2:
    dependencias_disponiveis = sorted(serie_dependencia['dependencia_administrativa'].dropna().unique())
    ano_min, ano_max = int(serie_dependencia['ano'].min()), int(serie_dependencia['ano'].max())

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        regiao_sel_2 = st.multiselect(
            "Região Intermediária", regioes_disponiveis, default=regioes_disponiveis, key="regiao_aba2"
        )
    with col_f2:
        dep_sel = st.multiselect(
            "Dependência Administrativa (tipo de escola)", dependencias_disponiveis,
            default=dependencias_disponiveis, key="dep_aba2"
        )
    periodo = st.slider("Período (ano)", ano_min, ano_max, (ano_min, ano_max), key="periodo_aba2")

    filtrado2 = serie_dependencia[
        serie_dependencia['nome_regiao_interm'].isin(regiao_sel_2)
        & serie_dependencia['dependencia_administrativa'].isin(dep_sel)
        & serie_dependencia['ano'].between(*periodo)
    ]

    st.subheader("Total de matrículas")
    agregado = (
        filtrado2.groupby(['ano', 'nome_regiao_interm'], observed=True)['total_matriculas']
        .sum()
        .reset_index()
    )
    fig_evolucao = px.line(
        agregado, x='ano', y='total_matriculas', color='nome_regiao_interm', markers=True,
        labels={'ano': 'Ano', 'total_matriculas': 'Total de matrículas', 'nome_regiao_interm': 'Região'},
    )
    fig_evolucao.add_vrect(x0=2019.5, x1=2021.5, fillcolor="gray", opacity=0.12, line_width=0)
    st.plotly_chart(fig_evolucao, width='stretch')

    st.subheader("Matrículas em EAD (% do total)")
    if 'matriculas_ead' not in filtrado2.columns:
        st.info(
            "A série carregada não tem a coluna `matriculas_ead`. Regenere a série de "
            "matrículas por dependência (rode `python gerar_graficos.py`) para exibir este gráfico."
        )
    else:
        ead = (
            filtrado2.groupby(['ano', 'nome_regiao_interm'], observed=True)[['total_matriculas', 'matriculas_ead']]
            .sum(min_count=1)
            .reset_index()
        )
        ead['pct_ead'] = ead['matriculas_ead'] / ead['total_matriculas'] * 100
        fig_ead = px.line(
            ead, x='ano', y='pct_ead', color='nome_regiao_interm', markers=True,
            labels={'ano': 'Ano', 'pct_ead': 'Matrículas em EAD (%)', 'nome_regiao_interm': 'Região'},
        )
        fig_ead.add_vrect(x0=2019.5, x1=2021.5, fillcolor="gray", opacity=0.12, line_width=0)
        st.plotly_chart(fig_ead, width='stretch')
        st.caption(
            "Proporção calculada sobre o total das regiões e redes selecionadas. "
            "Anos sem informação de matrícula EAD aparecem como lacuna."
        )

# ---------------------------------------------------------------------------
# Aba 3 — Achados Estatísticos
# ---------------------------------------------------------------------------
with aba3:
    st.subheader("Matriz de correlações")
    st.dataframe(correlacoes, width='stretch', hide_index=True)

    st.subheader("Regressões (preditores significativos de I_rec)")
    st.dataframe(regressoes, width='stretch', hide_index=True)

    st.subheader("Dispersão por preditor")
    preditor_sel = st.selectbox("Escolha um preditor", correlacoes['preditor'].tolist())
    linha = correlacoes[correlacoes['preditor'] == preditor_sel].iloc[0]
    coluna_x, coluna_y = linha['variavel_x'], linha['variavel_y']

    if coluna_x not in indicadores.columns:
        st.warning(f"Coluna '{coluna_x}' não disponível nos dados carregados.")
    elif coluna_x == 'I_EAD' and coluna_y == 'I_imp':
        # Variavel com muitos zeros: um unico LOWESS e instavel; compara-se os
        # grupos (x = 0 e x > 0) e mostra-se a dispersao apenas de x > 0.
        dados_ead = indicadores[['I_EAD', 'I_imp']].dropna()
        zero = dados_ead[dados_ead['I_EAD'] == 0]
        pos = dados_ead[dados_ead['I_EAD'] > 0]
        grupos = pd.concat([
            pd.DataFrame({'grupo': f'I_EAD = 0 (n = {len(zero)})', 'I_imp': zero['I_imp']}),
            pd.DataFrame({'grupo': f'I_EAD > 0 (n = {len(pos)})', 'I_imp': pos['I_imp']}),
        ])
        col_a, col_b = st.columns([1, 1.6])
        with col_a:
            st.plotly_chart(
                px.box(grupos, x='grupo', y='I_imp', labels={'grupo': '', 'I_imp': 'I_imp (%)'},
                       title='(a) Comparação entre grupos'),
                width='stretch',
            )
        with col_b:
            fig_pos = px.scatter(
                pos, x='I_EAD', y='I_imp', opacity=0.5,
                trendline='lowess' if len(pos) >= 15 else None,
                labels={'I_EAD': 'I_EAD (%)', 'I_imp': 'I_imp (%)'},
                title='(b) Apenas municípios com I_EAD > 0',
            )
            st.plotly_chart(fig_pos, width='stretch')
        st.caption(
            f"Mediana de I_imp: {zero['I_imp'].median():.2f}% (I_EAD = 0, n = {len(zero)}) "
            f"contra {pos['I_imp'].median():.2f}% (I_EAD > 0, n = {len(pos)})."
        )
    elif coluna_y == 'I_imp':
        fig_disp = px.scatter(
            indicadores, x=coluna_x, y='I_imp', trendline='lowess',
            opacity=0.4, labels={coluna_x: coluna_x, 'I_imp': 'I_imp (%)'},
        )
        st.plotly_chart(fig_disp, width='stretch')
    else:
        # I_rec nao e limitado a [0, 100]: o logit usa I_rec/100 truncado em
        # [eps, 1 - eps]. Sao exibidos todos os municipios com perda; os que
        # ficam nas faixas extremas (I_rec <= 0% ou >= 100%) ganham cor propria.
        eps = 1e-4
        n_sem_perda = int((~indicadores['teve_perda'].astype(bool)).sum())
        dados_rec = indicadores.loc[indicadores['teve_perda'].astype(bool), [coluna_x, 'I_rec']].dropna().copy()
        dados_rec['logit_I_rec'] = logit(dados_rec['I_rec'])
        modelo = smf.ols(f'logit_I_rec ~ {coluna_x}', data=dados_rec).fit()

        pct = dados_rec['I_rec'] / 100.0
        dados_rec['faixa'] = np.where(
            pct >= 1 - eps, 'I_rec ≥ 100%', np.where(pct <= eps, 'I_rec ≤ 0%', '0% < I_rec < 100%')
        )
        rng = np.random.default_rng(42)
        extremo = dados_rec['faixa'] != '0% < I_rec < 100%'
        dados_rec['logit_exibido'] = dados_rec['logit_I_rec'] + np.where(
            extremo, rng.uniform(-0.35, 0.35, len(dados_rec)), 0.0
        )

        fig_disp = px.scatter(
            dados_rec, x=coluna_x, y='logit_exibido', color='faixa', opacity=0.5,
            color_discrete_map={'0% < I_rec < 100%': '#2c6e91', 'I_rec ≥ 100%': '#2e8b57', 'I_rec ≤ 0%': '#d9822b'},
            labels={coluna_x: coluna_x, 'logit_exibido': 'logit(I_rec)', 'faixa': ''},
        )
        x_linha = np.linspace(dados_rec[coluna_x].min(), dados_rec[coluna_x].max(), 100)
        y_linha = modelo.params['Intercept'] + modelo.params[coluna_x] * x_linha
        fig_disp.add_scatter(x=x_linha, y=y_linha, mode='lines', name='Reta ajustada',
                             line={'color': '#c0392b', 'width': 3})
        st.plotly_chart(fig_disp, width='stretch')

        contagem = dados_rec['faixa'].value_counts()
        st.caption(
            f"β₁ = {modelo.params[coluna_x]:.3f}  |  R² = {modelo.rsquared:.4f}  |  "
            f"p = {modelo.pvalues[coluna_x]:.2e}  |  "
            f"{int(contagem.get('I_rec ≥ 100%', 0))} municípios com I_rec ≥ 100%, "
            f"{int(contagem.get('I_rec ≤ 0%', 0))} com I_rec ≤ 0% e "
            f"{int(contagem.get('0% < I_rec < 100%', 0))} intermediários "
            f"(apenas municípios com perda, n = {len(dados_rec)}; {n_sem_perda} sem perda ficam fora). "
            f"Valores fora de (0%, 100%) foram truncados em ±{np.log((1 - eps) / eps):.2f} (ε = 10⁻⁴); "
            f"a magnitude de β₁ depende de ε (ver Seção 3.8.2 do TCC)."
        )

# ---------------------------------------------------------------------------
# Aba 4 — Mapas
# ---------------------------------------------------------------------------
COR_SEM_PERDA = '#9e9e9e'
OPCAO_SEM_PERDA = 'Municípios sem perda (%)'


@st.cache_data
def construir_mapa(indicador_mapa: str, assinatura):
    """Mapa por regiao intermediaria.

    - I_imp: media de todos os municipios.
    - I_rec: mediana apenas dos municipios com perda (teve_perda == True);
      o numero e a % de municipios sem perda (I_rec indefinido) aparecem no
      hover. Regioes sem nenhum municipio com perda ficam em cinza, com
      legenda propria.
    - Municipios sem perda (%): proporcao por regiao, em escala de cinza.
    """
    nomes_regiao = indicadores[['cod_regiao_interm', 'nome_regiao_interm']].drop_duplicates()
    sem_perda = (
        indicadores.assign(sem_perda=~indicadores['teve_perda'].astype(bool))
        .groupby('cod_regiao_interm', observed=True)
        .agg(n_municipios=('sem_perda', 'size'), n_sem_perda=('sem_perda', 'sum'))
        .reset_index()
    )
    sem_perda['pct_sem_perda'] = sem_perda['n_sem_perda'] / sem_perda['n_municipios'] * 100

    if indicador_mapa == OPCAO_SEM_PERDA:
        regional, coluna, escala, rotulo = sem_perda, 'pct_sem_perda', 'Greys', '% sem perda'
        meio = None
    elif indicador_mapa == 'I_imp':
        regional = indicadores.groupby('cod_regiao_interm', observed=True)['I_imp'].mean().reset_index()
        regional = regional.merge(sem_perda, on='cod_regiao_interm', how='right')
        coluna, escala, rotulo, meio = 'I_imp', 'RdYlGn', 'I_imp (média)', 0
    else:
        com_perda = indicadores[indicadores['teve_perda'].astype(bool)]
        regional = com_perda.groupby('cod_regiao_interm', observed=True)['I_rec'].median().reset_index()
        regional = regional.merge(sem_perda, on='cod_regiao_interm', how='right')
        coluna, escala, rotulo, meio = 'I_rec', 'RdYlGn', 'I_rec (mediana, com perda)', None
    regional = regional.merge(nomes_regiao, on='cod_regiao_interm', how='left')

    com_valor = regional[regional[coluna].notna()]
    fig_mapa = px.choropleth(
        com_valor, geojson=geojson, locations='cod_regiao_interm',
        featureidkey='properties.cod_regiao_interm',
        color=coluna, color_continuous_scale=escala,
        color_continuous_midpoint=meio,
        range_color=(0, com_valor[coluna].max()) if indicador_mapa == OPCAO_SEM_PERDA else None,
        hover_name='nome_regiao_interm',
        hover_data={'n_sem_perda': True, 'pct_sem_perda': ':.1f', 'cod_regiao_interm': False},
        labels={coluna: rotulo, 'n_sem_perda': 'Municípios sem perda', 'pct_sem_perda': '% sem perda'},
    )
    sem_valor = regional[regional[coluna].isna()]
    if not sem_valor.empty:
        fig_mapa.add_trace(go.Choropleth(
            geojson=geojson, locations=sem_valor['cod_regiao_interm'],
            featureidkey='properties.cod_regiao_interm', z=[0] * len(sem_valor),
            colorscale=[[0, COR_SEM_PERDA], [1, COR_SEM_PERDA]], showscale=False,
            text=sem_valor['nome_regiao_interm'], hoverinfo='text',
            name='Sem município com perda (I_rec indefinido)', showlegend=True,
        ))
    fig_mapa.update_geos(fitbounds="locations", visible=False)
    fig_mapa.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, height=600)
    return fig_mapa


with aba4:
    if geojson is None:
        st.warning(
            "Shapefile das Regiões Intermediárias não encontrado em "
            f"`{SHAPEFILE_REGIOES_PATH}`. Verifique se o arquivo foi baixado "
            "e colocado no caminho esperado (ver README)."
        )
    else:
        indicador_mapa = st.radio("Indicador", ["I_imp", "I_rec", OPCAO_SEM_PERDA], horizontal=True)
        st.plotly_chart(construir_mapa(indicador_mapa, assinatura_ouro()), width='stretch')
        if indicador_mapa != 'I_imp':
            n_sem = int((~indicadores['teve_perda'].astype(bool)).sum())
            st.caption(
                f"I_rec é definido apenas para os municípios com perda entre 2019 e 2021 "
                f"(n = {len(indicadores) - n_sem}). Os {n_sem} municípios sem perda "
                "(M2021 ≥ M2019) não entram na mediana; seu número e sua proporção por "
                "região aparecem ao passar o mouse e na opção "
                f"“{OPCAO_SEM_PERDA}”, em escala de cinza."
            )

# ---------------------------------------------------------------------------
# Aba 5 — Análise complementar (INSE 2019 e população em idade escolar)
# Lê apenas as saídas socioeconomico_* (analise_socioeconomica.py). Se elas
# não existirem, mostra um aviso e o restante do painel continua funcionando.
# ---------------------------------------------------------------------------
ARQUIVOS_SOCIO = {
    'correlacoes': 'socioeconomico_correlacoes.parquet',
    'parciais': 'socioeconomico_parciais.parquet',
    'municipios': 'socioeconomico_municipios.parquet',
}


@st.cache_data
def carregar_socioeconomico(assinatura):
    faltando = [a for a in ARQUIVOS_SOCIO.values() if not os.path.exists(os.path.join(OURO_DIR, a))]
    if faltando:
        return None, faltando
    return {n: pd.read_parquet(os.path.join(OURO_DIR, a)) for n, a in ARQUIVOS_SOCIO.items()}, []


def assinatura_socio():
    return tuple(
        os.path.getmtime(os.path.join(OURO_DIR, a)) if os.path.exists(os.path.join(OURO_DIR, a)) else 0.0
        for a in ARQUIVOS_SOCIO.values()
    )


ROTULOS_PREDITORES = {
    'ICT_2024': 'ICT 2024',
    'pct_urbana_2024': '% de escolas urbanas 2024',
    'pct_estadual_2024': '% de escolas estaduais 2024',
    'pct_banda_2024': '% de escolas com banda larga 2024',
}

with aba5:
    st.markdown(
        "Análise **complementar e exploratória**, que não altera os indicadores nem os resultados "
        "das demais abas (Apêndice D do TCC). Compara o $I_{imp}$ e o $I_{rec}$ com o nível "
        "socioeconômico (INSE 2019, Inep) e com a variação da população de 4 a 17 anos "
        "(estimativas do Ministério da Saúde/DATASUS). As relações são **associativas**, entre "
        "municípios, e não permitem inferência causal. A população é estimada e suavizada entre "
        "censos, e o valor de 2024 é uma extrapolação."
    )
    socio, faltando_socio = carregar_socioeconomico(assinatura_socio())
    if socio is None:
        st.warning(
            "Arquivos da análise complementar não encontrados em "
            f"`{OURO_DIR}`: {', '.join(faltando_socio)}. Rode `python analise_socioeconomica.py`."
        )
    else:
        st.subheader("Correlações de Spearman (Tabela 21 do Apêndice D)")
        cor = socio['correlacoes']
        tabela_cor = pd.DataFrame({
            'Par': cor['par'],
            'n': cor['n'],
            'ρ': cor['rho'].round(3),
            'IC 95%': [f"[{a:.3f}; {b:.3f}]" for a, b in zip(cor['ic_95_inferior'], cor['ic_95_superior'])],
            'p': cor['p_valor'].map(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.3f}"),
            'Verificação (fora da família)': ~cor['familia_bonferroni'].astype(bool),
        })
        st.dataframe(tabela_cor, width='stretch', hide_index=True)
        st.caption("Limiar de Bonferroni do apêndice: p < 0,05/18 ≈ 0,0028. "
                   "As linhas de verificação usam a faixa de 0 a 14 anos.")

        st.subheader("Correlações parciais do I_rec — exploratório (Tabela 22 do Apêndice D)")
        par = socio['parciais']
        if par.empty:
            st.info("Tabela de parciais indisponível.")
        else:
            def _celula(r, p):
                return f"{r:.3f} (p = {p:.2e})" if p < 0.001 else f"{r:.3f} (p = {p:.3f})"

            tabela_par = pd.DataFrame({
                'Preditor': par['preditor'].map(ROTULOS_PREDITORES).fillna(par['preditor']),
                'Sem controle': [_celula(r, p) for r, p in zip(par['rho_sem_controle'], par['p_sem_controle'])],
            })
            for i in (1, 2, 3):
                tabela_par[par[f'controle_{i}'].iloc[0]] = [
                    _celula(r, p) for r, p in zip(par[f'rho_parcial_{i}'], par[f'p_{i}'])
                ]
            st.dataframe(tabela_par, width='stretch', hide_index=True)
            st.caption(
                f"Exploratório: não substitui o modelo múltiplo, que segue como trabalho futuro. "
                f"Amostra comum de {int(par['n'].iloc[0])} municípios com perda; porte = matrículas de 2019."
            )

        st.subheader("Dispersões em postos percentuais (municípios com perda)")
        base = socio['municipios'].merge(
            indicadores[['cod_municipio', 'I_rec', 'teve_perda']], on='cod_municipio', how='left'
        )
        base = base[base['teve_perda'].astype(bool)]
        col_a, col_b = st.columns(2)
        for coluna_st, col_x, titulo, rotulo_x in [
            (col_a, 'inse_2019', '(a) INSE 2019', 'INSE 2019 (posto percentual)'),
            (col_b, 'var_pop_4_17_2021_2024', '(b) Variação da população de 4 a 17 anos',
             'Variação da pop. 4-17, 2021-2024 (posto percentual)'),
        ]:
            with coluna_st:
                if col_x not in base.columns:
                    st.info(f"Coluna '{col_x}' indisponível.")
                    continue
                d = base[[col_x, 'I_rec', 'nome_municipio']].dropna()
                d = d.assign(x=d[col_x].rank(pct=True) * 100, y=d['I_rec'].rank(pct=True) * 100)
                rho = d[col_x].corr(d['I_rec'], method='spearman')
                fig = px.scatter(
                    d, x='x', y='y', opacity=0.45, trendline='lowess', hover_name='nome_municipio',
                    labels={'x': rotulo_x, 'y': 'I_rec (posto percentual)'},
                    title=f"{titulo} — n = {len(d)}, ρ = {rho:.2f}",
                )
                fig.update_traces(marker={'color': '#2c6e91'}, selector={'mode': 'markers'})
                fig.update_traces(line={'color': '#c0392b', 'width': 3}, selector={'mode': 'lines'})
                fig.update_layout(xaxis_range=[0, 100], yaxis_range=[0, 100])
                st.plotly_chart(fig, width='stretch')
