"""
Analise complementar e exploratoria: nivel socioeconomico (INSE 2019) e
populacao em idade escolar (estimativas RIPSA/Ministerio da Saude).

Nao altera nenhum indicador nem nenhuma saida existente da camada Ouro.
Le a tabela indicadores_municipios ja gerada, anexa duas fontes externas e
grava saidas novas com o prefixo `socioeconomico_`.

Fontes (arquivos nos formatos originais, em data/externos/):
- INSE_2019_MUNICIPIOS.xlsx (INEP, Saeb 2019). Usa o estrato total
  (TP_TIPO_REDE = 0, TP_LOCALIZACAO = 0) e a coluna MEDIA_INSE.
- populacao_residente/POPSBRaa.zip (DATASUS, estimativas por municipio,
  sexo e idade simples, 2000-2024). Cada zip contem um .dbf, lido aqui por
  um leitor proprio, sem dependencia nova.

Como o I_ERE, a leitura e tolerante a arquivo ausente: um aviso e impresso
e as analises que dependem daquela fonte sao puladas.
"""

import io
import os
import struct
import zipfile

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.config import CO_UF_MG, DATA_DIR
from src.stats import ALPHA, bootstrap_ic_correlacao, restringir_a_municipios_com_perda

DIR_EXTERNOS = os.path.join(DATA_DIR, 'externos')
INSE_ARQUIVO = os.path.join(DIR_EXTERNOS, 'INSE_2019_MUNICIPIOS.xlsx')
INSE_LINHA_CABECALHO = 2  # 0-indexed: as duas primeiras linhas sao notas
POPULACAO_DIR = os.path.join(DIR_EXTERNOS, 'populacao_residente')
ANOS_POPULACAO = [2017, 2019, 2021, 2024]
FAIXAS_ETARIAS = {'4_17': (4, 17), '0_14': (0, 14)}  # 0-14 apenas como verificacao

PREDITORES_PARCIAIS = ['ICT_2024', 'pct_urbana_2024', 'pct_estadual_2024', 'pct_banda_2024']
CONTROLES_PARCIAIS = {
    'INSE': ['inse_2019'],
    'INSE + porte': ['inse_2019', 'log_m2019'],
    'INSE + var. pop. 4-17 (2021-2024) + porte': ['inse_2019', 'var_pop_4_17_2021_2024', 'log_m2019'],
}

# Pares bivariados: (rotulo, x, y, entra na familia de Bonferroni do apendice)
PARES_BIVARIADOS = [
    ('INSE 2019 x I_imp', 'inse_2019', 'I_imp', True),
    ('INSE 2019 x I_rec', 'inse_2019', 'I_rec', True),
    ('INSE 2019 x ICT 2024', 'inse_2019', 'ICT_2024', True),
    ('INSE 2019 x % urbana 2024', 'inse_2019', 'pct_urbana_2024', True),
    ('Var. pop. 4-17 (2021-2024) x I_rec', 'var_pop_4_17_2021_2024', 'I_rec', True),
    ('Var. pop. 4-17 (2017-2019) x var. matriculas (2017-2019)',
     'var_pop_4_17_2017_2019', 'var_matriculas_2017_2019', True),
    # Verificacao com a faixa 0-14 (fora da familia de testes)
    ('Var. pop. 0-14 (2021-2024) x I_rec', 'var_pop_0_14_2021_2024', 'I_rec', False),
    ('Var. pop. 0-14 (2017-2019) x var. matriculas (2017-2019)',
     'var_pop_0_14_2017_2019', 'var_matriculas_2017_2019', False),
]
# Familia do apendice: correlacoes bivariadas inferenciais + tabela de parciais.
N_TESTES_APENDICE = sum(p[3] for p in PARES_BIVARIADOS) + len(PREDITORES_PARCIAIS) * len(CONTROLES_PARCIAIS)
ALPHA_BONFERRONI_APENDICE = ALPHA / N_TESTES_APENDICE


# ---------------------------------------------------------------------------
# Leitura das fontes
# ---------------------------------------------------------------------------
def ler_dbf(fonte) -> pd.DataFrame:
    """Le um arquivo dBase (.dbf) a partir de um caminho, de bytes ou de um
    objeto binario. Campos 'N'/'F' viram numericos; os demais, texto.
    Registros marcados como apagados ('*') sao descartados."""
    if isinstance(fonte, (bytes, bytearray)):
        dados = bytes(fonte)
    elif hasattr(fonte, 'read'):
        dados = fonte.read()
    else:
        with open(fonte, 'rb') as f:
            dados = f.read()

    n_registros, tam_cabecalho, tam_registro = struct.unpack('<IHH', dados[4:12])
    campos, pos = [], 32
    while dados[pos] != 0x0D:
        desc = dados[pos:pos + 32]
        nome = desc[:11].split(b'\x00')[0].decode('ascii')
        campos.append((nome, chr(desc[11]), desc[16]))
        pos += 32

    tipo = np.dtype({
        'names': ['_apagado'] + [c[0] for c in campos],
        'formats': ['S1'] + [f'S{c[2]}' for c in campos],
        'offsets': [0] + list(np.cumsum([1] + [c[2] for c in campos])[:-1]),
        'itemsize': tam_registro,
    })
    registros = np.frombuffer(dados, dtype=tipo, count=n_registros, offset=tam_cabecalho)
    registros = registros[registros['_apagado'] != b'*']

    df = pd.DataFrame({
        nome: pd.Series(registros[nome]).str.decode('latin-1').str.strip() for nome, _, _ in campos
    })
    for nome, tipo_campo, _ in campos:
        if tipo_campo in ('N', 'F'):
            df[nome] = pd.to_numeric(df[nome], errors='coerce')
    return df


def ler_populacao_zip(caminho_zip: str) -> pd.DataFrame:
    """Le o unico .dbf contido em um POPSBRaa.zip do DATASUS."""
    with zipfile.ZipFile(caminho_zip) as z:
        nomes = [n for n in z.namelist() if n.lower().endswith('.dbf')]
        if len(nomes) != 1:
            raise ValueError(f'{caminho_zip}: esperado 1 arquivo .dbf, encontrado {nomes}')
        return ler_dbf(io.BytesIO(z.read(nomes[0])))


def agregar_faixa_etaria(pop: pd.DataFrame, idade_min: int, idade_max: int) -> pd.Series:
    """Soma a populacao (ambos os sexos) entre idade_min e idade_max,
    inclusive, por municipio de MG. Espera as colunas COD_MUN, IDADE, POP."""
    cod = pop['COD_MUN'].astype(str)
    idade = pd.to_numeric(pop['IDADE'], errors='coerce')
    mascara = cod.str.startswith(str(CO_UF_MG)) & idade.between(idade_min, idade_max)
    soma = pop.loc[mascara].groupby(cod[mascara].astype('int64'))['POP'].sum()
    soma.index.name = 'cod_municipio'
    return soma


def carregar_populacao_escolar(diretorio: str = POPULACAO_DIR, anos=ANOS_POPULACAO) -> pd.DataFrame | None:
    """Populacao de 4-17 e de 0-14 anos por municipio de MG nos anos pedidos.
    Ano sem arquivo: aviso e colunas ausentes. Nenhum ano: devolve None."""
    colunas = {}
    for ano in anos:
        caminho = os.path.join(diretorio, f'POPSBR{ano % 100:02d}.zip')
        if not os.path.exists(caminho):
            print(f"AVISO: {caminho} nao encontrado -- populacao de {ano} nao sera usada.")
            continue
        pop = ler_populacao_zip(caminho)
        for faixa, (ini, fim) in FAIXAS_ETARIAS.items():
            colunas[f'pop_{faixa}_{ano}'] = agregar_faixa_etaria(pop, ini, fim)
    if not colunas:
        return None
    return pd.DataFrame(colunas).reset_index()


def carregar_inse(caminho: str = INSE_ARQUIVO) -> pd.DataFrame | None:
    """INSE 2019 por municipio de MG, estrato total (todas as redes, urbana e
    rural). Arquivo ausente: aviso e None."""
    if not os.path.exists(caminho):
        print(f"AVISO: {caminho} nao encontrado -- INSE nao sera usado nesta execucao.")
        return None
    df = pd.read_excel(caminho, sheet_name=0, header=INSE_LINHA_CABECALHO)
    df.columns = [str(c).replace('*', '').strip() for c in df.columns]
    df = df[(df['CO_UF'] == CO_UF_MG) & (df['TP_TIPO_REDE'] == 0) & (df['TP_LOCALIZACAO'] == 0)]
    if not df['CO_MUNICIPIO'].is_unique:
        raise ValueError('INSE: municipio repetido no estrato total.')
    return pd.DataFrame({
        'cod_municipio': df['CO_MUNICIPIO'].astype('int64'),
        'inse_2019': pd.to_numeric(df['MEDIA_INSE'], errors='coerce'),
        'n_alunos_inse': pd.to_numeric(df['QTD_ALUNOS_INSE'], errors='coerce'),
    })


def matriculas_por_ano(serie_dependencia: pd.DataFrame) -> pd.DataFrame:
    """Total de matriculas por municipio e ano (soma das dependencias) a partir
    da serie da camada Ouro (serie_matriculas_dependencia)."""
    m = serie_dependencia.groupby(['cod_municipio', 'ano'])['total_matriculas'].sum().unstack()
    m.columns = [f'M{int(a)}_serie' for a in m.columns]
    return m.reset_index()


# ---------------------------------------------------------------------------
# Montagem da base
# ---------------------------------------------------------------------------
def _variacao_pct(inicial: pd.Series, final: pd.Series) -> pd.Series:
    return (final - inicial) / inicial * 100


def montar_base(indicadores: pd.DataFrame, inse: pd.DataFrame | None,
                populacao: pd.DataFrame | None, matriculas: pd.DataFrame | None) -> pd.DataFrame:
    """Junta as fontes externas a tabela de indicadores por cod_municipio
    (left join: os 853 municipios sao mantidos; ausencias ficam NaN)."""
    base = indicadores.copy()
    base['cod_municipio'] = base['cod_municipio'].astype('int64')
    for extra in (inse, populacao, matriculas):
        if extra is not None:
            extra = extra.copy()
            extra['cod_municipio'] = extra['cod_municipio'].astype('int64')
            base = base.merge(extra, on='cod_municipio', how='left', validate='one_to_one')
    if len(base) != len(indicadores):
        raise ValueError('A juncao alterou o numero de municipios.')

    base['log_m2019'] = np.log(base['M2019'])
    for faixa in FAIXAS_ETARIAS:
        for ini, fim in ((2017, 2019), (2021, 2024)):
            a, b = f'pop_{faixa}_{ini}', f'pop_{faixa}_{fim}'
            if {a, b}.issubset(base.columns):
                base[f'var_pop_{faixa}_{ini}_{fim}'] = _variacao_pct(base[a], base[b])
    if {'M2017_serie', 'M2019_serie'}.issubset(base.columns):
        base['var_matriculas_2017_2019'] = _variacao_pct(base['M2017_serie'], base['M2019_serie'])
    return base


# ---------------------------------------------------------------------------
# Estatistica
# ---------------------------------------------------------------------------
def spearman_bootstrap(x: pd.Series, y: pd.Series) -> dict:
    """Spearman com IC 95% por bootstrap (1.000 reamostras, seed 42, mesma
    rotina da analise principal)."""
    xa, ya = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    r, p = scipy_stats.spearmanr(xa, ya)
    ic_inf, ic_sup = bootstrap_ic_correlacao(xa, ya, 'spearman')
    return {'n': len(xa), 'rho': float(r), 'ic_95_inferior': ic_inf, 'ic_95_superior': ic_sup, 'p_valor': float(p)}


def correlacoes_bivariadas(base: pd.DataFrame, pares=PARES_BIVARIADOS) -> pd.DataFrame:
    linhas = []
    for rotulo, x, y, na_familia in pares:
        if x not in base.columns or y not in base.columns:
            print(f"AVISO: '{rotulo}' pulado (coluna ausente).")
            continue
        d = restringir_a_municipios_com_perda(base, y)[[x, y]].dropna()
        res = spearman_bootstrap(d[x], d[y])
        linhas.append({
            'par': rotulo, 'x': x, 'y': y, **res, 'familia_bonferroni': na_familia,
            'significativo_bonferroni': bool(na_familia and res['p_valor'] < ALPHA_BONFERRONI_APENDICE),
        })
    return pd.DataFrame(linhas)


def correlacao_parcial_postos(a: pd.Series, b: pd.Series, controles: list[pd.Series]) -> dict:
    """Correlacao parcial de Spearman: correlacao entre os residuos dos postos
    de a e de b apos regressao linear nos postos dos controles. p pela
    distribuicao t com n - 2 - k graus de liberdade."""
    ra = a.rank().to_numpy(dtype=float)
    rb = b.rank().to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(ra))] + [c.rank().to_numpy(dtype=float) for c in controles])
    ea = ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    eb = rb - X @ np.linalg.lstsq(X, rb, rcond=None)[0]
    r = float(np.corrcoef(ea, eb)[0, 1])
    n, k = len(ra), len(controles)
    gl = n - 2 - k
    t = r * np.sqrt(gl / (1 - r ** 2))
    return {'n': n, 'rho_parcial': r, 'p_valor': float(2 * scipy_stats.t.sf(abs(t), gl))}


def parciais_i_rec(base: pd.DataFrame) -> pd.DataFrame:
    """Tabela exploratoria: Spearman sem controle e parciais do I_rec para os
    quatro preditores da analise principal. Amostra comum: municipios com
    perda e com todas as variaveis de controle disponiveis."""
    necessarias = set(PREDITORES_PARCIAIS) | {c for cs in CONTROLES_PARCIAIS.values() for c in cs}
    if not necessarias.issubset(base.columns):
        print("AVISO: correlacoes parciais puladas (INSE ou populacao ausente).")
        return pd.DataFrame()
    d = restringir_a_municipios_com_perda(base, 'I_rec')
    d = d[['I_rec'] + sorted(necessarias)].dropna()
    linhas = []
    for x in PREDITORES_PARCIAIS:
        r0, p0 = scipy_stats.spearmanr(d[x], d['I_rec'])
        linha = {'preditor': x, 'n': len(d), 'rho_sem_controle': float(r0), 'p_sem_controle': float(p0)}
        for i, (nome, ctrl) in enumerate(CONTROLES_PARCIAIS.items(), start=1):
            res = correlacao_parcial_postos(d[x], d['I_rec'], [d[c] for c in ctrl])
            linha[f'controle_{i}'] = nome
            linha[f'rho_parcial_{i}'] = res['rho_parcial']
            linha[f'p_{i}'] = res['p_valor']
            linha[f'significativo_bonferroni_{i}'] = res['p_valor'] < ALPHA_BONFERRONI_APENDICE
        linhas.append(linha)
    return pd.DataFrame(linhas)


def resumo_regional(base: pd.DataFrame) -> pd.DataFrame:
    """Mediana do INSE (municipios com INSE) e mediana do I_rec (municipios
    com perda) por regiao intermediaria. Descritivo."""
    if 'inse_2019' not in base.columns:
        return pd.DataFrame()
    g = base.groupby('nome_regiao_interm').agg(
        n_municipios=('cod_municipio', 'size'),
        n_com_inse=('inse_2019', 'count'),
        inse_mediano=('inse_2019', 'median'),
    )
    com_perda = restringir_a_municipios_com_perda(base, 'I_rec')
    g['n_com_perda'] = com_perda.groupby('nome_regiao_interm').size()
    g['i_rec_mediano'] = com_perda.groupby('nome_regiao_interm')['I_rec'].median()
    return g.sort_values('inse_mediano').reset_index()


def totais_estaduais(base: pd.DataFrame) -> pd.DataFrame:
    """Totais estaduais de matriculas e de populacao por ano e variacoes."""
    linhas = []
    for ano in ANOS_POPULACAO:
        linha = {'ano': ano}
        if f'M{ano}_serie' in base.columns:
            linha['matriculas'] = base[f'M{ano}_serie'].sum()
        for faixa in FAIXAS_ETARIAS:
            col = f'pop_{faixa}_{ano}'
            if col in base.columns:
                linha[f'pop_{faixa}'] = base[col].sum()
        linhas.append(linha)
    t = pd.DataFrame(linhas).set_index('ano')
    variacoes = []
    for ini, fim in ((2017, 2019), (2019, 2021), (2021, 2024)):
        if ini in t.index and fim in t.index:
            v = (t.loc[fim] - t.loc[ini]) / t.loc[ini] * 100
            variacoes.append({'periodo': f'{ini}-{fim}', **{f'var_pct_{c}': v[c] for c in t.columns}})
    return pd.concat([t.reset_index().assign(tipo='total'),
                      pd.DataFrame(variacoes).assign(tipo='variacao_pct')], ignore_index=True)


def municipios_sem_inse(base: pd.DataFrame) -> pd.DataFrame:
    if 'inse_2019' not in base.columns:
        return pd.DataFrame()
    q = pd.qcut(base['M2019'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    falta = base['inse_2019'].isna()
    return pd.DataFrame({
        'cod_municipio': base.loc[falta, 'cod_municipio'],
        'nome_municipio': base.loc[falta, 'nome_municipio'],
        'nome_regiao_interm': base.loc[falta, 'nome_regiao_interm'],
        'M2019': base.loc[falta, 'M2019'],
        'quartil_M2019': q[falta].astype(str),
        'teve_perda': base.loc[falta, 'teve_perda'],
    }).reset_index(drop=True)


COLUNAS_SAIDA_MUNICIPIOS = (
    ['cod_municipio', 'nome_municipio', 'nome_regiao_interm', 'inse_2019', 'n_alunos_inse']
    + [f'pop_{f}_{a}' for f in FAIXAS_ETARIAS for a in ANOS_POPULACAO]
    + [f'var_pop_{f}_{i}_{j}' for f in FAIXAS_ETARIAS for i, j in ((2017, 2019), (2021, 2024))]
    + ['M2017_serie', 'M2019_serie', 'var_matriculas_2017_2019']
)


def executar_analise_socioeconomica(indicadores: pd.DataFrame, serie_dependencia: pd.DataFrame | None,
                                    inse: pd.DataFrame | None = None,
                                    populacao: pd.DataFrame | None = None) -> dict:
    matriculas = matriculas_por_ano(serie_dependencia) if serie_dependencia is not None else None
    base = montar_base(indicadores, inse, populacao, matriculas)
    if {'M2019_serie', 'M2019'}.issubset(base.columns):
        divergentes = int((base['M2019_serie'] != base['M2019']).sum())
        if divergentes:
            print(f"AVISO: M2019 da serie difere da tabela de indicadores em {divergentes} municipios.")
    return {
        'base': base,
        'municipios': base[[c for c in COLUNAS_SAIDA_MUNICIPIOS if c in base.columns]],
        'correlacoes': correlacoes_bivariadas(base),
        'parciais': parciais_i_rec(base),
        'regioes': resumo_regional(base),
        'estado': totais_estaduais(base),
        'sem_inse': municipios_sem_inse(base),
    }


def executar_e_salvar_analise_socioeconomica(indicadores: pd.DataFrame,
                                             serie_dependencia: pd.DataFrame | None) -> dict:
    from src.load import salvar_camada_ouro
    resultado = executar_analise_socioeconomica(
        indicadores, serie_dependencia, inse=carregar_inse(), populacao=carregar_populacao_escolar())
    for chave in ('municipios', 'correlacoes', 'parciais', 'regioes', 'estado', 'sem_inse'):
        if not resultado[chave].empty:
            salvar_camada_ouro(resultado[chave], f'socioeconomico_{chave}')
    return resultado
