"""Testes da analise complementar (src/socioeconomico.py) com dados
sinteticos: leitor .dbf, agregacao por faixa etaria, leitura tolerante a
arquivo ausente, juncao completa com NaN preservado e sinal das correlacoes.

Uso: python -m pytest
"""

import struct
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.socioeconomico import (
    agregar_faixa_etaria,
    carregar_inse,
    carregar_populacao_escolar,
    correlacao_parcial_postos,
    correlacoes_bivariadas,
    ler_dbf,
    ler_populacao_zip,
    montar_base,
)

CAMPOS_POP = [('COD_MUN', 'C', 7), ('ANO', 'C', 4), ('SEXO', 'C', 4), ('IDADE', 'C', 3), ('POP', 'N', 9)]


def _gerar_dbf(campos, registros, apagados=()):
    """Monta um .dbf (dBase III) minimo em memoria."""
    tam_registro = 1 + sum(c[2] for c in campos)
    tam_cabecalho = 32 + 32 * len(campos) + 1
    cab = struct.pack('<B3BIHH20x', 0x03, 25, 1, 1, len(registros), tam_cabecalho, tam_registro)
    descritores = b''
    for nome, tipo, tam in campos:
        descritores += struct.pack('<11sc4xB15x', nome.encode('ascii'), tipo.encode('ascii'), tam)
    corpo = b''
    for i, reg in enumerate(registros):
        corpo += b'*' if i in apagados else b' '
        for (_, tipo, tam), valor in zip(campos, reg):
            txt = str(valor)
            corpo += (txt.rjust(tam) if tipo == 'N' else txt.ljust(tam)).encode('latin-1')
    return cab + descritores + b'\r' + corpo + b'\x1a'


def _registros_pop(ano=2019):
    regs = []
    for cod, base in (('3100104', 10), ('3100203', 20), ('3500105', 1000)):  # o ultimo e de SP
        for sexo in ('1', '2'):
            for idade in range(0, 81):
                regs.append((cod, str(ano), sexo, f'{idade:03d}', base))
    return regs


# --- leitor .dbf e populacao ---------------------------------------------------

def test_ler_dbf_campos_tipos_e_apagados():
    regs = [('3100104', '2019', '1', '004', 7), ('3100104', '2019', '2', '005', 9), ('3100203', '2019', '1', '010', 3)]
    df = ler_dbf(_gerar_dbf(CAMPOS_POP, regs, apagados={1}))
    assert list(df.columns) == ['COD_MUN', 'ANO', 'SEXO', 'IDADE', 'POP']
    assert len(df) == 2                          # registro apagado descartado
    assert df['POP'].tolist() == [7, 3]
    assert pd.api.types.is_numeric_dtype(df['POP'])
    assert df['COD_MUN'].tolist() == ['3100104', '3100203']


def test_ler_populacao_zip(tmp_path):
    caminho = tmp_path / 'POPSBR19.zip'
    with zipfile.ZipFile(caminho, 'w') as z:
        z.writestr('pop19.dbf', _gerar_dbf(CAMPOS_POP, _registros_pop()))
    df = ler_populacao_zip(str(caminho))
    assert len(df) == 3 * 2 * 81


def test_agregacao_por_faixa_etaria_so_mg_e_limites_inclusivos():
    pop = ler_dbf(_gerar_dbf(CAMPOS_POP, _registros_pop()))
    s = agregar_faixa_etaria(pop, 4, 17)
    assert set(s.index) == {3100104, 3100203}    # municipio de SP excluido
    assert s.loc[3100104] == 10 * 2 * 14          # 14 idades (4..17), 2 sexos
    assert s.loc[3100203] == 20 * 2 * 14
    assert agregar_faixa_etaria(pop, 0, 14).loc[3100104] == 10 * 2 * 15


# --- leitura tolerante ----------------------------------------------------------

def test_inse_arquivo_ausente(tmp_path, capsys):
    assert carregar_inse(str(tmp_path / 'nao_existe.xlsx')) is None
    assert 'AVISO' in capsys.readouterr().out


def test_populacao_arquivos_ausentes(tmp_path, capsys):
    assert carregar_populacao_escolar(str(tmp_path), anos=[2019, 2021]) is None
    assert capsys.readouterr().out.count('AVISO') == 2


def test_carregar_inse_estrato_total(tmp_path):
    cab = ['CO_UF', 'NOME_UF', 'CO_MUNICIPIO*', 'NOME_MUNICIPIO', 'TP_TIPO_REDE',
           'TP_LOCALIZACAO', 'QTD_ALUNOS_INSE', 'MEDIA_INSE**']
    linhas = [
        ['* nota'] + [None] * 7,
        ['** nota'] + [None] * 7,
        cab,
        [31, 'MG', 3100104, 'A', 0, 0, 100, 4.5],
        [31, 'MG', 3100104, 'A', 2, 0, 60, 4.4],     # outro estrato: ignorado
        [31, 'MG', 3100203, 'B', 0, 1, 80, 5.0],     # so urbana: ignorado
        [35, 'SP', 3500105, 'C', 0, 0, 900, 5.5],    # outra UF
    ]
    caminho = tmp_path / 'inse.xlsx'
    pd.DataFrame(linhas).to_excel(caminho, header=False, index=False)
    inse = carregar_inse(str(caminho))
    assert inse['cod_municipio'].tolist() == [3100104]
    assert inse['inse_2019'].tolist() == [4.5]


# --- juncao ----------------------------------------------------------------------

@pytest.fixture
def indicadores():
    return pd.DataFrame({
        'cod_municipio': [1, 2, 3, 4],
        'nome_municipio': list('ABCD'),
        'nome_regiao_interm': ['R1', 'R1', 'R2', 'R2'],
        'M2019': [100, 200, 300, 400],
        'teve_perda': [True, True, False, True],
        'I_imp': [-10.0, -5.0, 2.0, -1.0],
        'I_rec': [50.0, -20.0, np.nan, 120.0],
    })


def test_juncao_completa_e_nan_do_inse_preservado(indicadores):
    inse = pd.DataFrame({'cod_municipio': [1, 2, 4], 'inse_2019': [4.1, 4.5, 5.0], 'n_alunos_inse': [10, 20, 30]})
    pop = pd.DataFrame({'cod_municipio': [1, 2, 3, 4],
                        'pop_4_17_2021': [100, 100, 100, 100], 'pop_4_17_2024': [90, 110, 100, 120]})
    base = montar_base(indicadores, inse, pop, None)
    assert len(base) == 4
    assert base['cod_municipio'].tolist() == [1, 2, 3, 4]
    assert np.isnan(base.loc[base['cod_municipio'] == 3, 'inse_2019']).all()
    assert base['var_pop_4_17_2021_2024'].tolist() == pytest.approx([-10.0, 10.0, 0.0, 20.0])
    assert np.isnan(base.loc[2, 'I_rec'])       # I_rec do sem perda continua NaN


def test_juncao_sem_fontes_externas_mantem_indicadores(indicadores):
    base = montar_base(indicadores, None, None, None)
    assert len(base) == 4
    assert 'inse_2019' not in base.columns


# --- correlacoes -----------------------------------------------------------------

def test_sinal_do_spearman_e_restricao_a_municipios_com_perda():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    df = pd.DataFrame({
        'cod_municipio': range(n), 'inse_2019': x,
        'I_imp': -x + rng.normal(scale=0.1, size=n),   # sinal negativo montado
        'I_rec': x + rng.normal(scale=0.1, size=n),    # sinal positivo montado
        'teve_perda': [True] * 40 + [False] * 20,
    })
    pares = [('inse x I_imp', 'inse_2019', 'I_imp', True), ('inse x I_rec', 'inse_2019', 'I_rec', True)]
    r = correlacoes_bivariadas(df, pares).set_index('par')
    assert r.loc['inse x I_imp', 'rho'] < -0.9 and r.loc['inse x I_imp', 'n'] == 60
    assert r.loc['inse x I_rec', 'rho'] > 0.9 and r.loc['inse x I_rec', 'n'] == 40
    assert r.loc['inse x I_rec', 'ic_95_inferior'] <= r.loc['inse x I_rec', 'rho'] <= r.loc['inse x I_rec', 'ic_95_superior']


def test_parcial_some_quando_a_associacao_vem_do_controle():
    rng = np.random.default_rng(1)
    z = pd.Series(rng.normal(size=500))
    a = z + pd.Series(rng.normal(scale=0.3, size=500))
    b = z + pd.Series(rng.normal(scale=0.3, size=500))
    assert a.corr(b, method='spearman') > 0.8
    # em postos a remocao nao e exata (relacao posto-valor nao linear), mas cai de > 0,8 para perto de 0
    assert abs(correlacao_parcial_postos(a, b, [z])['rho_parcial']) < 0.2


def test_parcial_mantem_sinal_de_efeito_proprio():
    rng = np.random.default_rng(2)
    z = pd.Series(rng.normal(size=500))
    a = pd.Series(rng.normal(size=500))
    b = a + z + pd.Series(rng.normal(scale=0.3, size=500))
    res = correlacao_parcial_postos(a, b, [z])
    assert res['rho_parcial'] > 0.5 and res['p_valor'] < 0.001
