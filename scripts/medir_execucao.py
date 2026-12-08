"""Mede o tempo de execucao e o pico de memoria do pipeline (main.py).

Executa o mesmo fluxo de main.executar_sistema(), envolvendo as funcoes de
cada etapa com um cronometro. O pico de memoria e o do processo inteiro
(peak working set no Windows; ru_maxrss no Linux/macOS), lido ao fim de
cada etapa. Com os CSVs ja presentes na camada Bronze, o download e pulado,
de modo que a medicao cobre transformacao, carga, indicadores e estatistica.

Uso (na raiz do projeto):
    python scripts/medir_execucao.py

Saida: data/ouro/desempenho_execucao.csv
"""

import os
import platform
import sys
import time
from collections import defaultdict

import pandas as pd
import psutil

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import main  # noqa: E402
from src.config import OURO_DIR  # noqa: E402

ETAPAS = {
    'baixar_e_extrair_dados': 'Extração (verificação da Bronze)',
    'transformar_dados': 'Transformação (Bronze para Prata)',
    'salvar_camada_prata': 'Carga da Prata (Parquet)',
    'gerar_indicadores_ouro': 'Indicadores municipais (Ouro)',
    'executar_e_salvar_analise_estatistica': 'Análise estatística (Ouro)',
}

tempos = defaultdict(float)
chamadas = defaultdict(int)


def pico_memoria_mb() -> float:
    info = psutil.Process().memory_info()
    pico = getattr(info, 'peak_wset', None)
    if pico is None:  # Linux/macOS
        import resource
        pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        pico = pico if sys.platform == 'darwin' else pico * 1024
    return pico / 2**20


def cronometrar(nome, funcao):
    def envolvida(*args, **kwargs):
        inicio = time.perf_counter()
        try:
            return funcao(*args, **kwargs)
        finally:
            tempos[nome] += time.perf_counter() - inicio
            chamadas[nome] += 1
    return envolvida


for nome in ETAPAS:
    setattr(main, nome, cronometrar(nome, getattr(main, nome)))

inicio_total = time.perf_counter()
main.executar_sistema()
total = time.perf_counter() - inicio_total

linhas = [{'etapa': ETAPAS[n], 'chamadas': chamadas[n], 'tempo_s': round(tempos[n], 1)} for n in ETAPAS]
linhas.append({'etapa': 'Total', 'chamadas': 1, 'tempo_s': round(total, 1)})
resultado = pd.DataFrame(linhas)
resultado['pico_memoria_processo_mb'] = round(pico_memoria_mb(), 0)
resultado['cpu'] = platform.processor()
resultado['nucleos_logicos'] = psutil.cpu_count()
resultado['ram_total_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
resultado['sistema'] = f"{platform.system()} {platform.release()}"
resultado['python'] = platform.python_version()

saida = os.path.join(OURO_DIR, 'desempenho_execucao.csv')
resultado.to_csv(saida, index=False)
print(resultado.to_string(index=False))
print(f"\nSalvo em {saida}")
