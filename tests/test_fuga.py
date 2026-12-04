"""Protocolo: partición por paciente sin fugas, y el código de datos nunca carga 'prueba' para entrenar."""
import os
import pandas as pd
import pytest
from petld import config as C
from petld import datos as U

pytestmark = pytest.mark.skipif(not os.path.exists(C.DIVISION_CSV), reason='falta division.csv')


def test_grupos_disjuntos_por_paciente():
    div = pd.read_csv(C.DIVISION_CSV)
    g = {k: set(v['paciente']) for k, v in div.groupby('grupo')}
    assert set(g) == {'entrenamiento', 'validacion', 'prueba'}
    assert not (g['entrenamiento'] & g['validacion'])
    assert not (g['entrenamiento'] & g['prueba'])
    assert not (g['validacion'] & g['prueba'])


def test_tamanos_de_los_grupos():
    div = pd.read_csv(C.DIVISION_CSV)
    assert div['grupo'].value_counts().to_dict() == {'entrenamiento': 434, 'validacion': 109, 'prueba': 91}


def test_cargar_grupo_rechaza_prueba():
    div = pd.read_csv(C.DIVISION_CSV)
    with pytest.raises(AssertionError):
        U.cargar_grupo(div, 'prueba')
