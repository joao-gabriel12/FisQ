import numpy as np
from scipy.stats import linregress


# Constantes
R = 0.08206  # constante dos gases ideais (L·atm/(mol·K))
T = 300      # temperatura (K)


def realizar_regressao(pressao, densidade):
    """Realiza regressao linear de densidade vs pressao.

    Retorna o coeficiente angular, a intersecao e o coeficiente de
    determinacao (R**2).
    """
    coeficiente_angular, intersecao, r, *_ = linregress(pressao, densidade)
    return coeficiente_angular, intersecao, r ** 2


def calcular_massa_molar(coeficiente_angular, R=R, T=T):
    """Calcula a massa molar (em g/mol) a partir do coeficiente angular
    da regressao linear.

    M = coeficiente_angular * R * 0.001 * T * 1000
    """
    R_m3 = R * 0.001
    M = coeficiente_angular * R_m3 * T
    M_g = M * 1000
    return M_g


def calcular_massa_atomica(massa_molar, atomicidade=2):
    """Calcula a massa atomica a partir da massa molar e da atomicidade
    da molecula.
    """
    return massa_molar / atomicidade


def obter_dados_experimentais():
    """Retorna os arrays de pressao e densidade usados no experimento."""
    pressao = np.array([0.01, 0.51, 1.01, 1.51, 2.01, 2.51, 3.01])
    densidade = np.array([0.01138, 0.58041, 1.1495, 1.7188, 2.2881, 2.8576, 3.4271])
    return pressao, densidade


def calcular_reta_ajustada(pressao, coeficiente_angular, intersecao):
    """Retorna os valores da reta ajustada para os pontos de pressao fornecidos."""
    return coeficiente_angular * pressao + intersecao
