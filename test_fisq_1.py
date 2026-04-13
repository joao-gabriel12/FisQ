import numpy as np
import pytest

from fisq_1 import (
    R,
    T,
    calcular_massa_atomica,
    calcular_massa_molar,
    calcular_reta_ajustada,
    obter_dados_experimentais,
    realizar_regressao,
)


class TestObterDadosExperimentais:
    def test_retorna_dois_arrays(self):
        pressao, densidade = obter_dados_experimentais()
        assert isinstance(pressao, np.ndarray)
        assert isinstance(densidade, np.ndarray)

    def test_mesmo_tamanho(self):
        pressao, densidade = obter_dados_experimentais()
        assert len(pressao) == len(densidade)

    def test_tamanho_esperado(self):
        pressao, densidade = obter_dados_experimentais()
        assert len(pressao) == 7

    def test_valores_pressao(self):
        pressao, _ = obter_dados_experimentais()
        esperado = np.array([0.01, 0.51, 1.01, 1.51, 2.01, 2.51, 3.01])
        np.testing.assert_array_almost_equal(pressao, esperado)

    def test_valores_densidade(self):
        _, densidade = obter_dados_experimentais()
        esperado = np.array([0.01138, 0.58041, 1.1495, 1.7188, 2.2881, 2.8576, 3.4271])
        np.testing.assert_array_almost_equal(densidade, esperado)


class TestRealizarRegressao:
    @pytest.fixture()
    def dados(self):
        return obter_dados_experimentais()

    def test_retorna_tres_valores(self, dados):
        resultado = realizar_regressao(*dados)
        assert len(resultado) == 3

    def test_coeficiente_angular_positivo(self, dados):
        coef, _, _ = realizar_regressao(*dados)
        assert coef > 0

    def test_r_quadrado_proximo_de_1(self, dados):
        _, _, r2 = realizar_regressao(*dados)
        assert r2 > 0.999, "R^2 deve ser muito proximo de 1 para dados lineares"

    def test_intersecao_proxima_de_zero(self, dados):
        _, intersecao, _ = realizar_regressao(*dados)
        assert abs(intersecao) < 0.01, "Intersecao deve ser proxima de zero"

    def test_regressao_perfeita(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 2.0, 4.0, 6.0])
        coef, intersecao, r2 = realizar_regressao(x, y)
        assert coef == pytest.approx(2.0)
        assert intersecao == pytest.approx(0.0, abs=1e-10)
        assert r2 == pytest.approx(1.0)

    def test_regressao_com_intersecao(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([5.0, 7.0, 9.0, 11.0])
        coef, intersecao, r2 = realizar_regressao(x, y)
        assert coef == pytest.approx(2.0)
        assert intersecao == pytest.approx(5.0)
        assert r2 == pytest.approx(1.0)


class TestCalcularMassaMolar:
    def test_valor_esperado_n2(self):
        pressao, densidade = obter_dados_experimentais()
        coef, _, _ = realizar_regressao(pressao, densidade)
        massa_molar = calcular_massa_molar(coef)
        # Massa molar do N2 ~ 28 g/mol
        assert massa_molar == pytest.approx(28.0, abs=0.5)

    def test_com_coeficiente_conhecido(self):
        # Para coef_angular = 1.0, R = 0.08206, T = 300:
        # M_g = 1.0 * 0.08206 * 0.001 * 300 * 1000 = 24.618
        massa = calcular_massa_molar(1.0)
        assert massa == pytest.approx(24.618, rel=1e-3)

    def test_proporcional_ao_coeficiente(self):
        m1 = calcular_massa_molar(1.0)
        m2 = calcular_massa_molar(2.0)
        assert m2 == pytest.approx(2 * m1)

    def test_temperatura_customizada(self):
        massa_300 = calcular_massa_molar(1.0, T=300)
        massa_600 = calcular_massa_molar(1.0, T=600)
        assert massa_600 == pytest.approx(2 * massa_300)

    def test_r_customizado(self):
        massa = calcular_massa_molar(1.0, R=1.0, T=1.0)
        # M_g = 1.0 * 1.0 * 0.001 * 1.0 * 1000 = 1.0
        assert massa == pytest.approx(1.0)

    def test_coeficiente_zero(self):
        assert calcular_massa_molar(0.0) == pytest.approx(0.0)


class TestCalcularMassaAtomica:
    def test_molecula_diatomica(self):
        assert calcular_massa_atomica(28.0) == pytest.approx(14.0)

    def test_atomicidade_1(self):
        assert calcular_massa_atomica(40.0, atomicidade=1) == pytest.approx(40.0)

    def test_atomicidade_3(self):
        # O3: 48 g/mol -> 16 g/mol por atomo
        assert calcular_massa_atomica(48.0, atomicidade=3) == pytest.approx(16.0)

    def test_valor_n2_experimental(self):
        pressao, densidade = obter_dados_experimentais()
        coef, _, _ = realizar_regressao(pressao, densidade)
        massa_molar = calcular_massa_molar(coef)
        massa_atomica = calcular_massa_atomica(massa_molar)
        # Massa atomica do N ~ 14 g/mol
        assert massa_atomica == pytest.approx(14.0, abs=0.3)


class TestCalcularRetaAjustada:
    def test_valores_corretos(self):
        pressao = np.array([0.0, 1.0, 2.0])
        resultado = calcular_reta_ajustada(pressao, 2.0, 1.0)
        esperado = np.array([1.0, 3.0, 5.0])
        np.testing.assert_array_almost_equal(resultado, esperado)

    def test_sem_intersecao(self):
        pressao = np.array([0.0, 1.0, 2.0])
        resultado = calcular_reta_ajustada(pressao, 3.0, 0.0)
        esperado = np.array([0.0, 3.0, 6.0])
        np.testing.assert_array_almost_equal(resultado, esperado)

    def test_coeficiente_zero(self):
        pressao = np.array([0.0, 1.0, 2.0])
        resultado = calcular_reta_ajustada(pressao, 0.0, 5.0)
        esperado = np.array([5.0, 5.0, 5.0])
        np.testing.assert_array_almost_equal(resultado, esperado)

    def test_mesmo_tamanho_entrada(self):
        pressao, _ = obter_dados_experimentais()
        resultado = calcular_reta_ajustada(pressao, 1.138, 0.0)
        assert len(resultado) == len(pressao)

    def test_com_dados_regressao(self):
        pressao, densidade = obter_dados_experimentais()
        coef, intersecao, _ = realizar_regressao(pressao, densidade)
        ajustada = calcular_reta_ajustada(pressao, coef, intersecao)
        # Os valores ajustados devem ser proximos dos dados experimentais
        np.testing.assert_array_almost_equal(ajustada, densidade, decimal=2)


class TestConstantes:
    def test_valor_r(self):
        assert R == pytest.approx(0.08206)

    def test_valor_t(self):
        assert T == 300
