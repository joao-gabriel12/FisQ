"""
MANCAL ZANARDI - FABRICIO VIEIRA 15/Fevereiro/2018 - Doutorado
Converted from MATLAB to Python

ESSE PROGRAMA RESOLVE ATRAVES DO METODO DE VOLUMES FINITOS E UTILIZA O
ALGORITMO TDMA CICLICO A DISTRIBUICAO DE PRESSAO EM UM MANCAL
HIDRODINAMICO RADIAL (JOURNAL BEARING) CONSIDERANDO CAVITACAO NA SUA REGIAO
DIVERGENTE. O FLUIDO LUBRIFICANTE EM QUESTAO TEM CARACTERISTICA
HERSCHEL-BULCKLEY.

AS EQUACOES DE REYNOLDS DESENVOLVIDAS E SIMPLIFICADAS PARA VELOCIDADE NA
DIRECAO X (TANGENCIAL A ROTACAO DO EIXO)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import time
import math

# ============================================================
# 1 PARAMETROS DE ENTRADA
# ============================================================
YMAX = 2.0
TETAM = 2.0 * np.pi
OMEGA = 94.0          # velocidade angular [rad/s]
R = 42.5
RR = 42.5**2
U = OMEGA * R         # velocidade linear [mm/s]
Us = (R / 1000.0) * OMEGA
R_1 = 42.45
R_2 = 42.50
C = 0.5
EPS = 0.6
PA = 101300.0         # pressao atmosferica
PC = 29161.0          # pressao de cavitacao
R_C = (R / C)**2
ROC = 0.001
FICONT = (PA - PC) / PA

TAU_0 = 0.0           # tensao inicial
ka = 0.066             # fator k
EXP_N = 1.0           # expoente de nao linearidade da viscosidade

# ============================================================
# 2 GERACAO DA MALHA
# ============================================================
N = 25
M = 25
O = 25
DTETA = TETAM / (N - 1)
DY = YMAX / (M - 1)

TETA = np.zeros(N)
Y = np.zeros(M)
TETA[0] = DTETA / 2.0
Y[0] = DY / 2.0
for I in range(1, N):
    TETA[I] = TETA[I - 1] + DTETA
for J in range(1, M):
    Y[J] = Y[J - 1] + DY

AMI = np.full((N, M), 0.066)

# Valor de Gama para a malha toda:
fator = C**2 / (R**2 * AMI[0, 0] * OMEGA)
GM = (6.0 * AMI[0, 0] * OMEGA / PA) * (R / C)**2

# ============================================================
# 3 CALCULO DOS PARAMETROS GEOMETRICOS
# ============================================================
HP = np.zeros(N)
HW = np.zeros(N)
HE = np.zeros(N)
HN = np.zeros(N)
HS = np.zeros(N)

for I in range(N):
    HP[I] = 1.0 + EPS * np.cos(TETA[I])
    HW[I] = 1.0 + EPS * np.cos(TETA[I] - DTETA / 2.0)
    HE[I] = 1.0 + EPS * np.cos(TETA[I] + DTETA / 2.0)
    HN[I] = HP[I]
    HS[I] = HP[I]

# ============================================================
# 4 INICIALIZACAO DOS PARAMETROS
# ============================================================
AE = np.zeros((N, M))
AW = np.zeros((N, M))
AN = np.zeros((N, M))
AS = np.zeros((N, M))
AP = np.zeros((N, M))
AEL = np.zeros((N, M))
AWL = np.zeros((N, M))
ANL = np.zeros((N, M))
ASL = np.zeros((N, M))
SC = np.zeros((N, M))
SP = np.zeros((N, M))
FI = np.zeros((N, M))
F = np.ones((N, M))

NITER = 0
NPASS = 100
RESMAX = 0.00001
MAXIT = 100000

RESOR = 10.0

# Pre-allocate arrays used inside the loop
AKP = np.zeros((N, M))
AKW = np.zeros((N, M))
AKE_coeff = np.zeros((N, M))
AKN = np.zeros((N, M))
AKS = np.zeros((N, M))
FIOLD = np.zeros((N, M))
FINEW = np.zeros((N, M))
FNEW = np.zeros((N, M))
FOLD = np.zeros((N, M))
PHI = np.zeros((N, M))

F_1 = np.zeros((N, M))
F_2 = np.zeros((N, M))
F_3 = np.zeros((N, M))
F_4 = np.zeros((N, M))
F_5 = np.zeros((N, M))

NI_GM = np.copy(AMI)
NI_GM2 = np.zeros((N, M))

termo01 = np.zeros((N, M))
termo02 = np.zeros((N, M))
termo03 = np.zeros((N, M))
GM_PO1 = np.zeros((N, M))

F_11 = np.zeros((N, M))
F_11_h = np.zeros((N, M))
F_22 = np.zeros((N, M))
F_22_h = np.zeros((N, M))
F_33 = np.zeros((N, M))
F_44 = np.zeros((N, M))
F_55 = np.zeros((N, M))

termo011 = np.zeros((N, M))
termo022 = np.zeros((N, M))
termo033 = np.zeros((N, M))
GM_PO2 = np.zeros((N, M))

HH3D = np.zeros((N, O))

AA = np.zeros(N)
BB = np.zeros(N)
CC = np.zeros(N)
DD = np.zeros(N)
EE = np.zeros(N)
FF = np.zeros(N)
GG = np.zeros(N)
P_tdma = np.zeros(N)
Q_tdma = np.zeros(N)
R_tdma = np.zeros(N)

# ============================================================
# SOLVER
# ============================================================
t_start = time.process_time()

while NITER < 500:
    NITER += 1
    print(f"NITER = {NITER}")

    if NITER > MAXIT:
        break

    # ================================================================
    # CALCULO DAS ALTURAS ENTRE ZERO E H
    # ================================================================
    for K in range(O):
        for I in range(N):
            H3D_val = HP[I] / O
            HH3D[I, K] = H3D_val * (K + 1)
            HH3D[I, 0] = HE[I] / O
            HH3D[I, O - 1] = HW[I]

    # ================================================================
    # CALCULO DA VISCOSIDADE NI (HERSCHEL-BULKLEY)
    # ================================================================

    if NITER < 200:
        # 1a. PARTE: SOLUCAO INICIALIZACAO COMO NEWTONIANO

        # CALCULO DE f1:
        for I in range(N):
            for J in range(M):
                F_1[I, J] = HH3D[I, O - 1]**2 / (2.0 * AMI[I, J])

        # CALCULO DE f2:
        for I in range(N):
            for J in range(M):
                F_2[I, J] = HH3D[I, O - 1] / AMI[I, J]

        # CALCULO DE f3:
        for I in range(N):
            for J in range(M):
                F_3[I, J] = F_2[I, J] + (F_1[I, J] / F_2[I, J]) * F_2[I, J]

        # CALCULO DE f4:
        for I in range(N):
            for J in range(M):
                F_4[I, J] = (HH3D[I, O - 1]**3) / 12.0 * AMI[I, J]

        # CALCULO DE f5:
        for I in range(N):
            for J in range(M):
                F_5[I, J] = HH3D[I, O - 1] / 2.0

        # CALCULO DE GAMA-PONTO
        for I in range(N):
            for J in range(M):
                termo01[I, J] = (FI[I, J] / DTETA) * (F_4[I, J] + F_4[I, J] / 2.0) + (Us / F_4[I, J])
                termo02[I, J] = (FI[I, J] / DY) * (F_4[I, J] + F_4[I, J] / 2.0)
                termo03[I, J] = (termo01[I, J]**2 + termo02[I, J]**2) / (AMI[I, J]**2)
                GM_PO1[I, J] = np.sqrt(termo03[I, J])

        # COEFICIENTES AK
        for I in range(N):
            for J in range(M):
                gm_val = GM_PO1[I, J]
                if gm_val == 0:
                    NI_GM[I, J] = AMI[I, J]
                else:
                    NI_GM[I, J] = (TAU_0 + ka * (gm_val**EXP_N - (TAU_0 / AMI[I, J])**EXP_N)) / gm_val

        for I in range(1, N - 1):
            for J in range(1, M - 1):
                AKP[I, J] = F_4[I, J]
                AKW[I, J] = (2.0 * F_4[I - 1, J] * F_4[I, J]) / (F_4[I - 1, J] + F_4[I, J])
                AKE_coeff[I, J] = (2.0 * F_4[I + 1, J] * F_4[I, J]) / (F_4[I + 1, J] + F_4[I, J])
                AKN[I, J] = (2.0 * F_4[I, J + 1] * F_4[I, J]) / (F_4[I, J + 1] + F_4[I, J])
                AKS[I, J] = (2.0 * F_4[I, J - 1] * F_4[I, J]) / (F_4[I, J - 1] + F_4[I, J])

        # CORRECOES DAS BORDAS AK
        for I in range(1, N - 1):
            AKP[I, 0] = AKP[I, 1]
            AKP[I, M - 1] = AKP[I, M - 2]
            AKE_coeff[I, 0] = AKE_coeff[I, 1]
            AKE_coeff[I, M - 1] = AKE_coeff[I, M - 2]
            AKW[I, 0] = AKW[I, 1]
            AKW[I, M - 1] = AKW[I, M - 2]
            AKN[I, 0] = AKN[I, 1]
            AKN[I, M - 1] = AKN[I, M - 2]
            AKS[I, 0] = AKS[I, 1]
            AKS[I, M - 1] = AKS[I, M - 2]

        for J in range(1, M - 1):
            AKP[0, J] = AKP[1, J]
            AKP[N - 1, J] = AKP[N - 2, J]
            AKE_coeff[0, J] = AKE_coeff[1, J]
            AKE_coeff[N - 1, J] = AKE_coeff[N - 2, J]
            AKW[0, J] = AKW[1, J]
            AKW[N - 1, J] = AKW[N - 2, J]
            AKN[0, J] = AKN[1, J]
            AKN[N - 1, J] = AKN[N - 2, J]
            AKS[0, J] = AKS[1, J]
            AKS[N - 1, J] = AKS[N - 2, J]

        # COEFICIENTES AL
        for I in range(N - 1):
            for J in range(M - 1):
                FIOLD[I, J] = FI[I, J]

        for I in range(1, N - 1):
            for J in range(1, M - 1):
                AEL[I, J] = AKE_coeff[I, J] * DY / DTETA
                AWL[I, J] = AKW[I, J] * DY / DTETA
                ANL[I, J] = AKN[I, J] * DTETA / DY
                ASL[I, J] = AKS[I, J] * DTETA / DY

                SP[I, J] = -OMEGA * DY * (1.0 - F[I, J]) * F_5[I + 1, J] if I + 1 < N else -OMEGA * DY * (1.0 - F[I, J]) * F_5[I, J]

                if I == 0:
                    SC[I, J] = OMEGA * DY * (F_5[I - 1, J] * (1.0 + (1.0 - F[N - 2, J]) * FI[N - 2, J]) - F_5[I + 1, J])
                else:
                    SC[I, J] = OMEGA * DY * (F_5[I - 1, J] * (1.0 + (1.0 - F[I, J]) * FI[I - 1, J]) - F_5[I + 1, J] if I + 1 < N else F_5[I, J])

        # CORRECOES DAS BORDAS AL:
        for I in range(N):
            AEL[I, 0] = AEL[I, 1]
            AEL[I, M - 1] = AEL[I, M - 2]
            AWL[I, 0] = AWL[I, 1]
            AWL[I, M - 1] = AWL[I, M - 2]
            ANL[I, 0] = ANL[I, 1]
            ANL[I, M - 1] = ANL[I, M - 2]
            ASL[I, 0] = ASL[I, 1]
            ASL[I, M - 1] = ASL[I, M - 2]
            SC[I, 0] = SC[I, 1]
            SC[I, M - 1] = SC[I, M - 2]
            SP[I, 0] = SP[I, 1]
            SP[I, M - 1] = SP[I, M - 2]

        for J in range(M):
            AEL[0, J] = AEL[1, J]
            AEL[N - 1, J] = AEL[N - 2, J]
            AWL[0, J] = AWL[1, J]
            AWL[N - 1, J] = AWL[N - 2, J]
            ANL[0, J] = ANL[1, J]
            ANL[N - 1, J] = ANL[N - 2, J]
            ASL[0, J] = ASL[1, J]
            ASL[N - 1, J] = ASL[N - 2, J]
            SC[0, J] = SC[1, J]
            SC[N - 1, J] = SC[N - 2, J]
            SP[0, J] = SP[1, J]
            SP[N - 1, J] = SP[N - 2, J]

        # COEFICIENTES A
        for I in range(N - 1):
            for J in range(M - 1):
                if I == N - 2:
                    AE[I, J] = AEL[I, J] * F[I, J]
                else:
                    AE[I, J] = AEL[I, J] * F[I + 1, J]

                if I == 0:
                    AW[I, J] = AWL[I, J] * F[N - 2, J]
                else:
                    AW[I, J] = AWL[I, J] * F[I - 1, J]

                AN[I, J] = ANL[I, J] * F[I, J + 1]

                if J == 0:
                    AS[I, J] = ASL[I, J] * 1.0
                else:
                    AS[I, J] = ASL[I, J] * F[I, J - 1]

        # CORRECOES DAS BORDAS A:
        for J in range(M):
            AE[N - 1, J] = AE[N - 2, J]
            AW[N - 1, J] = AW[N - 2, J]
            AS[N - 1, J] = AS[N - 2, J]
            AN[N - 1, J] = AN[N - 2, J]

        for I in range(N):
            AE[I, M - 1] = AE[I, M - 2]
            AW[I, M - 1] = AW[I, M - 2]
            AS[I, M - 1] = AS[I, M - 2]
            AN[I, M - 1] = AN[I, M - 2]

    else:
        # 2a. PARTE: SOLUCAO DAS INTEGRAIS PARA VISCOSIDADE MI VARIAVEL

        # CALCULO DE f_11: INTEGRAL DE 0 A Z
        for I in range(N):
            for J in range(M):
                ni_val = NI_GM[I, J]
                fun_11 = lambda z, ni=ni_val: z / ni
                F_11[I, J], _ = quad(fun_11, 0, HW[I])

        # CALCULO DE f_11_h: INTEGRAL DE 0 A h
        for I in range(N):
            for J in range(J + 1):  # MATLAB: for J=1:1:J (self-referencing)
                ni_val = NI_GM[I, J]
                fun_11_h = lambda z, ni=ni_val: z / ni
                F_11_h[I, J], _ = quad(fun_11_h, 0, HW[I])

        # CALCULO DE f_22: INTEGRAL DE 0 A Z
        for I in range(N):
            for J in range(M):
                ni_val = NI_GM[I, J]
                fun_22 = lambda z, ni=ni_val: z / (z * ni) if z != 0 else 0
                F_22[I, J], _ = quad(fun_22, 0, HW[I])

        # CALCULO DE f_22_h: INTEGRAL DE 0 A h
        for I in range(N):
            for J in range(J + 1):
                ni_val = NI_GM[I, J]
                fun_22_h = lambda z, ni=ni_val: z / (z * ni) if z != 0 else 0
                F_22_h[I, J], _ = quad(fun_22_h, 0, HW[I])

        # CALCULO DE f_33:
        for I in range(N):
            for J in range(M):
                if F_22_h[I, M - 1] != 0:
                    F_33[I, J] = F_11[I, J] + (F_11_h[I, O - 1] / F_22_h[I, M - 1]) * F_22[I, J]
                else:
                    F_33[I, J] = F_11[I, J]

        # CALCULO DE f_44: INTEGRAL DE 0 A H
        for I in range(N):
            for J in range(M):
                ni_val = NI_GM[I, J]
                def fun_44(z, ni=ni_val):
                    if z == 0 or ni == 0:
                        return 0.0
                    return (z / ni) + ((z / ni) / (z / (z * ni))) * (z / (z * ni))
                F_44[I, J], _ = quad(fun_44, 0, HW[I])

        # CALCULO DE f_55: INTEGRAL DE 0 A Z
        for I in range(N):
            for J in range(M):
                ni_val = NI_GM[I, J]
                f22h_val = F_22_h[I, J]
                def fun_55(z, ni=ni_val, f22h=f22h_val):
                    if z == 0 or ni == 0 or f22h == 0:
                        return 0.0
                    return (1.0 / f22h) * (z / (z * ni))
                F_55[I, J], _ = quad(fun_55, 0, HW[I])

        # CALCULO DE GAMA-PONTO
        for I in range(N):
            for J in range(M):
                f11_val = F_11[I, J]
                f22_val = F_22[I, J]
                if f22_val != 0:
                    termo011[I, J] = (FI[I, J] / DTETA) * (HH3D[I, O - 1] + f11_val / f22_val) + (U / f22_val)
                    termo022[I, J] = (FI[I, J] / DY) * (HH3D[I, J if J < O else O - 1] + f11_val / f22_val)
                else:
                    termo011[I, J] = 0.0
                    termo022[I, J] = 0.0
                ni_val = NI_GM[I, J]
                if ni_val != 0:
                    termo033[I, J] = (termo011[I, J]**2 + termo022[I, J]**2) / (ni_val**2)
                else:
                    termo033[I, J] = 0.0
                GM_PO2[I, J] = np.sqrt(termo033[I, J])

        # NI_GM2 (Herschel-Bulkley)
        for I in range(N):
            for J in range(M):
                gm_val = GM_PO2[I, J]
                if gm_val != 0:
                    NI_GM2[I, J] = (TAU_0 + ka * (gm_val**EXP_N - (TAU_0 / AMI[I, J])**EXP_N)) / gm_val
                else:
                    NI_GM2[I, J] = AMI[I, J]

        # COEFICIENTES AK (usando F_44)
        for I in range(1, N - 1):
            for J in range(1, M - 1):
                AKP[I, J] = F_44[I, J]
                AKW[I, J] = (2.0 * F_44[I - 1, J] * F_44[I, J]) / (F_44[I - 1, J] + F_44[I, J]) if (F_44[I - 1, J] + F_44[I, J]) != 0 else 0
                AKE_coeff[I, J] = (2.0 * F_44[I + 1, J] * F_44[I, J]) / (F_44[I + 1, J] + F_44[I, J]) if (F_44[I + 1, J] + F_44[I, J]) != 0 else 0
                AKN[I, J] = (2.0 * F_44[I, J + 1] * F_44[I, J]) / (F_44[I, J + 1] + F_44[I, J]) if (F_44[I, J + 1] + F_44[I, J]) != 0 else 0
                AKS[I, J] = (2.0 * F_44[I, J - 1] * F_44[I, J]) / (F_44[I, J - 1] + F_44[I, J]) if (F_44[I, J - 1] + F_44[I, J]) != 0 else 0

        for I in range(N):
            AKP[I, 0] = AKP[I, 1]
            AKP[I, M - 1] = AKP[I, 0]
            AKE_coeff[I, 0] = AKE_coeff[I, 1]
            AKE_coeff[I, M - 1] = AKE_coeff[I, 0]
            AKW[I, 0] = AKW[I, 1]
            AKW[I, M - 1] = AKW[I, 0]
            AKN[I, 0] = AKN[I, 1]
            AKN[I, M - 1] = AKN[I, 0]
            AKS[I, 0] = AKS[I, 1]
            AKS[I, M - 1] = AKS[I, 0]

        for J in range(M):
            AKP[0, J] = AKP[1, J]
            AKP[N - 1, J] = AKP[N - 2, J]
            AKE_coeff[0, J] = AKE_coeff[1, J]
            AKE_coeff[N - 1, J] = AKE_coeff[N - 2, J]
            AKW[0, J] = AKW[1, J]
            AKW[N - 1, J] = AKW[N - 2, J]
            AKN[0, J] = AKN[1, J]
            AKN[N - 1, J] = AKN[N - 2, J]
            AKS[0, J] = AKS[1, J]
            AKS[N - 1, J] = AKS[N - 2, J]

        # COEFICIENTES AL (parte nao-Newtoniana)
        for I in range(N - 1):
            for J in range(M - 1):
                FIOLD[I, J] = FI[I, J]

        for I in range(1, N - 1):
            for J in range(1, M - 1):
                AEL[I, J] = AKE_coeff[I, J] * DY / DTETA
                AWL[I, J] = AKW[I, J] * DY / DTETA
                ANL[I, J] = AKN[I, J] * DTETA / DY
                ASL[I, J] = AKS[I, J] * DTETA / DY

                i_next = I + 1 if I + 1 < N else I
                SP[I, J] = -OMEGA * DY * (1.0 - F[I, J]) * F_55[i_next, J]

                if I == 0:
                    SC[I, J] = OMEGA * DY * (F_55[I - 1, J] * (1.0 + (1.0 - F[N - 2, J]) * FI[N - 2, J]) - F_55[i_next, J])
                else:
                    i_prev = I - 1
                    SC[I, J] = OMEGA * DY * (F_55[i_prev, J] * (1.0 + (1.0 - F[I - 1, J]) * FI[I - 1, J]) - F_55[i_next, J])

        for I in range(N):
            AEL[I, 0] = AEL[I, 1]
            AEL[I, M - 1] = AEL[I, 0]
            AWL[I, 0] = AWL[I, 1]
            AWL[I, M - 1] = AWL[I, 0]
            ANL[I, 0] = ANL[I, 1]
            ANL[I, M - 1] = ANL[I, 0]
            ASL[I, 0] = ASL[I, 1]
            ASL[I, M - 1] = ASL[I, 0]
            SC[I, 0] = SC[I, 1]
            SC[I, M - 1] = SC[I, 0]
            SP[I, 0] = SP[I, 1]
            SP[I, M - 1] = SP[I, 0]

        for J in range(M):
            AEL[0, J] = AEL[1, J]
            AEL[N - 1, J] = AEL[N - 2, J]
            AWL[0, J] = AWL[1, J]
            AWL[N - 1, J] = AWL[N - 2, J]
            ANL[0, J] = ANL[1, J]
            ANL[N - 1, J] = ANL[N - 2, J]
            ASL[0, J] = ASL[1, J]
            ASL[N - 1, J] = ASL[N - 2, J]
            SC[0, J] = SC[1, J]
            SC[N - 1, J] = SC[N - 2, J]
            SP[0, J] = SP[1, J]
            SP[N - 1, J] = SP[N - 2, J]

        # COEFICIENTES A (parte nao-Newtoniana)
        for I in range(N - 1):
            for J in range(M - 1):
                if I == N - 2:
                    AE[I, J] = AEL[I, J] * F[0, J]
                else:
                    AE[I, J] = AEL[I, J] * F[I + 1, J]

                if I == 0:
                    AW[I, J] = AWL[I, J] * F[N - 2, J]
                else:
                    AW[I, J] = AWL[I, J] * F[I - 1, J]

                AN[I, J] = ANL[I, J] * F[I, J + 1]

                if J == 0:
                    AS[I, J] = ASL[I, J] * 1.0
                else:
                    AS[I, J] = ASL[I, J] * F[I, J - 1]

        # CORRECOES DAS BORDAS (parte nao-Newtoniana)
        for J in range(M):
            AW[N - 1, J] = AE[0, J]
            AW[N - 1, J] = AW[N - 1, J]
            AW[0, J] = AW[1, J]
            AE[N - 1, J] = AW[0, J]
            AS[N - 1, J] = AS[1, J]
            AN[N - 1, J] = AN[1, J]

        for I in range(N):
            AE[I, M - 1] = AE[I, 0]
            AW[I, M - 1] = AW[I, 0]
            AS[I, 0] = AS[I, 1]
            AS[I, M - 1] = AS[I, 1]
            AN[I, M - 1] = AN[I, 0]
            AN[I, M - 2] = AS[I, 0]

    # ================================================================
    # 6 CONDICOES DE CONTORNO
    # ================================================================
    # J=0 (MATLAB J=1) and JJ=M-2 (MATLAB JJ=M-1)
    J_bc = 0
    JJ_bc = M - 2
    for I in range(N - 1):
        SC[I, J_bc] = SC[I, J_bc] + AS[I, J_bc] * FICONT
        SC[I, JJ_bc] = SC[I, JJ_bc] + AN[I, JJ_bc] * FICONT
        AN[I, JJ_bc] = 0.0
        AS[I, J_bc] = 0.0

    # ================================================================
    # 7 MONTAGEM FINAL DOS COEFICIENTES AP
    # ================================================================
    for I in range(N - 1):
        for J in range(M - 1):
            AP[I, J] = (AEL[I, J] + AWL[I, J] + ANL[I, J] + ASL[I, J]) * F[I, J] - SP[I, J]

    # ================================================================
    # 8 SOLUCAO DO SISTEMA DE EQUACOES - TDMA CICLICO
    # ================================================================
    for KL in range(NPASS):
        for J in range(M - 1):
            for I in range(N - 1):
                AA[I] = AP[I, J]
                BB[I] = AE[I, J]
                CC[I] = AW[I, J]
                if J == 0 or J == M - 2:
                    DD[I] = SC[I, J] + AN[I, J] * FI[I, J]
                else:
                    DD[I] = SC[I, J] + AN[I, J] * FI[I, J + 1] + AS[I, J] * FI[I, J - 1]

            if AA[0] != 0:
                EE[0] = BB[0] / AA[0]
                FF[0] = CC[0] / AA[0]
                GG[0] = DD[0] / AA[0]
            else:
                EE[0] = 0.0
                FF[0] = 0.0
                GG[0] = 0.0

            for I in range(1, N - 2):
                TERM = AA[I] - CC[I] * EE[I - 1]
                if TERM != 0:
                    EE[I] = BB[I] / TERM
                    FF[I] = (CC[I] * FF[I - 1]) / TERM
                    GG[I] = (DD[I] + CC[I] * GG[I - 1]) / TERM
                else:
                    EE[I] = 0.0
                    FF[I] = 0.0
                    GG[I] = 0.0

            # MATLAB index N-1 -> Python index N-2
            P_tdma[0] = AA[N - 2]
            Q_tdma[0] = BB[N - 2]
            R_tdma[0] = DD[N - 2]

            for I in range(1, N - 2):
                P_tdma[I] = P_tdma[I - 1] - Q_tdma[I - 1] * FF[I - 1]
                Q_tdma[I] = Q_tdma[I - 1] * EE[I - 1]
                R_tdma[I] = R_tdma[I - 1] + Q_tdma[I - 1] * GG[I - 1]

            idx = N - 3  # MATLAB N-2 -> Python N-3
            TERM2 = P_tdma[idx] - (Q_tdma[idx] + CC[N - 2]) * (EE[idx] + FF[idx])
            if TERM2 != 0:
                TERM1 = (Q_tdma[idx] + CC[N - 2]) * GG[idx] + R_tdma[idx]
                PHI[N - 2, J] = TERM1 / TERM2
            else:
                PHI[N - 2, J] = 0.0

            PHI[N - 1, J] = PHI[0, J]

            for I in range(N - 3, -1, -1):
                PHI[I, J] = EE[I] * PHI[I + 1, J] + FF[I] * PHI[N - 2, J] + GG[I]

            for I in range(N - 1):
                FI[I, J] = PHI[I, J]
                FI[N - 1, J] = FI[0, J]

    for I in range(N):
        FI[I, M - 1] = FI[I, 0]

    for J in range(M):
        FI[N - 1, J] = FI[0, J]

    # ================================================================
    # 9 DETERMINACAO DE F E SUBRELAXACAO
    # ================================================================

    # 9.A DETERMINACAO DE F
    for I in range(N):
        for J in range(M):
            FOLD[I, J] = F[I, J]

    for I in range(N):
        for J in range(M):
            if FI[I, J] < 0.0:
                FNEW[I, J] = 0.0
            else:
                FNEW[I, J] = 1.0

    # 9.B SUB-RELAXACAO de F
    BETA = 0.01
    for I in range(N):
        for J in range(M):
            F[I, J] = BETA * FNEW[I, J] + (1.0 - BETA) * FOLD[I, J]

    ALFA = 0.2
    for I in range(N - 1):
        for J in range(M - 1):
            FINEW[I, J] = FI[I, J]

    for I in range(N - 1):
        for J in range(M - 1):
            FI[I, J] = ALFA * FINEW[I, J] + (1.0 - ALFA) * FIOLD[I, J]

    # ================================================================
    # 10 CALCULO DOS RESIDUOS
    # ================================================================
    RESOR = 0.0

    for I in range(1, N - 2):
        for J in range(1, M - 2):
            RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
                    - AW[I, J] * FI[I - 1, J] - AN[I, J] * FI[I, J + 1]
                    - AS[I, J] * FI[I, J - 1] - SC[I, J])
            RESOR += RESS * RESS

    # I=0 (MATLAB I=1)
    I = 0
    for J in range(1, M - 2):
        RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
                - AW[I, J] * FI[N - 2, J] - AN[I, J] * FI[I, J + 1]
                - AS[I, J] * FI[I, J - 1] - SC[I, J])
        RESOR += RESS * RESS

    I = 0
    J = 0
    RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
            - AW[I, J] * FI[N - 2, J] - AN[I, J] * FI[I, J + 1]
            - AS[I, J] * FICONT - SC[I, J])
    RESOR += RESS * RESS

    I = 0
    J = M - 2
    RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
            - AW[I, J] * FI[N - 2, J] - AN[I, J] * FICONT
            - AS[I, J] * FI[I, J - 1] - SC[I, J])
    RESOR += RESS * RESS

    I = N - 2
    for J in range(1, M - 2):
        RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[0, J]
                - AW[I, J] * FI[I - 1, J] - AN[I, J] * FI[I, J + 1]
                - AS[I, J] * FI[I, J - 1] - SC[I, J])
        RESOR += RESS**2

    I = N - 2
    J = 0
    RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[0, J]
            - AW[I, J] * FI[I - 1, J] - AN[I, J] * FI[I, J + 1]
            - AS[I, J] * FICONT - SC[I, J])
    RESOR += RESS**2

    I = N - 2
    J = M - 2
    RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[0, J]
            - AW[I, J] * FI[I - 1, J] - AN[I, J] * FICONT
            - AS[I, J] * FI[I, J - 1] - SC[I, J])
    RESOR += RESS**2

    J = 0
    for I in range(1, N - 2):
        RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
                - AW[I, J] * FI[I - 1, J] - AN[I, J] * FI[I, J + 1]
                - AS[I, J] * FICONT - SC[I, J])
        RESOR += RESS * RESS

    J = M - 2
    for I in range(1, N - 2):
        RESS = (AP[I, J] * FI[I, J] - AE[I, J] * FI[I + 1, J]
                - AW[I, J] * FI[I - 1, J] - AN[I, J] * FICONT
                - AS[I, J] * FI[I, J - 1] - SC[I, J])
        RESOR += RESS * RESS

    RESOR = np.sqrt(RESOR)
    print(f"  RESOR = {RESOR}")

    # VERIFICAR VALOR DE NI_GM
    if NITER < 200:
        for I in range(N):
            for J in range(M):
                NI_GM[I, J] = AMI[I, J]
    else:
        for I in range(N):
            for J in range(M):
                NI_GM[I, J] = NI_GM2[I, J]

# End while

# ============================================================
# 11 MUDANCA DE ADIMENSIONALIZACAO
# ============================================================
PD = np.zeros((N, M))
for I in range(N):
    for J in range(M):
        PD[I, J] = FI[I, J] * F[I, J] * PA + PC

PO = np.zeros((N, M))
for I in range(N):
    for J in range(M):
        PO[I, J] = PD[I, J] * fator

# ============================================================
# 12 CAPACIDADE DE CARGA
# ============================================================
PE = np.zeros((N, M))
WE = np.zeros((N, M))
for I in range(N):
    for J in range(M):
        PE[I, J] = (PD[I, J] - PA) / PA
        WE[I, J] = PE[I, J] * PA * (RR / 1000000.0)

LCC = np.trapezoid(np.trapezoid(WE, axis=1), axis=0)
print(f"\nCapacidade de Carga (LCC) = {LCC}")

# ============================================================
# 13 TAXA DE VAZAMENTO LATERAL
# ============================================================
TVLNN = np.zeros((N, M))
for I in range(1, N - 1):
    for J in range(1, M - 1):
        TVLNN[I, J] = -F_4[I, J] * (
            ((PD[I, J + 1] - PD[I, J]) / (PA * DY))
            - ((PD[I, J] - PD[I, J - 1]) / (PA * DY))
        )

# ============================================================
# 14 FORCA DE FRICCAO
# ============================================================
TAUX = np.zeros((N, M))
for I in range(1, N - 1):
    for J in range(1, M - 1):
        TAUX[I, J] = (F_5[I, J] * ((PD[I + 1, J] - PD[I - 1, J]) / PA * DTETA)) - ((U / 1000.0) / 3.0 * F_5[I, J])

FFr = np.trapezoid(np.trapezoid(TAUX, axis=1), axis=0)
print(f"Forca de Friccao (FFr) = {FFr}")

# ============================================================
# 15 PRESSAO ADM
# ============================================================
P_EST = np.zeros((N, M))
for I in range(N):
    for J in range(M):
        P_EST[I, J] = PD[I, J] / (AMI[I, J] * OMEGA * R_C)

FFr = np.trapezoid(np.trapezoid(TAUX, axis=1), axis=0)

# ============================================================
# 15 PLOTAGEM DOS RESULTADOS
# ============================================================
t_end = time.process_time()
print(f"\nCPU time: {t_end - t_start:.4f} s")

fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection='3d')
X_grid, Y_grid = np.meshgrid(range(M), range(N))
ax.plot_surface(X_grid, Y_grid, PD, cmap='viridis', edgecolor='k', linewidth=0.2)
ax.set_xlabel('J')
ax.set_ylabel('I')
ax.set_zlabel('Pressao (Pa)')
ax.set_title('Distribuicao de Pressao - Mancal Hidrodinamico')
ax.set_box_aspect([2.3, 6.28, 4])
plt.tight_layout()
plt.savefig("pressao_mancal.png", dpi=150)
plt.show()
print("Grafico salvo em pressao_mancal.png")
