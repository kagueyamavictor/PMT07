"""
Condução de Calor Unidimensional Transiente (Problema 4.19 - Patankar, 1980)
Resolução numérica via Método dos Volumes Finitos (MVF) - Formulação Totalmente Implícita
Algoritmo de Thomas (TDMA) + Validação com Solução Analítica (Série de Fourier)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def solucao_analitica(X, Fo, n_termos=150):
    """
    Calcula a temperatura adimensional exata Theta(X, Fo) via série de Fourier.
    Condições:
        Theta(X, 0) = X
        Theta(0, Fo) = 0 (Dirichlet)
        dTheta/dX(1, Fo) = 0 (Neumann - face isolada)
    """
    if Fo == 0:
        return X.copy() if isinstance(X, np.ndarray) else float(X)

    soma = np.zeros_like(X, dtype=float)
    for n in range(n_termos):
        lambda_n = (2 * n + 1) * np.pi / 2.0
        coef = (8.0 * ((-1) ** n)) / (((2 * n + 1) ** 2) * (np.pi ** 2))
        soma += coef * np.sin(lambda_n * X) * np.exp(-(lambda_n ** 2) * Fo)
    return soma


def resolver_mvf(nv=40, dFo=0.001, criterio_parada=0.5, marcos_fo=None):
    """
    Resolve a equação adimensional da condução de calor 1D transiente pelo MVF.

    Parâmetros:
        nv (int): Número de volumes de controle internos.
        dFo (float): Passo de tempo adimensional (Número de Fourier).
        criterio_parada (float): Interrompe a simulação quando Theta(X=1) < criterio_parada.
        marcos_fo (list[float], opcional): Instantes Fo para armazenar perfis espaciais.

    Retorna:
        x_nodes (np.ndarray): Coordenadas dos nós (incluindo fronteiras X=0 e X=1).
        historico_fo (np.ndarray): Matriz [Fo, Theta_num(X=1), Theta_ana(X=1)].
        perfis_espaciais (dict): Dicionário {Fo: array_Theta} nos instantes selecionados.
    """
    if marcos_fo is None:
        marcos_fo = [0.02, 0.05, 0.10, 0.15]

    n_nos = nv + 2      # Total de nós (volumes internos + 2 fronteiras)
    dX = 1.0 / nv       # Largura uniforme dos volumes de controle

    # Construção da grade computacional (Prática B de Patankar)
    x_nodes = np.zeros(n_nos)
    x_nodes[0] = 0.0
    for i in range(1, nv + 1):
        x_nodes[i] = (i - 0.5) * dX
    x_nodes[-1] = 1.0

    # Condição inicial: distribuição linear Theta(X, 0) = X
    Theta = x_nodes.copy()
    Theta_old = Theta.copy()

    # Coeficientes constantes para os volumes internos centrais
    aw_int = 1.0 / (dX ** 2)
    ae_int = 1.0 / (dX ** 2)
    ap_int = (1.0 / dFo) + aw_int + ae_int

    Fo = 0.0
    historico_fo = [(0.0, Theta[-1], solucao_analitica(1.0, 0.0))]
    perfis_espaciais = {0.0: Theta.copy()}

    # Avanço temporal até que Theta em X = 1 caia abaixo do critério estabelecido
    while Theta[-1] >= criterio_parada:
        a = np.zeros(n_nos)  # Diagonal principal (a_P)
        b = np.zeros(n_nos)  # Subdiagonal (a_W)
        c = np.zeros(n_nos)  # Superdiagonal (a_E)
        d = np.zeros(n_nos)  # Termo fonte (b_P)

        # 1º volume interno (i = 1): adjacente à fronteira Dirichlet (X = 0, Theta = 0)
        a[1] = (1.0 / dFo) + (3.0 / (dX ** 2))
        b[1] = 0.0
        c[1] = 1.0 / (dX ** 2)
        d[1] = (1.0 / dFo) * Theta_old[1]

        # Volumes internos centrais (i = 2 até nv - 1)
        for i in range(2, nv):
            a[i] = ap_int
            b[i] = aw_int
            c[i] = ae_int
            d[i] = (1.0 / dFo) * Theta_old[i]

        # Último volume interno (i = nv): adjacente à fronteira Neumann (X = 1, fluxo nulo)
        a[nv] = (1.0 / dFo) + (1.0 / (dX ** 2))
        b[nv] = 1.0 / (dX ** 2)
        c[nv] = 0.0
        d[nv] = (1.0 / dFo) * Theta_old[nv]

        # Resolução do sistema tridiagonal via Algoritmo de Thomas (TDMA)
        P = np.zeros(n_nos)
        Q = np.zeros(n_nos)

        P[1] = c[1] / a[1]
        Q[1] = d[1] / a[1]

        for i in range(2, nv + 1):
            denom = a[i] - b[i] * P[i - 1]
            P[i] = c[i] / denom
            Q[i] = (d[i] + b[i] * Q[i - 1]) / denom

        Theta_new = np.zeros(n_nos)
        Theta_new[nv] = Q[nv]
        for i in range(nv - 1, 0, -1):
            Theta_new[i] = P[i] * Theta_new[i + 1] + Q[i]

        # Aplicação das condições de contorno nos nós de fronteira
        Theta_new[0] = 0.0                  # Dirichlet em X = 0
        Theta_new[-1] = Theta_new[nv]       # Neumann (adiabática) em X = 1

        # Avanço no tempo
        Fo = round(Fo + dFo, 6)
        Theta = Theta_new.copy()
        Theta_old = Theta.copy()

        historico_fo.append((Fo, Theta[-1], solucao_analitica(1.0, Fo)))

        if Fo in marcos_fo:
            perfis_espaciais[Fo] = Theta.copy()

    perfis_espaciais[Fo] = Theta.copy()
    return x_nodes, np.array(historico_fo), perfis_espaciais


def gerar_relatorio_e_graficos(nv_ref=40, dFo_ref=0.001, salvar_figuras=True):
    """
    Executa a simulação de referência, gera tabelas de convergência e distribuição
    espacial, e plota os gráficos comparativos (MVF vs. Solução Analítica).
    """
    x_nodes, hist, perfis = resolver_mvf(nv=nv_ref, dFo=dFo_ref)
    fo_final, theta_num_final, theta_ana_final = hist[-1]
    erro_relativo_final = abs(theta_num_final - theta_ana_final) / theta_ana_final * 100.0

    print("=" * 72)
    print("RESULTADO DA SIMULAÇÃO DE REFERÊNCIA (MVF IMPLÍCITO)")
    print("=" * 72)
    print(f"Malha / Passo temporal : Nv = {nv_ref} volumes | dFo = {dFo_ref}")
    print(f"Critério atingido em   : Fo = {fo_final:.4f}")
    print(f"Theta numérico em X=1  : {theta_num_final:.6f}")
    print(f"Theta analítico em X=1 : {theta_ana_final:.6f}")
    print(f"Erro relativo final    : {erro_relativo_final:.4f}%\n")

    # 1. Estudo de Independência de Malha e Passo de Tempo
    casos = [
        (10, 0.0050),
        (20, 0.0050),
        (20, 0.0010),
        (40, 0.0010),
        (80, 0.0005),
    ]
    dados_convergencia = []
    for nv_teste, dfo_teste in casos:
        _, h_teste, _ = resolver_mvf(nv=nv_teste, dFo=dfo_teste)
        f_fim, t_num, t_ana = h_teste[-1]
        erro = abs(t_num - t_ana) / t_ana * 100.0
        dados_convergencia.append({
            "Volumes (Nv)": nv_teste,
            "Passo dFo": dfo_teste,
            "Fo final": f"{f_fim:.4f}",
            "Theta MVF (X=1)": f"{t_num:.6f}",
            "Theta Exato (X=1)": f"{t_ana:.6f}",
            "Erro Relativo (%)": f"{erro:.4f}%"
        })

    df_conv = pd.DataFrame(dados_convergencia)
    print("=" * 72)
    print("TABELA 1: ESTUDO DE INDEPENDÊNCIA DE MALHA E PASSO DE TEMPO")
    print("=" * 72)
    print(df_conv.to_string(index=False), "\n")

    # 2. Distribuição Espacial no Instante Final
    posicoes_alvo = np.linspace(0.0, 1.0, 11)
    theta_num_interp = np.interp(posicoes_alvo, x_nodes, perfis[fo_final])
    theta_ana_exato = solucao_analitica(posicoes_alvo, fo_final)

    df_espacial = pd.DataFrame({
        "X = x/L": np.round(posicoes_alvo, 2),
        "Theta Inicial (Fo=0)": np.round(posicoes_alvo, 2),
        f"Theta MVF (Fo={fo_final:.3f})": np.round(theta_num_interp, 5),
        f"Theta Exato (Fo={fo_final:.3f})": np.round(theta_ana_exato, 5),
        "Erro Absoluto": np.round(np.abs(theta_num_interp - theta_ana_exato), 6)
    })
    print("=" * 72)
    print(f"TABELA 2: DISTRIBUIÇÃO ESPACIAL EM Fo = {fo_final:.3f}")
    print("=" * 72)
    print(df_espacial.to_string(index=False), "\n")

    # 3. Gráficos Comparativos
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Painel Esquerdo: Evolução Temporal em X = 1
    ax1.plot(hist[:, 0], hist[:, 1], color="#1f77b4", linewidth=2.2,
             label=f"MVF Implícito ($N_v={nv_ref}, \\Delta Fo={dFo_ref}$)")
    ax1.plot(hist[:, 0], hist[:, 2], "k--", linewidth=1.5, label="Solução Analítica Exata")
    ax1.axhline(0.5, color="#d62728", linestyle=":", linewidth=1.5, label="Critério $\\Theta = 0.5$")
    ax1.scatter([fo_final], [theta_num_final], color="#d62728", zorder=5)
    ax1.annotate(
        f"Fo = {fo_final:.3f}\n$\\Theta$ = {theta_num_final:.4f}",
        xy=(fo_final, theta_num_final),
        xytext=(fo_final - 0.065, theta_num_final + 0.08),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
        fontweight="bold",
        color="#8c1d1d",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d62728", lw=0.8)
    )
    ax1.set_title("Resfriamento da Face Isolada ($X = 1$)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Número de Fourier ($Fo = \\alpha t / L^2$)", fontsize=11)
    ax1.set_ylabel("Temperatura Adimensional ($\\Theta$)", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Painel Direito: Perfis Espaciais em Diferentes Instantes
    x_fino = np.linspace(0.0, 1.0, 200)
    cores = ["#7f8c8d", "#2980b9", "#27ae60", "#f39c12", "#8e44ad", "#c0392b"]
    for idx, (fo_inst, perfil_num) in enumerate(perfis.items()):
        cor = cores[idx % len(cores)]
        ax2.plot(x_nodes, perfil_num, "o", color=cor, markersize=4, label=f"MVF $Fo = {fo_inst:.3f}$")
        ax2.plot(x_fino, solucao_analitica(x_fino, fo_inst), "-", color=cor, linewidth=1.5, alpha=0.85)

    ax2.axhline(0.5, color="gray", linestyle=":", alpha=0.7)
    ax2.set_title("Perfis Espaciais $\\Theta(X, Fo)$ (Pontos: MVF | Linhas: Analítica)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Posição Adimensional ($X = x / L$)", fontsize=11)
    ax2.set_ylabel("Temperatura Adimensional ($\\Theta$)", fontsize=11)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc="upper left")

    plt.tight_layout()
    if salvar_figuras:
        plt.savefig("resultados_conducao_1d_mvf.png", dpi=300)
        print("Figura salva com sucesso: 'resultados_conducao_1d_mvf.png'")
    plt.show()


if __name__ == "__main__":
    gerar_relatorio_e_graficos(nv_ref=40, dFo_ref=0.001, salvar_figuras=True)
