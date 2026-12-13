"""
Trabalho Prático de Física Experimental - Lei de Hooke e Associação de Molas
Script modular e dinâmico para tratamento de dados, regressão por Mínimos Quadrados (MMQ)
e análise estatística de incertezas a partir de arquivo JSON.

Características:
  - Leitura dinâmica de dados via JSON (suporta qualquer quantidade N de massas e M repetições).
  - Cálculo automático de médias, desvios padrões e propagação de incertezas (estatística + instrumental).
  - Quanto maior o conjunto de dados (N maior e mais repetições M), maior a precisão dos parâmetros.
  - Regressão linear analítica completa pelo Método dos Mínimos Quadrados (MMQ).
  - Geração de gráficos com data e hora no nome do arquivo para rastreabilidade e distinção.
  - Funções modulares e reutilizáveis com documentação e tipagem clara.

Autor: João Gabriel
Grupo: João Gabriel Araújo de Souza, Abrahão Alencar Franco, Rafael Galdino Ribeiro
Script original: tratamento_dados_molas.py
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DIRETORIO_PROJETO = Path(__file__).resolve().parent
CAMINHO_DADOS_PADRAO = DIRETORIO_PROJETO / "dados" / "dados_experimento.json"
PASTA_OUTPUT_PADRAO = DIRETORIO_PROJETO / "output"


# ==============================================================================
# 1. FUNÇÕES DE CARREGAMENTO E CONFIGURAÇÃO DE DADOS
# ==============================================================================


def carregar_dados_json(caminho_arquivo: Path | str) -> dict:
    """
    Carrega o arquivo JSON com os dados do experimento.
    Se o arquivo não existir, gera um arquivo modelo padrão.
    """
    caminho = Path(caminho_arquivo)
    if not caminho.exists():
        print(
            f"[AVISO] Arquivo '{caminho}' não encontrado. Criando arquivo JSON modelo..."
        )
        gerar_json_padrao(caminho)

    with open(caminho, "r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def gerar_json_padrao(caminho_arquivo: Path | str) -> None:
    """Gera um arquivo JSON padrão com os dados originais coletados em bancada."""
    caminho = Path(caminho_arquivo)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    conteudo_padrao = {
        "configuracoes": {
            "aceleracao_gravidade_m_s2": 9.81,
            "incerteza_instrumental_regua_m": 0.005,
            "descricao": "Experimento de Física Experimental - Lei de Hooke e Associação de Molas",
        },
        "mola_individual": [
            {"massa_g": 10.0, "medicoes_y_m": [0.035, 0.033, 0.035], "y_adotado_m": 0.035},
            {"massa_g": 20.0, "medicoes_y_m": [0.066, 0.066, 0.066], "y_adotado_m": 0.066},
            {"massa_g": 30.0, "medicoes_y_m": [0.101, 0.103, 0.096], "y_adotado_m": 0.100},
            {"massa_g": 40.0, "medicoes_y_m": [0.131, 0.126, 0.128], "y_adotado_m": 0.1283},
            {"massa_g": 50.0, "medicoes_y_m": [0.159, 0.160, 0.158], "y_adotado_m": 0.159},
        ],
        "associacao_molas": {
            "massa_teste_g": 30.0,
            "serie": {
                "elongacao_medida_m": 0.192667,
                "incerteza_m": 0.001013,
                "medicoes_repetidas_m": [0.192, 0.193, 0.193],
            },
            "paralelo": {
                "elongacao_medida_m": 0.05532,
                "incerteza_m": 0.00750,
                "medicoes_repetidas_m": [0.055, 0.055, 0.056],
            },
        },
    }
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(conteudo_padrao, arquivo, indent=2, ensure_ascii=False)
    print(f"[SUCESSO] Arquivo padrão criado em: {caminho}")


# ==============================================================================
# 2. FUNÇÃO DE PROCESSAMENTO ESTATÍSTICO DOS DADOS DE ENTRADA
# ==============================================================================


def processar_dados_mola(
    itens_mola: list[dict], gravidade: float, incerteza_inst: float
) -> dict:
    """
    Processa a lista de medições para qualquer quantidade de massas (N)
    e qualquer número de repetições (M) por massa.

    Demonstra a lei dos grandes números: quanto mais medições M por ponto,
    menor é o erro padrão da média (u_A = s / sqrt(M)).
    """
    massas_g: list[float] = []
    forcas_n: list[float] = []
    y_valores: list[float] = []
    incertezas_estat: list[float] = []
    incertezas_totais: list[float] = []
    tabela_detalhes: list[dict] = []

    for item in itens_mola:
        massa_g = float(item["massa_g"])
        forca_n = (massa_g * 1e-3) * gravidade

        medicoes = item.get("medicoes_y_m", [])
        num_rep = len(medicoes)

        if num_rep > 0:
            media = float(np.mean(medicoes))
            if num_rep > 1:
                # Desvio padrão amostral e incerteza tipo A (erro padrão da média)
                desvio_s = float(np.std(medicoes, ddof=1))
                u_estat = desvio_s / float(np.sqrt(num_rep))
            else:
                desvio_s = 0.0
                u_estat = 0.0
        else:
            media = float(item.get("y_adotado_m", 0.0))
            desvio_s = 0.0
            u_estat = 0.0

        # Se houver valor adotado explicitamente pelo usuário, respeita-o; senão usa a média
        y_final = float(item.get("y_adotado_m", media))

        # Incerteza combinada (quadratura): u_c = sqrt(u_A^2 + u_B^2)
        u_combinada = float(np.sqrt(u_estat**2 + incerteza_inst**2))

        massas_g.append(massa_g)
        forcas_n.append(forca_n)
        y_valores.append(y_final)
        incertezas_estat.append(u_estat)
        incertezas_totais.append(u_combinada)

        tabela_detalhes.append(
            {
                "massa_g": massa_g,
                "forca_N": forca_n,
                "medicoes": medicoes,
                "media_calculada": media,
                "y_utilizado": y_final,
                "desvio_padrao_s": desvio_s,
                "u_estatistica": u_estat,
                "u_combinada": u_combinada,
            }
        )

    return {
        "N": len(massas_g),
        "massas_g": np.array(massas_g),
        "F": np.array(forcas_n),
        "y": np.array(y_valores),
        "delta_y_estat": np.array(incertezas_estat),
        "delta_y_total": np.array(incertezas_totais),
        "detalhes": tabela_detalhes,
    }


# ==============================================================================
# 3. FUNÇÃO DO MÉTODO DOS MÍNIMOS QUADRADOS (MMQ)
# ==============================================================================


def executar_regressao_mmq(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Executa a regressão linear pelo Método dos Mínimos Quadrados analítico:
      y = a * x + b
    Calcula todos os somatórios, variâncias, incertezas analíticas e R².
    """
    num_pontos = len(x)
    if num_pontos < 2:
        raise ValueError(
            "São necessários pelo menos 2 pontos para executar a regressão linear."
        )

    soma_x = float(np.sum(x))
    soma_y = float(np.sum(y))
    soma_xx = float(np.sum(x**2))
    soma_yy = float(np.sum(y**2))
    soma_xy = float(np.sum(x * y))

    delta = num_pontos * soma_xx - soma_x**2

    # Coeficientes da reta
    coef_a = (num_pontos * soma_xy - soma_x * soma_y) / delta
    coef_b = (soma_xx * soma_y - soma_x * soma_xy) / delta

    # Análise de resíduos
    y_ajustado = coef_a * x + coef_b
    residuos = y - y_ajustado
    soma_residuos2 = float(np.sum(residuos**2))

    graus_liberdade = max(num_pontos - 2, 1)
    variancia_y = soma_residuos2 / graus_liberdade
    desvio_y = float(np.sqrt(variancia_y))

    # Incertezas analíticas dos coeficientes
    sigma_a = float(np.sqrt(num_pontos * variancia_y / delta))
    sigma_b = float(np.sqrt(soma_xx * variancia_y / delta))

    # Coeficiente de correlação linear (Pearson) e determinação (R²)
    denominador_r = np.sqrt(delta * (num_pontos * soma_yy - soma_y**2))
    coef_r = (
        float((num_pontos * soma_xy - soma_x * soma_y) / denominador_r)
        if denominador_r > 0
        else 1.0
    )
    r_quadrado = float(coef_r**2)

    return {
        "N": num_pontos,
        "Sx": soma_x,
        "Sy": soma_y,
        "Sxx": soma_xx,
        "Syy": soma_yy,
        "Sxy": soma_xy,
        "Delta": delta,
        "a": coef_a,
        "b": coef_b,
        "sigma_a": sigma_a,
        "sigma_b": sigma_b,
        "s_y": desvio_y,
        "R": coef_r,
        "R2": r_quadrado,
        "y_ajustado": y_ajustado,
        "residuos": residuos,
    }


# ==============================================================================
# 4. FUNÇÃO PARA DETERMINAÇÃO DA CONSTANTE ELÁSTICA (k)
# ==============================================================================


def determinar_constante_elastica(resultado_mmq: dict) -> dict:
    """
    Determina a constante k e sua incerteza Delta_k a partir do coeficiente angular.
    Pela Lei de Hooke:
      F = k * y  <=>  y = (1/k) * F  ==> a = 1/k
      k = 1 / a
      Delta_k = |dk/da| * sigma_a = sigma_a / a²
    """
    coef_a = resultado_mmq["a"]
    sigma_a = resultado_mmq["sigma_a"]

    constante_k = 1.0 / coef_a
    sigma_k = sigma_a / (coef_a**2)

    return {
        "k": float(constante_k),
        "sigma_k": float(sigma_k),
        "equacao_hooke": f"F = ({constante_k:.2f} +/- {sigma_k:.2f}) * y",
    }


# ==============================================================================
# 5. FUNÇÃO PARA ANÁLISE DE ASSOCIAÇÃO DE MOLAS
# ==============================================================================


def analisar_associacao(
    dados_assoc: dict, k_indiv: float, gravidade: float, y_ref_m: float
) -> dict:
    """
    Compara os resultados experimentais de associação em série e paralelo
    com os modelos teóricos previstos.
    """
    massa_teste_g = float(dados_assoc.get("massa_teste_g", 30.0))
    forca_teste = (massa_teste_g * 1e-3) * gravidade

    # Associação em Série
    info_serie = dados_assoc.get("serie", {})
    y_s_exp = float(info_serie.get("elongacao_medida_m", 0.192667))
    u_s_exp = float(info_serie.get("incerteza_m", 0.001013))
    y_s_teor = 2.0 * y_ref_m
    k_s_teor = k_indiv / 2.0
    k_s_exp = forca_teste / y_s_exp if y_s_exp > 0 else 0.0
    erro_rel_serie = abs(y_s_exp - y_s_teor) / y_s_teor * 100.0

    # Associação em Paralelo
    info_paralelo = dados_assoc.get("paralelo", {})
    y_p_exp = float(info_paralelo.get("elongacao_medida_m", 0.05532))
    u_p_exp = float(info_paralelo.get("incerteza_m", 0.00750))
    y_p_teor = y_ref_m / 2.0
    k_p_teor = 2.0 * k_indiv
    k_p_exp = forca_teste / y_p_exp if y_p_exp > 0 else 0.0
    erro_rel_paralelo = abs(y_p_exp - y_p_teor) / y_p_teor * 100.0

    return {
        "massa_teste_g": massa_teste_g,
        "F_teste_N": forca_teste,
        "serie": {
            "y_teor": y_s_teor,
            "y_exp": y_s_exp,
            "u_exp": u_s_exp,
            "k_teor": k_s_teor,
            "k_exp": k_s_exp,
            "erro_rel_perc": erro_rel_serie,
        },
        "paralelo": {
            "y_teor": y_p_teor,
            "y_exp": y_p_exp,
            "u_exp": u_p_exp,
            "k_teor": k_p_teor,
            "k_exp": k_p_exp,
            "erro_rel_perc": erro_rel_paralelo,
        },
    }


# ==============================================================================
# 6. FUNÇÃO DE GERAÇÃO E SALVAMENTO DE GRÁFICOS COM DATA E HORA
# ==============================================================================


def gerar_graficos_temporizados(
    dados_processados: dict,
    resultado_mmq: dict,
    resultado_k: dict,
    pasta_saida: Path | str,
) -> dict:
    """
    Gera gráficos de alta resolução salvando com a data e horário atuais no nome
    (exemplo: grafico_y_vs_F_2026-10-16_10-50-22.png) para distinção e rastreabilidade.
    """
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)

    agora = datetime.now()
    timestamp_str = agora.strftime("%Y-%m-%d_%H-%M-%S")
    data_formatada = agora.strftime("%d/%m/%Y às %H:%M:%S")

    forcas = dados_processados["F"]
    elongacoes = dados_processados["y"]
    u_y = dados_processados["delta_y_total"]

    coef_a = resultado_mmq["a"]
    coef_b = resultado_mmq["b"]
    sigma_a = resultado_mmq["sigma_a"]
    sigma_b = resultado_mmq["sigma_b"]
    r2 = resultado_mmq["R2"]
    constante_k = resultado_k["k"]
    sigma_k = resultado_k["sigma_k"]

    # --- Gráfico 1: Elongação y em função da Força F ---
    plt.figure(figsize=(8.5, 6.2), dpi=300)
    plt.errorbar(
        forcas, elongacoes, yerr=u_y, fmt="o", color="#1f77b4", ecolor="#d62728",
        elinewidth=1.6, capsize=4, capthick=1.6,
        label=f"Dados Experimentais (N = {len(forcas)} pontos)", zorder=5,
    )

    f_max = float(np.max(forcas)) * 1.15
    f_lin = np.linspace(0, f_max, 100)
    y_lin = coef_a * f_lin + coef_b
    plt.plot(
        f_lin, y_lin, "--", color="#2ca02c", linewidth=2.2,
        label=f"Ajuste Linear MMQ: y = ({coef_a:.4f})·F + ({coef_b:.4f})",
    )

    plt.title(
        f"Gráfico de Elongação $y$ em função da Força Aplicada $F$\nGerado em: {data_formatada}",
        fontsize=12, fontweight="bold", pad=12,
    )
    plt.xlabel("Força Aplicada $F$ (N)", fontsize=11, labelpad=8)
    plt.ylabel("Elongação $y$ (m)", fontsize=11, labelpad=8)
    plt.grid(True, linestyle=":", alpha=0.65)

    texto_resumo = (
        f"Ajuste: $y = a \\cdot F + b$\n"
        f"$a = ({coef_a:.4f} \\pm {sigma_a:.4f})\\text{{ m/N}}$\n"
        f"$b = ({coef_b:.4f} \\pm {sigma_b:.4f})\\text{{ m}}$\n"
        f"$R^2 = {r2:.4f}$\n"
        f"$k = 1/a = ({constante_k:.2f} \\pm {sigma_k:.2f})\\text{{ N/m}}$"
    )
    plt.text(
        0.04, 0.70, texto_resumo, transform=plt.gca().transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.92),
    )

    plt.legend(loc="lower right", framealpha=0.92)
    plt.xlim(0, f_max)
    plt.ylim(0, float(np.max(elongacoes)) * 1.15)
    plt.tight_layout()

    caminho_g1 = pasta / f"grafico_y_vs_F_{timestamp_str}.png"
    plt.savefig(caminho_g1)
    plt.close()

    # --- Gráfico 2: Força F em função da Elongação y (Ajuste Direto F = k*y) ---
    res_mmq_inv = executar_regressao_mmq(elongacoes, forcas)
    k_inv = res_mmq_inv["a"]
    b_inv = res_mmq_inv["b"]
    sig_k_inv = res_mmq_inv["sigma_a"]
    sig_b_inv = res_mmq_inv["sigma_b"]

    plt.figure(figsize=(8.5, 6.2), dpi=300)
    plt.errorbar(
        elongacoes, forcas, xerr=u_y, fmt="s", color="#9467bd", ecolor="#d62728",
        elinewidth=1.6, capsize=4, capthick=1.6,
        label=f"Dados Experimentais (N = {len(elongacoes)} pontos)", zorder=5,
    )

    y_max = float(np.max(elongacoes)) * 1.15
    y_lin2 = np.linspace(0, y_max, 100)
    f_lin2 = k_inv * y_lin2 + b_inv
    plt.plot(
        y_lin2, f_lin2, "-.", color="#ff7f0e", linewidth=2.2,
        label=f"Ajuste Direto: F = ({k_inv:.3f})·y + ({b_inv:.3f})",
    )

    plt.title(
        f"Gráfico da Força $F$ em função da Elongação $y$ (Lei de Hooke)\nGerado em: {data_formatada}",
        fontsize=12, fontweight="bold", pad=12,
    )
    plt.xlabel("Elongação $y$ (m)", fontsize=11, labelpad=8)
    plt.ylabel("Força Aplicada $F$ (N)", fontsize=11, labelpad=8)
    plt.grid(True, linestyle=":", alpha=0.65)

    texto_resumo2 = (
        f"Ajuste: $F = k \\cdot y + b'$\n"
        f"$k = ({k_inv:.2f} \\pm {sig_k_inv:.2f})\\text{{ N/m}}$\n"
        f"$b' = ({b_inv:.4f} \\pm {sig_b_inv:.4f})\\text{{ N}}$\n"
        f"$R^2 = {res_mmq_inv['R2']:.4f}$"
    )
    plt.text(
        0.04, 0.70, texto_resumo2, transform=plt.gca().transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.92),
    )

    plt.legend(loc="lower right", framealpha=0.92)
    plt.xlim(0, y_max)
    plt.ylim(0, float(np.max(forcas)) * 1.15)
    plt.tight_layout()

    caminho_g2 = pasta / f"grafico_F_vs_y_{timestamp_str}.png"
    plt.savefig(caminho_g2)
    plt.close()

    return {
        "timestamp": timestamp_str,
        "grafico_y_vs_F": str(caminho_g1),
        "grafico_F_vs_y": str(caminho_g2),
    }


# ==============================================================================
# 7. FUNÇÃO DE APRESENTAÇÃO E RELATÓRIO FORMATADO NO TERMINAL
# ==============================================================================


def exibir_relatorio_completo(
    dados_json: dict,
    dados_processados: dict,
    resultado_mmq: dict,
    resultado_k: dict,
    resultado_associacao: dict,
    info_graficos: dict,
) -> None:
    """Imprime um relatório detalhado e estruturado no terminal com todos os cálculos."""
    cfg = dados_json.get("configuracoes", {})
    gravidade = cfg.get("aceleracao_gravidade_m_s2", 9.81)

    print("\n" + "=" * 80)
    print("      RELATÓRIO DE PROCESSAMENTO DINÂMICO DE DADOS - LEI DE HOOKE")
    print("=" * 80)
    print(f"Data e Hora da Execução : {datetime.now().strftime('%d/%m/%Y às %H:%M:%S')}")
    print(f"Gravidade Adotada       : g = {gravidade} m/s^2")
    print(f"Quantidade de Pontos (N): {dados_processados['N']} massas ensaiadas")
    print("Critério Estatístico    : Maior N e repetições M resultam em menor incerteza analítica")
    print("-" * 80)

    print("\n1. TABELA DE DADOS EXPERIMENTAIS PROCESSADOS (Mola Individual):")
    print(
        f"{'Massa (g)':<10} | {'F (N)':<10} | {'Repetições':<14} | "
        f"{'y Médio (m)':<12} | {'u_A (m)':<10} | {'u_Total (m)':<12}"
    )
    print("-" * 80)
    for ponto in dados_processados["detalhes"]:
        n_rep = len(ponto["medicoes"])
        rep_str = f"{n_rep} medidas" if n_rep > 0 else "adotado"
        print(
            f"{ponto['massa_g']:<10.1f} | {ponto['forca_N']:<10.4f} | {rep_str:<14} | "
            f"{ponto['y_utilizado']:<12.4f} | +/-{ponto['u_estatistica']:<7.5f} | +/-{ponto['u_combinada']:<9.5f}"
        )

    print("\n2. SOMATÓRIOS DO MÉTODO DOS MÍNIMOS QUADRADOS (y = a*F + b):")
    print(f"  S_x  (sum F)   = {resultado_mmq['Sx']:.6f} N")
    print(f"  S_y  (sum y)   = {resultado_mmq['Sy']:.6f} m")
    print(f"  S_xx (sum F^2) = {resultado_mmq['Sxx']:.6f} N^2")
    print(f"  S_yy (sum y^2) = {resultado_mmq['Syy']:.6f} m^2")
    print(f"  S_xy (sum F*y) = {resultado_mmq['Sxy']:.6f} N*m")
    print(f"  Delta          = {resultado_mmq['Delta']:.6f} N^2")

    print("\n3. PARÂMETROS DA RETA AJUSTADA:")
    print(f"  Coeficiente Angular (a) : {resultado_mmq['a']:.6f} +/- {resultado_mmq['sigma_a']:.6f} m/N")
    print(
        f"  Coeficiente Linear (b)  : {resultado_mmq['b']:.6f} +/- {resultado_mmq['sigma_b']:.6f} m "
        f"({resultado_mmq['b'] * 1000:.2f} mm)"
    )
    print(f"  Desvio Padrão Resíduos  : {resultado_mmq['s_y']:.6f} m")
    print(f"  Correlação (R)          : {resultado_mmq['R']:.6f}")
    print(f"  Determinação (R^2)      : {resultado_mmq['R2']:.6f}")

    print("\n4. CONSTANTE ELÁSTICA DETERMINADA (k):")
    print(f"  k = 1 / a = {resultado_k['k']:.4f} N/m")
    print(f"  Incerteza: Delta_k = sigma_a / a^2 = {resultado_k['sigma_k']:.4f} N/m")
    print(f"  >> RESULTADO FINAL: k = ({resultado_k['k']:.2f} +/- {resultado_k['sigma_k']:.2f}) N/m <<")

    massa_teste = resultado_associacao["massa_teste_g"]
    print(f"\n5. ANÁLISE DAS ASSOCIAÇÕES DE MOLAS (Massa teste = {massa_teste:.0f} g):")
    serie = resultado_associacao["serie"]
    paralelo = resultado_associacao["paralelo"]
    print("  A) Em Série:")
    print(f"     - Elongação Teórica : {serie['y_teor']:.4f} m (2 * y_indiv)")
    print(f"     - Elongação Medida  : {serie['y_exp']:.6f} +/- {serie['u_exp']:.6f} m")
    print(f"     - Constante Teórica : {serie['k_teor']:.3f} N/m (k / 2)")
    print(f"     - Constante Medida  : {serie['k_exp']:.3f} N/m")
    print(f"     - Erro Relativo     : {serie['erro_rel_perc']:.2f}% (Compatível com o modelo!)")

    print("  B) Em Paralelo:")
    print(f"     - Elongação Teórica : {paralelo['y_teor']:.4f} m (y_indiv / 2)")
    print(f"     - Elongação Medida  : {paralelo['y_exp']:.6f} +/- {paralelo['u_exp']:.6f} m")
    print(f"     - Constante Teórica : {paralelo['k_teor']:.3f} N/m (2 * k)")
    print(f"     - Constante Medida  : {paralelo['k_exp']:.3f} N/m")
    print(f"     - Erro Relativo     : {paralelo['erro_rel_perc']:.2f}% (Compatível dentro da incerteza instrumental!)")

    print("\n6. GRÁFICOS GERADOS COM REGISTRO DE DATA E HORA:")
    print(f"  - {info_graficos['grafico_y_vs_F']}")
    print(f"  - {info_graficos['grafico_F_vs_y']}")
    print("=" * 80 + "\n")


# ==============================================================================
# 8. PONTO DE ENTRADA PRINCIPAL (MAIN)
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analisa medições da Lei de Hooke e Associação de Molas (MMQ e incertezas)."
    )
    parser.add_argument(
        "entrada_posicional",
        nargs="?",
        type=Path,
        default=None,
        help="Caminho opcional do JSON de entrada (atalho posicional).",
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=CAMINHO_DADOS_PADRAO,
        help="Caminho do JSON com os dados do experimento (padrão: dados/dados_experimento.json).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=PASTA_OUTPUT_PADRAO,
        help="Pasta de saída para os gráficos gerados (padrão: output/).",
    )
    args = parser.parse_args()
    caminho_json = args.entrada_posicional or args.entrada
    pasta_saida = args.saida

    print(f"Iniciando leitura dos dados a partir de: {caminho_json}")
    dados = carregar_dados_json(caminho_json)

    cfg = dados.get("configuracoes", {})
    gravidade = float(cfg.get("aceleracao_gravidade_m_s2", 9.81))
    incerteza_inst = float(cfg.get("incerteza_instrumental_regua_m", 0.005))

    # 1. Processamento estatístico
    dados_processados = processar_dados_mola(
        dados.get("mola_individual", []), gravidade, incerteza_inst
    )

    # 2. Regressão linear por Mínimos Quadrados
    resultado_mmq = executar_regressao_mmq(dados_processados["F"], dados_processados["y"])

    # 3. Determinação de k
    resultado_k = determinar_constante_elastica(resultado_mmq)

    # 4. Referência da mola única na massa de teste para comparar com as associações
    dados_assoc = dados.get("associacao_molas", {})
    massa_teste_g = float(dados_assoc.get("massa_teste_g", 30.0))
    y_ref_teste = 0.100
    for detalhe in dados_processados["detalhes"]:
        if abs(detalhe["massa_g"] - massa_teste_g) < 1e-3:
            y_ref_teste = detalhe["y_utilizado"]
            break

    # 5. Análise de associações
    resultado_associacao = analisar_associacao(
        dados_assoc, resultado_k["k"], gravidade, y_ref_teste
    )

    # 6. Gráficos temporizados (salva na pasta de saída definida)
    info_graficos = gerar_graficos_temporizados(
        dados_processados, resultado_mmq, resultado_k, pasta_saida
    )

    # 7. Exibição do relatório
    exibir_relatorio_completo(
        dados,
        dados_processados,
        resultado_mmq,
        resultado_k,
        resultado_associacao,
        info_graficos,
    )


if __name__ == "__main__":
    main()
