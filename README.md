# Experimento de Física Experimental — Lei de Hooke e Associação de Molas

Script modular em Python para tratamento estatístico de dados experimentais da **Lei de Hooke** e **Associação de Molas (Série e Paralelo)**, com regressão linear pelo **Método dos Mínimos Quadrados (MMQ)**, propagação de incertezas (tipo A e instrumental) e geração automática de gráficos com registro de data e hora.

**Autor:** João Gabriel Araújo de Souza  
**Grupo:** João Gabriel Araújo de Souza, Abrahão Alencar Franco, Rafael Galdino Ribeiro

## Estrutura do Projeto

O projeto separa os **dados coletados**, o **script de análise** e os **outputs de exemplo** (gráficos gerados):

```text
03-experimento-lei-de-hooke/
├── dados/
│   └── dados_experimento.json                     # [Entrada] Configurações e medições de bancada
├── output/
│   ├── grafico_y_vs_F_YYYY-MM-DD_HH-MM-SS.png     # [Saída de exemplo] Elongação (y) vs Força (F)
│   └── grafico_F_vs_y_YYYY-MM-DD_HH-MM-SS.png     # [Saída de exemplo] Força (F) vs Elongação (y)
├── analise_lei_hooke.py                           # Script principal (original: tratamento_dados_molas.py)
├── requirements.txt
└── README.md
```

## O que o script calcula

1. **Processamento estatístico:** média, desvio padrão amostral, erro padrão da média ($u_A$) e incerteza combinada ($u_c = \sqrt{u_A^2 + u_{\text{inst}}^2}$).
2. **Regressão Linear (MMQ):** ajusta $y = a \cdot F + b$ e $F = k \cdot y + b'$, calculando $R$, $R^2$, desvio residual e incertezas analíticas.
3. **Constante elástica ($k$):** obtém $k = 1/a$ e propaga $\Delta k = \sigma_a / a^2$.
4. **Associação de molas:** compara valores experimentais e teóricos para configurações em **série** ($k_{\text{eq}} = k/2$) e **paralelo** ($k_{\text{eq}} = 2k$).
5. **Relatório e gráficos:** exibe o relatório completo no terminal e salva os gráficos com timestamp na pasta `output/`.

## Como executar com os dados de exemplo

```bash
pip install -r requirements.txt
python analise_lei_hooke.py
```

## Como replicar com outro experimento

Você pode passar outro arquivo JSON de entrada e outra pasta de saída pelos argumentos `--entrada` e `--saida` (ou passar o caminho do JSON diretamente como argumento posicional):

```bash
python analise_lei_hooke.py --entrada caminho/outro_experimento.json --saida outra_pasta_output
```

### Estrutura esperada do JSON de entrada

```json
{
  "configuracoes": {
    "aceleracao_gravidade_m_s2": 9.81,
    "incerteza_instrumental_regua_m": 0.005,
    "descricao": "Descrição do experimento"
  },
  "mola_individual": [
    {
      "massa_g": 10.0,
      "medicoes_y_m": [0.035, 0.033, 0.035],
      "y_adotado_m": 0.035
    }
  ],
  "associacao_molas": {
    "massa_teste_g": 30.0,
    "serie": { "elongacao_medida_m": 0.192667, "incerteza_m": 0.001013 },
    "paralelo": { "elongacao_medida_m": 0.05532, "incerteza_m": 0.00750 }
  }
}
```

- O script suporta qualquer quantidade $N$ de massas em `mola_individual` e qualquer quantidade $M$ de repetições em `medicoes_y_m`.
- Se `y_adotado_m` não for informado, o script utiliza automaticamente a média de `medicoes_y_m`.
