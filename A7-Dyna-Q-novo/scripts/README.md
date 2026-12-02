# Scripts — Dyna-Q no labirinto (Sutton & Barto, Exemplo 8.1)

Todos os comandos abaixo são executados **a partir da pasta `A7-Dyna-Q/`** (a que contém o `requirements.txt`).

## Instalação

Testado em Python 3.13 com ambiente virtual limpo (as versões fixadas têm pacotes prontos para Python 3.10 a 3.13).

```bash
pip install -r requirements.txt
```

## Comando exato

Experimento completo (10 sementes, 50 episódios, n = 0, 5, 50). Leva poucos segundos em CPU:

```bash
python scripts/dyna_q.py
```

Modo reduzido (5 sementes, 30 episódios):

```bash
python scripts/dyna_q.py --rapido
```

A figura é salva em `media/dyna_q_curvas.png`, qualquer que seja o diretório de onde o script é chamado (mude com `--saida`).

## Parâmetros principais

| Opção | Padrão | Significado |
|---|---|---|
| `--n` | `0 5 50` | passos de planejamento por passo real (`0` = Q-learning puro) |
| `--alpha` | `0.1` | taxa de aprendizado $\alpha$ |
| `--epsilon` | `0.1` | exploração $\varepsilon$ |
| `--gamma` | `0.95` | desconto $\gamma$ |
| `--episodios` | `50` | episódios por execução |
| `--sementes` | `10` | número de sementes (o mínimo para experimentos tabulares é 5) |
| `--semente-base` | `0` | primeira semente; as demais são consecutivas |
| `--rapido` | desligado | modo reduzido: 5 sementes e 30 episódios |
| `--saida` | `media/dyna_q_curvas.png` | caminho da figura gerada |

Exemplo com outros valores: `python scripts/dyna_q.py --n 0 20 --epsilon 0.3 --sementes 5`.

## O que esperar de cada execução

Com os valores padrão, a saída deve ser parecida com esta (variam um pouco com a semente):

```
n=  0: episódio 2 ->   605.0 passos | últimos 10 episódios ->   17.5 passos
n=  5: episódio 2 ->   186.3 passos | últimos 10 episódios ->   16.4 passos
n= 50: episódio 2 ->    40.0 passos | últimos 10 episódios ->   17.5 passos
figura salva em .../media/dyna_q_curvas.png
```

- No primeiro episódio todos andam ao acaso (centenas de passos).
- No segundo episódio, quanto maior o $n$, menos passos: com $n = 50$ o agente já está perto do caminho curto.
- Depois de uns 30 episódios as três curvas se encontram perto de 17 passos. O caminho mais curto do labirinto tem 14 passos, e os passos a mais vêm da exploração $\varepsilon = 0{,}1$.
- A curva de $n = 0$ (Q-learning) tem faixa de variação muito maior entre sementes.

Se a curva de $n = 50$ não cair para algo próximo de 40 passos no episódio 2, algo está errado.

## Rodando no Google Colab

O script ignora os argumentos extras que o kernel do Colab/Jupyter injeta, então os dois jeitos funcionam:

```
!python scripts/dyna_q.py --rapido
%run scripts/dyna_q.py --n 0 5 50
```
