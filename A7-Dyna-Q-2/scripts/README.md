# Scripts — Dyna-Q no labirinto (tema A7)

Três scripts, todos com `numpy` (o `matplotlib` só desenha a figura, que pode ser dispensada com `--sem-figura`, exceto no terceiro script). Os agentes e o labirinto vivem em `dyna_q.py`, e os outros dois o importam, então **os três arquivos ficam na mesma pasta**.

| Script | Para quê | Seção do README |
|---|---|---|
| [`dyna_q.py`](./dyna_q.py) | O agente Dyna-Q e o duelo $n = 0$ (Q-learning) × $n = 5$ × $n = 50$ | § 6, Figura 1 |
| [`dyna_q_varredura.py`](./dyna_q_varredura.py) | Varredura de $n$: quanta experiência real a computação compra | § 6, Figura 3 |
| [`dyna_q_politicas.py`](./dyna_q_politicas.py) | A política que cada agente já construiu no meio do episódio 2 (o mecanismo) | § 6, Figura 2 |

## Instalação

Em uma máquina limpa, a partir da pasta `A7-Dyna-Q/` (a que contém o `requirements.txt`):

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Testado em Python 3.13 (as versões fixadas têm pacotes prontos para Python 3.10 a 3.13).

Os comandos abaixo rodam **a partir de `A7-Dyna-Q/`**. Também funcionam de dentro de `scripts/`, porque as figuras vão sempre para `media/`, ao lado de `scripts/`. A semente é fixa (`--semente`, padrão 20261201) e cada execução $k$ usa `semente + k`, então a saída é reproduzível.

## 1. O duelo: planejar × não planejar

```bash
python scripts/dyna_q.py
python scripts/dyna_q.py --n 0 5 50 --sementes 30 --episodios 50
python scripts/dyna_q.py --n 0 10 --eps 0.3 --sem-figura
python scripts/dyna_q.py --rapido
```

Labirinto 6×9 do Exemplo 8.1 de Sutton & Barto, com 47 estados livres. Todos os valores de $n$ enfrentam o mesmo sorteio de ações: o primeiro episódio é **idêntico** para qualquer $n$. Leva de 10 a 15 segundos em CPU.

O que esperar com os valores padrão ($\alpha = 0{,}1$, $\varepsilon = 0{,}1$, $\gamma = 0{,}95$, 30 sementes, 50 episódios), média das sementes:

| $n$ | passos no ep. 1 | passos no ep. 2 | passos nos últimos 10 ep. | episódios até ≤ 20 passos |
|---:|---:|---:|---:|---:|
| 0 (Q-learning) | 690 | ~625 | ~17,7 | ~22 |
| 5 | 690 | ~186 | ~17,2 | ~4,6 |
| 50 | 690 | ~42 | ~17,3 | ~3,1 |

O livro relata que o agente sem planejamento leva ~25 episódios para chegar perto do ótimo, o de $n = 5$ cerca de 5 e o de $n = 50$ cerca de 3. Se o seu $n = 50$ não estiver perto de 3 episódios, algo está errado.

Três coisas para procurar na figura (`media/dyna_q_curvas.png`): a **faixa larga** do $n = 0$, onde sementes diferentes aprendem em ritmos muito diferentes; a queda quase **imediata** do $n = 50$, já no episódio 2; e o **mesmo patamar** final das três curvas, em ~17 passos (o ótimo é 14; a diferença vem de $\varepsilon = 0{,}1$). Planejar muda a velocidade, não o destino.

No modo `--rapido` (5 sementes, 30 episódios) o $n = 0$ ainda não terminou de convergir: ele mostra ~40 passos nos últimos 10 episódios, contra ~17 dos demais. É o esperado; use o modo completo para a figura final.

Opções (todas com valor padrão):

| Opção | Padrão | Significado |
|---|---|---|
| `--n` | `0 5 50` | passos de planejamento por passo real (`0` = Q-learning) |
| `--alfa`, `--alpha` | `0.1` | passo $\alpha$ |
| `--eps`, `--epsilon` | `0.1` | exploração $\varepsilon$ |
| `--gamma` | `0.95` | desconto $\gamma$ |
| `--episodios` | `50` | episódios por execução |
| `--sementes` | `30` | repetições (o livro usa 30; a rubrica pede no mínimo 5) |
| `--semente` | `20261201` | semente da primeira execução |
| `--sorteio` | `estado` | como o planejamento sorteia $(s, a)$: `estado` (caixa do livro) ou `par` (§ 8.4) |
| `--limiar` | `20` | um episódio "bom" tem no máximo este número de passos (ótimo = 14) |
| `--rapido` | desligado | 5 sementes e 30 episódios |
| `--sem-figura` | desligado | só imprime a tabela |
| `--saida` | `media/dyna_q_curvas.png` | caminho da figura |

Com `--sorteio par` (a outra descrição do livro) a tabela fica quase igual: ~4,8 episódios para $n = 5$ e ~3,2 para $n = 50$.

## 2. A varredura de $n$

```bash
python scripts/dyna_q_varredura.py
python scripts/dyna_q_varredura.py --n 0 1 5 20 100 --sementes 10
python scripts/dyna_q_varredura.py --eps 0.3 --sem-figura
```

Para cada $n$, mede quantos episódios e quantos **passos reais** o agente leva até o primeiro episódio com no máximo `--limiar` passos, e quantas atualizações de $Q$ isso custou (`passos reais × (1 + n)`). Leva cerca de 30 segundos.

O que esperar com os valores padrão (30 sementes):

| $n$ | episódios até o 1º bom | passos reais até lá | atualizações de $Q$ |
|---:|---:|---:|---:|
| 0 | ~21,8 | ~4300 | ~4300 |
| 1 | ~9,4 | ~1500 | ~3000 |
| 5 | ~4,6 | ~970 | ~5800 |
| 20 | ~3,7 | ~800 | ~16700 |
| 100 | ~3,0 | ~740 | ~74000 |

Na figura (`media/dyna_q_varredura.png`), repare em dois pontos: o **primeiro passo de planejamento** ($n = 1$) já corta os episódios em mais da metade, e depois de $n \approx 20$ as curvas quase não descem (**retorno decrescente**), enquanto o custo em computação continua subindo.

## 3. O mecanismo: a política no meio do episódio 2

```bash
python scripts/dyna_q_politicas.py
python scripts/dyna_q_politicas.py --n 0 5 50 --semente 7
```

Mostra, para cada $n$, a ação gulosa de cada célula no meio do segundo episódio (sem seta quando todos os $Q$ da célula são iguais), a meta `G`, o início `S` e o agente (quadrado preto). É **uma única execução**, não uma média. Leva ~1 segundo.

Com os valores padrão, deve imprimir: $n = 0$, episódio 2 com 452 passos e **1** célula com seta; $n = 50$, episódio 2 com 53 passos e **22** células com seta. Na figura (`media/dyna_q_politicas.png`), sem planejamento só a célula vizinha da meta tem política; com planejamento, um caminho de setas já se estende quase até o início.

## No Google Colab

Os scripts ignoram os argumentos extras que o kernel do Colab/Jupyter injeta, então estes dois jeitos funcionam:

```
!python scripts/dyna_q.py --rapido
%run scripts/dyna_q.py --n 0 5 50
```

## Sugestões de extensão

- Trocar o labirinto pelo de bloqueio ou de atalho (Exemplos 8.2 e 8.3 do livro) e ver o Dyna-Q **falhar**: é o ponto de partida do Dyna-Q+ (tema A8).
- Tornar o ambiente estocástico (por exemplo, a ação escorrega com 10% de chance) e comparar o modelo que guarda a última transição com um que guarda contagens.
- Substituir o sorteio uniforme por uma fila de prioridade (*prioritized sweeping*, tema A9) e medir quantas atualizações poupa.
