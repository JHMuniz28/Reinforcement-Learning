"""
A politica que cada agente ja construiu no meio do segundo episodio (secao 8.2).

Mostra o MECANISMO por tras da figura de aprendizado: sem planejamento (n = 0) o
valor da meta so anda um estado para tras por episodio, entao no meio do episodio
2 so a ultima celula antes da meta tem seta; com planejamento (n = 50) o modelo
propaga o valor por varias celulas enquanto o agente ainda esta perto do inicio.

Cada painel mostra a acao gulosa de cada celula (sem seta quando todos os valores
Q da celula sao iguais), a meta G, o inicio S e a posicao do agente (quadrado preto).
E a mesma ideia da figura do livro "Policies found by planning and nonplanning
Dyna-Q agents halfway through the second episode" (secao 8.2).

O meio do episodio 2 e calculado por agente: roda-se uma vez para medir quantos
passos o episodio 2 tem e outra, identica (mesma semente), parando na metade.

Mostra uma unica execucao (uma semente), nao uma media.

Requer numpy e matplotlib.

Usar:
    python dyna_q_politicas.py
    python dyna_q_politicas.py --n 0 5 50 --semente 7
"""

import argparse
import os

import numpy as np
from matplotlib.patches import Rectangle

from dyna_q import ACOES, PASTA_MEDIA, DynaQ, Labirinto, adiciona_argumentos_comuns

SETAS = {0: "\u2191", 1: "\u2193", 2: "\u2190", 3: "\u2192"}   # cima, baixo, esquerda, direita


def meio_do_episodio_2(n, args):
    """Devolve (agente, S_t, passos do episodio 2) parado na metade do episodio 2."""
    def novo():
        return DynaQ(Labirinto(), n, args.alpha, args.epsilon, args.gamma, args.semente, args.sorteio)

    medidor = novo()
    medidor.episodio()
    passos_ep2, _, _ = medidor.episodio()

    agente = novo()
    agente.episodio()
    _, _, S_t = agente.episodio(parar_em=passos_ep2 // 2)
    return agente, S_t, passos_ep2


def retangulo(x, y, cor, lado=1.0):
    return Rectangle((x, y), lado, lado, facecolor=cor, edgecolor="#cccccc", lw=0.8)


def desenha(ax, agente, S_t):
    amb = agente.amb
    for linha in range(amb.LINHAS):
        for coluna in range(amb.COLUNAS):
            pos = (linha, coluna)
            cor = "#3b4252" if pos in amb.PAREDES else ("#f2c94c" if pos == amb.META else "white")
            ax.add_patch(retangulo(coluna, linha, cor))
            s = amb.codifica(pos)
            q = agente.Q[s]
            if pos in amb.PAREDES or pos == amb.META:
                continue
            if pos == amb.INICIO:
                ax.text(coluna + 0.12, linha + 0.2, "S", fontsize=8, color="gray")
            if not np.all(q == q[0]):
                ax.text(coluna + 0.5, linha + 0.55, SETAS[int(np.argmax(q))],
                        ha="center", va="center", fontsize=15)
    ax.text(amb.META[1] + 0.5, amb.META[0] + 0.5, "G", ha="center", va="center", fontweight="bold")
    lin, col = divmod(S_t, amb.COLUNAS)
    ax.add_patch(retangulo(col + 0.3, lin + 0.3, "black", lado=0.4))
    ax.set_xlim(0, amb.COLUNAS)
    ax.set_ylim(amb.LINHAS, 0)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[0, 50],
                    help="valores de n, um painel para cada")
    ap.add_argument("--saida", default=os.path.join(PASTA_MEDIA, "dyna_q_politicas.png"),
                    help="caminho da figura (padrao: media/dyna_q_politicas.png)")
    adiciona_argumentos_comuns(ap)
    args, _ = ap.parse_known_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, len(args.n), figsize=(5.2 * len(args.n), 3.9), squeeze=False)
    print(f"semente {args.semente} · alpha = {args.alpha:g} · epsilon = {args.epsilon:g} · "
          f"gamma = {args.gamma:g} · sorteio = {args.sorteio}")
    print()
    print(f"{'n':>5} {'passos do ep. 2':>17} {'setas no meio do ep. 2':>24}")
    print("-" * 50)
    for ax, n in zip(eixos[0], args.n):
        agente, S_t, passos_ep2 = meio_do_episodio_2(n, args)
        desenha(ax, agente, S_t)
        setas = sum(not np.all(q == q[0]) for q in agente.Q)
        ax.set_title(f"n = {n}" + (" (sem planejamento)" if n == 0 else "")
                     + f"\nno passo {passos_ep2 // 2} de {passos_ep2} do episodio 2", fontsize=10)
        print(f"{n:>5} {passos_ep2:>17} {setas:>24}")

    fig.suptitle("Politica gulosa no meio do episodio 2 (uma execucao)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
    fig.savefig(args.saida, dpi=150)
    print(f"\nfigura salva em {os.path.abspath(args.saida)}")


if __name__ == "__main__":
    main()
