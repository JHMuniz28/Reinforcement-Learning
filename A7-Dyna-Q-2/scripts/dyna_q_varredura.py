"""
Varredura de n no Dyna-Q: quanta experiencia real a computacao compra?

Pergunta do experimento: se cada passo real vem acompanhado de n passos de
planejamento, quantos episodios (e quantos passos reais) o agente precisa ate
fazer um episodio "bom" (no maximo --limiar passos; o otimo do labirinto e 14)?

    experiencia real   passos dados no labirinto ate o primeiro episodio bom
    computacao         atualizacoes de Q = passos reais x (1 + n)

Com n = 0 (Q-learning) toda a melhora vem da experiencia real. Aumentar n troca
experiencia por computacao, mas com retorno decrescente: a partir de certo n o
agente ja esta limitado pelo que viu, nao pelo que calculou.

Mesmas sementes para todo n (o primeiro episodio e identico). Reaproveita o agente
de dyna_q.py, entao os dois arquivos devem ficar na mesma pasta.

Requer numpy (matplotlib apenas para a figura).

Usar:
    python dyna_q_varredura.py
    python dyna_q_varredura.py --n 0 1 5 20 100 --sementes 10
    python dyna_q_varredura.py --eps 0.3 --sem-figura
"""

import argparse
import os

import numpy as np

from dyna_q import PASTA_MEDIA, adiciona_argumentos_comuns, episodios_ate, treina


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20, 50, 100],
                    help="valores de n (passos de planejamento por passo real) a varrer")
    ap.add_argument("--sementes", type=int, default=30, help="repeticoes por valor de n")
    ap.add_argument("--saida", default=os.path.join(PASTA_MEDIA, "dyna_q_varredura.png"),
                    help="caminho da figura (padrao: media/dyna_q_varredura.png)")
    adiciona_argumentos_comuns(ap)
    args, _ = ap.parse_known_args()

    print(f"{args.sementes} sementes · {args.episodios} episodios · alpha = {args.alpha:g} · "
          f"epsilon = {args.epsilon:g} · gamma = {args.gamma:g} · sorteio = {args.sorteio}")
    print(f"episodio bom: no maximo {args.limiar} passos")
    print()
    print(f"{'n':>5} {'episodios ate o 1o bom':>24} {'passos reais ate la':>21} "
          f"{'atualizacoes de Q':>19}")
    print("-" * 74)

    linhas = []
    for n in args.n:
        eps, reais = [], []
        for k in range(args.sementes):
            passos = treina(n, args.alpha, args.epsilon, args.gamma, args.episodios,
                            args.semente + k, args.sorteio)
            e = episodios_ate(passos, args.limiar)
            eps.append(e)
            reais.append(sum(passos[:e]))
        eps, reais = np.array(eps), np.array(reais)
        atualizacoes = reais * (1 + n)
        linhas.append((n, eps, reais, atualizacoes))
        print(f"{n:>5} {eps.mean():>15.1f} ± {eps.std():<5.1f} {reais.mean():>21.0f} "
              f"{atualizacoes.mean():>19.0f}")

    if args.sem_figura:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = np.arange(len(linhas))
    rotulos = [str(n) for n, *_ in linhas]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    m = np.array([e.mean() for _, e, _, _ in linhas])
    d = np.array([e.std() for _, e, _, _ in linhas])
    ax1.errorbar(pos, m, yerr=d, marker="o", capsize=3, lw=1.5)
    ax1.set_ylabel(f"episodios ate o 1o episodio com <= {args.limiar} passos")
    ax1.set_title("experiencia exigida cai (retorno decrescente)", fontsize=10)

    m = np.array([a.mean() for *_, a in linhas])
    d = np.array([a.std() for *_, a in linhas])
    ax2.errorbar(pos, m, yerr=d, marker="o", capsize=3, lw=1.5, color="C1")
    ax2.set_yscale("log")
    ax2.set_ylabel("atualizacoes de Q ate la (escala log)")
    ax2.set_title("computacao exigida sobe", fontsize=10)

    for ax in (ax1, ax2):
        ax.set_xticks(pos, rotulos)
        ax.set_xlabel("n (passos de planejamento por passo real)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Varredura de n — media ± desvio de {args.sementes} sementes", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
    fig.savefig(args.saida, dpi=150)
    print(f"\nfigura salva em {os.path.abspath(args.saida)}")


if __name__ == "__main__":
    main()
