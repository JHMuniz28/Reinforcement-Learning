"""
Dyna-Q no labirinto do Sutton & Barto (2018), Exemplo 8.1 (secao 8.2).

Um agente que aprende pela experiencia real E planeja com um modelo aprendido.
Depois de cada passo real, o agente
    (d) atualiza Q com a transicao real (regra do Q-learning);
    (e) guarda a transicao no modelo: Model(S_t, A_t) <- (R_{t+1}, S_{t+1});
    (f) repete n vezes a MESMA atualizacao em transicoes sorteadas do modelo.
Com n = 0 nao ha planejamento: e o Q-learning, a linha de base do experimento.

Notacao da disciplina (PPGI071): a recompensa que resulta de A_t e R_{t+1}
(variavel R_t1); Q[s, a] estima q(s, a); gamma, alpha e epsilon como no glossario.

O labirinto: grade 6 x 9, 47 estados livres, 4 acoes (cima, baixo, esquerda,
direita); bater em parede ou na borda deixa o agente onde esta. Recompensa 0 em
toda transicao, exceto +1 ao entrar na meta. Tarefa episodica, gamma = 0,95.

Divergencia no livro: a caixa do algoritmo (f) sorteia "um estado ja visto e,
depois, uma acao ja tomada nele" (--sorteio estado); o texto da secao 8.4 diz
que os pares sao sorteados "uniformemente entre todos os pares ja
experimentados" (--sorteio par). O padrao segue a caixa.

Todas as sementes valem para todos os n (numeros aleatorios comuns): o primeiro
episodio e identico para qualquer n, como no livro. A semente de cada execucao
e semente + k; o planejamento usa um gerador proprio, para nao alterar o das acoes.

Requer numpy (matplotlib apenas para a figura).

Usar:
    python dyna_q.py
    python dyna_q.py --n 0 5 50 --sementes 30 --episodios 50
    python dyna_q.py --n 0 10 --eps 0.3 --sem-figura
    python dyna_q.py --rapido
"""

import argparse
import os

import numpy as np

# acoes: 0 = cima, 1 = baixo, 2 = esquerda, 3 = direita
ACOES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N_ACOES = len(ACOES)

MAX_PASSOS = 100_000   # so protege contra laco infinito; o 1o episodio leva ~1700 passos

# figuras ficam em A7-Dyna-Q/media/, de qualquer pasta de onde o script seja chamado
PASTA_MEDIA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media")


class Labirinto:
    """Grade 6 x 9 do Exemplo 8.1. Estado = indice da celula (linha * 9 + coluna)."""

    LINHAS, COLUNAS = 6, 9
    PAREDES = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
    INICIO = (2, 0)
    META = (0, 8)

    def __init__(self):
        self.n_estados = self.LINHAS * self.COLUNAS     # 54 celulas, 47 livres
        self.inicio = self.codifica(self.INICIO)

    def codifica(self, pos):
        return pos[0] * self.COLUNAS + pos[1]

    def passo(self, s, a):
        """Dinamica deterministica: devolve (R_{t+1}, S_{t+1}, terminou)."""
        linha, coluna = divmod(s, self.COLUNAS)
        nova = (linha + ACOES[a][0], coluna + ACOES[a][1])
        dentro = 0 <= nova[0] < self.LINHAS and 0 <= nova[1] < self.COLUNAS
        if not dentro or nova in self.PAREDES:
            nova = (linha, coluna)                      # bateu: fica onde estava
        terminou = nova == self.META
        return (1.0 if terminou else 0.0), self.codifica(nova), terminou


class DynaQ:
    """Dyna-Q tabular (Sutton & Barto, secao 8.2).

    Q[s, a]  : estimativa de q(s, a), tudo zero no inicio
    modelo   : (s, a) -> (R_{t+1}, S_{t+1}, terminou), a ultima transicao vista
               (basta guardar a ultima porque o ambiente e deterministico)
    """

    def __init__(self, amb, n, alpha, epsilon, gamma, semente, sorteio="estado"):
        self.amb, self.n = amb, n
        self.alpha, self.epsilon, self.gamma = alpha, epsilon, gamma
        self.sorteio = sorteio
        # dois geradores: planejar nao pode mudar a sequencia de numeros das acoes
        seq_acao, seq_plano = np.random.SeedSequence(semente).spawn(2)
        self.rng = np.random.default_rng(seq_acao)
        self.rng_plano = np.random.default_rng(seq_plano)

        self.Q = np.zeros((amb.n_estados, N_ACOES))
        self.modelo = {}
        self.estados_vistos = []      # estados com ao menos uma acao tomada (ordem de chegada)
        self.acoes_vistas = {}        # s -> acoes ja tomadas em s
        self.pares_vistos = []        # todos os (s, a) ja experimentados

    def escolhe_acao(self, S_t):
        """Politica epsilon-gulosa; empates entre os maximos sao desfeitos por sorteio."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACOES))
        melhores = np.flatnonzero(self.Q[S_t] == self.Q[S_t].max())
        return int(self.rng.choice(melhores))

    def atualiza(self, s, a, R_t1, S_t1, terminou):
        """Regra do Q-learning. Em estado terminal nao ha futuro: Q(terminal, .) = 0."""
        alvo = R_t1 + (0.0 if terminou else self.gamma * self.Q[S_t1].max())
        self.Q[s, a] += self.alpha * (alvo - self.Q[s, a])

    def registra(self, s, a, R_t1, S_t1, terminou):
        """(e) Model(S_t, A_t) <- (R_{t+1}, S_{t+1})."""
        if (s, a) not in self.modelo:
            if s not in self.acoes_vistas:
                self.acoes_vistas[s] = []
                self.estados_vistos.append(s)
            self.acoes_vistas[s].append(a)
            self.pares_vistos.append((s, a))
        self.modelo[(s, a)] = (R_t1, S_t1, terminou)

    def planeja(self):
        """(f) n atualizacoes de Q com transicoes lidas do modelo."""
        if self.n == 0:
            return
        u = self.rng_plano.random((self.n, 2))
        for u1, u2 in u:
            if self.sorteio == "estado":     # caixa do livro: estado visto, depois acao tomada nele
                s = self.estados_vistos[int(u1 * len(self.estados_vistos))]
                a = self.acoes_vistas[s][int(u2 * len(self.acoes_vistas[s]))]
            else:                            # secao 8.4: par (s, a) uniforme entre os experimentados
                s, a = self.pares_vistos[int(u1 * len(self.pares_vistos))]
            self.atualiza(s, a, *self.modelo[(s, a)])

    def episodio(self, parar_em=None):
        """Roda um episodio. Devolve (passos, terminou, S_t final).

        parar_em: interrompe apos esse numero de passos (usado para fotografar a politica).
        """
        S_t = self.amb.inicio
        passos, terminou = 0, False
        limite = MAX_PASSOS if parar_em is None else parar_em
        while not terminou and passos < limite:
            A_t = self.escolhe_acao(S_t)
            R_t1, S_t1, terminou = self.amb.passo(S_t, A_t)
            self.atualiza(S_t, A_t, R_t1, S_t1, terminou)      # (d) aprendizado direto
            self.registra(S_t, A_t, R_t1, S_t1, terminou)      # (e) modelo
            self.planeja()                                     # (f) planejamento
            S_t = S_t1
            passos += 1
        return passos, terminou, S_t


def treina(n, alpha, epsilon, gamma, episodios, semente, sorteio="estado"):
    """Treina um agente do zero e devolve o numero de passos de cada episodio."""
    agente = DynaQ(Labirinto(), n, alpha, epsilon, gamma, semente, sorteio)
    return [agente.episodio()[0] for _ in range(episodios)]


def episodios_ate(passos, limiar):
    """Primeiro episodio (1, 2, ...) com no maximo `limiar` passos; se nunca, o ultimo + 1."""
    abaixo = np.flatnonzero(np.asarray(passos) <= limiar)
    return int(abaixo[0]) + 1 if abaixo.size else len(passos) + 1


def adiciona_argumentos_comuns(ap):
    ap.add_argument("--alfa", "--alpha", dest="alpha", type=float, default=0.1,
                    help="passo alpha da atualizacao (padrao do livro: 0.1)")
    ap.add_argument("--eps", "--epsilon", dest="epsilon", type=float, default=0.1,
                    help="probabilidade de explorar, epsilon-guloso (padrao: 0.1)")
    ap.add_argument("--gamma", type=float, default=0.95, help="desconto gamma (padrao: 0.95)")
    ap.add_argument("--episodios", type=int, default=50, help="episodios por execucao")
    ap.add_argument("--semente", type=int, default=20261201,
                    help="semente da primeira execucao; as demais usam semente + k")
    ap.add_argument("--sorteio", choices=("estado", "par"), default="estado",
                    help="como o planejamento sorteia (s, a): 'estado' = caixa do livro, "
                         "'par' = uniforme entre os pares ja vistos (secao 8.4)")
    ap.add_argument("--limiar", type=int, default=20,
                    help="um episodio 'bom' tem no maximo este numero de passos (otimo = 14)")
    ap.add_argument("--sem-figura", action="store_true", help="so imprime a tabela")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[0, 5, 50],
                    help="passos de planejamento por passo real (0 = Q-learning)")
    ap.add_argument("--sementes", type=int, default=30,
                    help="repeticoes do experimento (o livro usa 30; o minimo da rubrica e 5)")
    ap.add_argument("--rapido", action="store_true", help="modo reduzido: 5 sementes e 30 episodios")
    ap.add_argument("--saida", default=os.path.join(PASTA_MEDIA, "dyna_q_curvas.png"),
                    help="caminho da figura (padrao: media/dyna_q_curvas.png)")
    adiciona_argumentos_comuns(ap)
    args, _ = ap.parse_known_args()    # ignora argumentos extras (kernel do Colab/Jupyter)

    if args.rapido:
        args.sementes, args.episodios = 5, 30

    amb = Labirinto()
    print(f"labirinto {amb.LINHAS}x{amb.COLUNAS} ({amb.n_estados - len(amb.PAREDES)} estados) · "
          f"{args.sementes} sementes · {args.episodios} episodios · "
          f"alpha = {args.alpha:g} · epsilon = {args.epsilon:g} · gamma = {args.gamma:g} · "
          f"sorteio = {args.sorteio}")
    print()
    print(f"{'n':>5} {'passos ep. 1':>13} {'passos ep. 2':>13} {'passos ult. 10 ep.':>19} "
          f"{'episodios ate <= ' + str(args.limiar):>20}")
    print("-" * 74)

    resultados = []
    for n in args.n:
        # a semente k e a mesma para todo n: os agentes enfrentam o mesmo sorteio de acoes
        passos = np.array([treina(n, args.alpha, args.epsilon, args.gamma, args.episodios,
                                  args.semente + k, args.sorteio) for k in range(args.sementes)])
        ate = [episodios_ate(p, args.limiar) for p in passos]
        resultados.append((n, passos))
        print(f"{n:>5} {passos[:, 0].mean():>13.0f} {passos[:, 1].mean():>13.1f} "
              f"{passos[:, -10:].mean():>19.1f} {np.mean(ate):>20.1f}")

    if args.sem_figura:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2, args.episodios + 1)           # o episodio 1 e igual para todo n (~1700 passos)
    for n, passos in resultados:
        media, dp = passos.mean(axis=0)[1:], passos.std(axis=0)[1:]
        rotulo = f"n = {n}" + (" (Q-learning)" if n == 0 else "")
        ax.plot(x, media, lw=1.5, label=rotulo)
        ax.fill_between(x, np.maximum(media - dp, 0), media + dp, alpha=0.2)
    ax.axhline(14, color="gray", ls=":", lw=1, label="otimo (14 passos)")
    ax.set_ylim(0, 800)
    ax.set_xlabel("episodio")
    ax.set_ylabel("passos ate a meta")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Dyna-Q no labirinto — media ± desvio de {args.sementes} sementes "
                 "(episodio 1 omitido)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
    fig.savefig(args.saida, dpi=150)
    print(f"\nfigura salva em {os.path.abspath(args.saida)}")


if __name__ == "__main__":
    main()
