# Dyna-Q: planejamento com um modelo aprendido

Autoria: João Hagestedt da Silva Muniz · 2026 · PPGI071 Aprendizado por Reforço (UFAL)
Referência: Sutton & Barto (2018), § 8.1–8.3 (Exemplo 8.1, o labirinto)

> **Ideia central.** Aprender e planejar são **o mesmo cálculo** (a atualização do Q-learning). O que muda é só a *origem da experiência*: real, vinda do ambiente, ou simulada, vinda de um modelo que o próprio agente aprendeu. Os autores dizem que os dois compartilham quase toda a maquinaria, "differing only in the source of their experience" (S&B, § 8.2).

## 1. Motivação

A aula 03 terminou com um aviso: a equação de Bellman e a iteração de valor supõem conhecer a dinâmica $p(s', r \mid s, a)$, e na prática ela quase nunca é conhecida ("o elefante na sala", Aula 03, § 10). Sem ela, o agente só tem a experiência, uma transição $(S_t, A_t, R_{t+1}, S_{t+1})$ por vez. O Q-learning (S&B, § 6.5; aula 05 da ementa) aprende assim, sem modelo, mas gasta cada transição **uma única vez** e a descarta. É a "fome de dados" da Aula 01, § 09.

A Aula 01, § 07, já aponta a saída: "com modelo dá para planejar; sem modelo, resta tentativa e erro", e cita o Dyna na lista dos métodos *model-based*. O Dyna-Q junta as duas coisas: o agente aprende com o que viveu e também guarda o que viu num modelo, para repetir essa experiência "de cabeça", sem tocar o ambiente.

O efeito é visível no labirinto deste material (§ 6). Depois de um primeiro episódio de ~690 passos, igual para todos, o Q-learning ainda anda em média ~625 passos no segundo episódio; o Dyna-Q com $n = 50$ já chega à meta em ~42.

## 2. Onde isto se encaixa

**1. Classificação.**
- **Tabular:** são 47 estados e 4 ações, e o agente guarda um $Q[s,a]$ exato por par, sem aproximação de função.
- ***Model-free* na atualização, *model-based* no planejamento:** o modelo é **aprendido** da experiência, não dado (diferença para a Aula 03), e a atualização de $Q$ é a mesma do Q-learning.
- ***Off-policy*:** o alvo usa $\max_a Q(S_{t+1}, a)$, independentemente da ação $\varepsilon$-gulosa que gerou os dados.
- **Controle:** estima $q_*$ para achar a política ótima, em vez de avaliar uma política fixa.
- **Episódica:** o labirinto tem estado terminal (a meta), e usamos $\gamma = 0{,}95$ (S&B, Exemplo 8.1).

**2. Genealogia.** A cadeia é: regra mestre da Aula 02, § 05 ($\text{Novo} \leftarrow \text{Velho} + \text{passo}\,[\text{alvo} - \text{Velho}]$), TD do jogo da velha da Aula 01, § 08 ($V(S_t) \leftarrow V(S_t) + \alpha [V(S_{t+1}) - V(S_t)]$), Q-learning (citado como o "nó" de Watkins na Aula 01, § 10; formalizado em S&B, § 6.5) e, enfim, Dyna-Q. A atualização do método conhecido é:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \big]$$

E a do Dyna-Q, aplicada $n$ vezes a mais por passo real a um par $(s, a)$ já visitado, com $(r, s')$ lidos do modelo em vez do ambiente:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \big]$$

**A diferença está só na origem de $(s, a, r, s')$**: não muda o alvo, nem a política que gera os dados, nem a representação do valor (continua uma tabela). O que muda é de onde vêm as transições e quantas vezes cada uma é usada. Com $n = 0$ o Dyna-Q **é** o Q-learning.

**3. Tabela de símbolos.** A fonte (a caixa do algoritmo, S&B, § 8.2) omite os índices de tempo. Traduzindo para o glossário da disciplina:

| Livro (§ 8.2) | Disciplina e código | Significado |
|---|---|---|
| $S$, $A$ | $S_t$, $A_t$ (`S_t`, `A_t`) | estado e ação atuais |
| $R$, $S'$ | $R_{t+1}$, $S_{t+1}$ (`R_t1`, `S_t1`) | recompensa que **resulta** de $A_t$ e o estado seguinte |
| $Q(S,A)$ | $Q[s,a]$ (`Q[s, a]`) | estimativa de $q(s,a)$ |
| $\epsilon$-greedy$(S,Q)$ | política $\varepsilon$-gulosa | explora com probabilidade $\varepsilon$ (`epsilon`) |
| $\alpha$, $\gamma$ | $\alpha$, $\gamma$ (`alpha`, `gamma`) | passo (Aula 02) e desconto (glossário) |
| $n$ | $n$ (`n`) | passos de planejamento por passo real |
| $\text{Model}(S,A) \leftarrow R, S'$ | `modelo[(s, a)]` | última $(R_{t+1}, S_{t+1})$ vista; aproxima $p(s', r \mid s, a)$ |
| $s, a, r, s'$ minúsculos (§ f) | $s, a, r, s'$ | transição **simulada**, que não pertence à trajetória real |

**4. Hipóteses** e o que acontece quando caem:
- **Ambiente determinístico** (S&B, § 8.2, "assuming deterministic environment"). O modelo guarda só a *última* transição de cada par; se o ambiente fosse estocástico, isso destruiria a distribuição real.
- **Estacionário.** Se o labirinto mudar, o modelo guarda transições velhas e o planejamento reforça informação falsa (§ 7).
- **Markov.** A posição na grade resume tudo o que importa para prever $S_{t+1}$ e $R_{t+1}$ (Aula 03, § 02); é o que permite indexar o modelo só por $(s, a)$. Se faltasse informação no estado, o mesmo par daria resultados diferentes.
- **Exploração suficiente.** O planejamento só reutiliza pares já vistos, nunca descobre transições novas; sem exploração o modelo não cresce.
- **Terminal e $\gamma$.** Com estado terminal, $\gamma = 1$ seria permitido (Aula 01, § 05); sem ele seria obrigatório $\gamma < 1$. O valor depois do terminal é $0$ (S&B, § 6.5, Figura do Q-learning).

## 3. O método

### 3.1 A ideia

Depois de cada passo no ambiente real, o agente faz três coisas. Primeiro, **aprende direto**: atualiza $Q$ com a transição que acabou de viver. Segundo, **anota no modelo** o que aconteceu (de $(s,a)$ saiu $(r,s')$). Terceiro, **planeja**: repete $n$ vezes o sorteio de um par que já viveu, consulta o modelo e atualiza $Q$ como se aquilo tivesse acabado de acontecer. Direct RL, modelo e planejamento convivem no mesmo laço (S&B, § 8.2).

Como as três etapas usam a mesma regra, planejar é só aplicá-la a experiência barata: quanto maior $n$, mais o agente tira de cada passo real. É a ideia central, o mesmo cálculo com outra fonte de dados.

### 3.2 Derivação, passo a passo

**Passo 1: o alvo ideal.** A equação de Bellman de otimalidade para $q_*$ (S&B, § 3.8, a versão em $q$ da equação da Aula 03, § 09) é:

$$q_*(s, a) = \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma \max_{a'} q_*(s', a') \big]$$

**Passo 2: trocar a esperança por uma amostra.** Sem $p$, uma transição real $(S_t, A_t, R_{t+1}, S_{t+1})$ dá uma amostra do que está entre colchetes. Pela regra mestre (média incremental, Aula 02, § 05), caminhamos na direção do erro, sem ir até ele. O resultado é o Q-learning (S&B, eq. 6.6), a primeira regra da § 2.

**Passo 3: aprender $p$.** Num ambiente determinístico, a estimativa $\hat p$ é trivial: depois de ver $(s,a) \to (r, s')$, passa-se a prever que $(r, s')$ ocorre com probabilidade 1 (S&B, § 8.2). É o `modelo[(s, a)]`.

**Passo 4: usar $\hat p$ como se fosse o ambiente.** Sortear $(s, a)$ já visto e ler $(r, s')$ de $\hat p$ dá uma amostra *exata* da esperança sob $\hat p$ (há um só resultado). Aplicar a regra do passo 2 a ela é a segunda regra da § 2. Com $\alpha = 1$ seria exatamente um passo assíncrono de iteração de valor (Aula 03, § 09, na versão em $q$) no modelo aprendido, e com $\alpha < 1$ é uma versão relaxada (observação nossa, que decorre dos passos 1 a 3). O livro garante convergência para a política ótima *do modelo* se todo par for sorteado infinitas vezes e $\alpha$ decrescer adequadamente (S&B, § 8.1).

**Passo 5: por que isso acelera.** No Q-learning a informação da meta recua **um estado por episódio**, porque a transição que a carrega é usada uma vez. No Dyna-Q essa transição fica guardada e é reaplicada, e o valor recua por vários estados *dentro* do mesmo episódio. O experimento da § 6 mede isso.

## 4. Pseudocódigo

Segue a caixa "Dyna-Q Algorithm" (S&B, § 8.2), com a notação da disciplina:

```text
Dyna-Q tabular (n passos de planejamento)

Parâmetros: α ∈ (0, 1],  ε ∈ [0, 1],  γ ∈ [0, 1],  n ≥ 0
Inicialize Q[s, a] = 0 e Model(s, a) vazio, para todo s ∈ 𝒮, a ∈ 𝒜(s);  Q[terminal, ·] = 0

Repita para cada episódio:
    (a) S_t ← estado inicial (não terminal)
    Repita até S_t ser terminal:
    (b) A_t ← ação ε-gulosa em relação a Q[S_t, ·]
    (c) Execute A_t; observe R_{t+1} e S_{t+1}
    (d) Q[S_t, A_t] ← Q[S_t, A_t] + α [ R_{t+1} + γ max_a Q[S_{t+1}, a] − Q[S_t, A_t] ]
    (e) Model(S_t, A_t) ← (R_{t+1}, S_{t+1})                  (ambiente determinístico)
    (f) Repita n vezes:
            s ← estado já visto, sorteado
            a ← ação já tomada em s, sorteada
            (r, s') ← Model(s, a)
            Q[s, a] ← Q[s, a] + α [ r + γ max_a' Q[s', a'] − Q[s, a] ]
        S_t ← S_{t+1}
```

As etapas (d), (e) e (f) são, nessa ordem, o aprendizado direto, o aprendizado do modelo e o planejamento. Sem (e) e (f), sobra o Q-learning (S&B, § 8.2).

## 5. Implementação

O código está em `scripts/dyna_q.py` (agente e experimento principal). As decisões que o pseudocódigo esconde:

- **Estruturas de dados.** `Q` é um array NumPy de forma $(54, 4)$ (54 células, das quais 47 são livres). O modelo é um dicionário `(s, a) → (R_t1, S_t1, terminou)`; guardar só a última transição basta porque o ambiente é determinístico. Para sortear em $O(1)$, o agente mantém listas auxiliares de estados, de ações por estado e de pares já vistos.
- **Terminal.** O alvo é `R_t1 + (0.0 if terminou else gamma * Q[S_t1].max())`: depois da meta não há futuro (S&B, § 6.5). Esquecer isso faz o valor da meta "vazar".
- **Desempate.** Com $Q$ zerado, `argmax` escolheria sempre a ação 0 e o agente nunca exploraria; os empates são desfeitos por sorteio, como no livro (S&B, Exemplo 8.1).
- **Dois geradores aleatórios.** Um sorteia as ações, outro o planejamento. Assim $n$ não altera a sequência de ações e o primeiro episódio é **idêntico para todo $n$**, como o livro também descreve (S&B, Exemplo 8.1). Funciona como "números aleatórios comuns": as curvas diferem só por causa de $n$.
- **Hiperparâmetros.** $\alpha = 0{,}1$, $\varepsilon = 0{,}1$, $\gamma = 0{,}95$ e 30 sementes, os valores e o número de repetições do Exemplo 8.1.
- **Duas leituras do sorteio** (divergência do livro, § 6). `--sorteio estado` segue a caixa (um estado visto, depois uma ação tomada nele); `--sorteio par` segue o § 8.4 (par uniforme entre os já experimentados). O padrão é a caixa.

O que quebra se os parâmetros mudarem (30 sementes; cada linha se reproduz com a CLI de `scripts/README.md`):

| Configuração | Passos no ep. 2 | Passos nos últimos 10 ep. | Episódios até ≤ 20 passos |
|---|---:|---:|---:|
| padrão, $n = 50$ | 41,6 | 17,3 | 3,1 |
| $\varepsilon = 0$ | 40,0 | 15,3 | 3,0 |
| $\varepsilon = 0{,}5$ | 64,0 | 32,0 | 15,2 |
| $\alpha = 0{,}9$ | 41,8 | 17,1 | 3,2 |

- **$\varepsilon = 0$ não trava aqui.** O ambiente é determinístico e o desempate aleatório já gera exploração enquanto $Q \equiv 0$. É particular deste problema; num ambiente que muda, a falta de exploração deve esconder a mudança (não testado).
- **$\varepsilon$ alto piora o patamar** (32 contra 17 passos), porque metade das ações é aleatória mesmo com $Q$ aprendido.
- **$\alpha = 0{,}9$ quase não muda nada**, porque não há ruído para amplificar (num ambiente estocástico, $Q$ oscilaria; não testado).
- **$n$ enorme custa muito e rende pouco.** Com 10 sementes, $n = 1000$ leva 26 s (contra 1,7 s para $n = 50$) e melhora o episódio 2 (≈ 18 passos contra ≈ 46), mas o patamar final é o mesmo.

## 6. Experimento: quantos passos reais vale um passo de planejamento?

A pergunta é medida de duas maneiras: um **duelo** ($n = 0$, a linha de base, contra $n = 5$ e $n = 50$) e uma **varredura** de $n$. Ambos usam o labirinto do Exemplo 8.1 (S&B, § 8.2), 30 sementes e média com faixa de $\pm 1$ desvio-padrão. Resposta esperada, a partir da § 3: a informação da meta recua um estado por episódio no Q-learning e muitos no Dyna-Q, então $n$ maior deve reduzir os episódios necessários, com retorno decrescente.

![Passos até a meta por episódio, para n = 0 (Q-learning), n = 5 e n = 50, com média e faixa de ± 1 desvio-padrão em 30 sementes](media/dyna_q_curvas.png)

*Figura 1: `python scripts/dyna_q.py`. O episódio 1 é omitido porque é igual para todo $n$.*

| $n$ | passos ep. 1 | passos ep. 2 | passos nos últimos 10 ep. | episódios até ≤ 20 passos | livro (S&B, § 8.2) |
|---|---:|---:|---:|---:|---:|
| 0 (Q-learning) | 690 | 625,5 | 17,7 | 21,8 | ≈ 25 |
| 5 | 690 | 185,8 | 17,2 | 4,6 | ≈ 5 |
| 50 | 690 | 41,6 | 17,3 | 3,1 | ≈ 3 |

**O que a figura mostra.** A curva de $n = 0$ leva cerca de 30 episódios para se estabilizar e tem a faixa mais larga (sementes diferentes aprendem em ritmos muito diferentes); a de $n = 5$ cai em poucos episódios e a de $n = 50$ quase de imediato. As três terminam em ~17 passos (o ótimo é 14, e a diferença vem de $\varepsilon = 0{,}1$): planejar muda a **velocidade**, não o destino.

**Por que era o resultado esperado.** A Figura 2 mostra o mecanismo (uma execução; no meio do episódio 2).

![Política gulosa no meio do episódio 2, para n = 0 e n = 50](media/dyna_q_politicas.png)

*Figura 2: `python scripts/dyna_q_politicas.py`. Sem seta quando todos os $Q$ da célula são iguais; o quadrado preto é o agente.*

Sem planejamento, só **1** célula tem política (a que leva à meta): o valor recuou um estado. Com $n = 50$, **22** células já têm política, formando um caminho que vai quase até o início, **construído pelo planejamento enquanto o agente ainda anda perto do começo** (o episódio 2 tem 53 passos, contra 452 sem planejamento). É o Passo 5 da derivação, visível.

![Varredura de n: episódios até o primeiro episódio bom e atualizações de Q](media/dyna_q_varredura.png)

*Figura 3: `python scripts/dyna_q_varredura.py`.*

| $n$ | episódios até o 1º com ≤ 20 passos | passos reais até lá | atualizações de $Q$ |
|---:|---:|---:|---:|
| 0 | 21,8 ± 6,3 | 4325 | 4325 |
| 1 | 9,4 ± 2,4 | 1525 | 3050 |
| 5 | 4,6 ± 1,0 | 965 | 5791 |
| 20 | 3,7 ± 0,6 | 795 | 16696 |
| 100 | 3,0 ± 0,2 | 735 | 74252 |

A varredura responde à pergunta: de $n = 0$ para $n = 100$, a experiência real exigida cai ~6 vezes (4325 para 735 passos) e a computação sobe ~17 vezes. O retorno decresce: **um único** passo de planejamento ($n = 1$) já corta os episódios em mais da metade, e passar de 20 para 100 quase não muda nada. Com $n = 1$ o total de atualizações até lá é *menor* que com $n = 0$ (3050 contra 4325), porque o agente precisa de bem menos passos reais.

**Divergências entre fontes.**
1. **Primeiro episódio:** o livro diz ~1700 passos (S&B, Exemplo 8.1); medimos 690 na média de 30 sementes e ~850 com 300 sementes (mediana ~660, cauda pesada). **Não conseguimos reconciliar.** Os demais números do livro (25, 5 e 3 episódios) batem, e a geometria foi conferida só indiretamente (47 estados livres, ótimo de 14 passos).
2. **Sorteio do planejamento:** a caixa (§ 8.2) e o § 8.4 do livro descrevem sorteios diferentes. Medimos os dois: com $n = 5$, 4,6 contra 4,8 episódios; com $n = 50$, 3,1 contra 3,2. A diferença é desprezível neste problema.
3. **Numeração de figuras:** varia entre versões do livro, então cito por seção e exemplo.

## 7. Limites

Como planejar e aprender usam a mesma regra, **um modelo errado contamina $Q$ com a mesma força que um modelo certo o melhora**. Isso gera os limites do método:

- **Ambientes que mudam** (S&B, § 8.3). Quando o caminho curto é bloqueado (Exemplo 8.2) o Dyna-Q acaba achando o novo caminho, mas quando um atalho *aparece* (Exemplo 8.3) ele pode **nunca** descobri-lo: o modelo diz que o atalho não existe, e quanto mais planeja, menos explora. O método que resolve isso é o **Dyna-Q+**, que soma o bônus $\kappa\sqrt{\tau}$ às recompensas simuladas (tema A8).
- **Planejamento sem foco** (S&B, § 8.4). O sorteio uniforme gasta atualizações em pares cujo valor ainda é zero, que não mudam nada. O **prioritized sweeping** concentra as atualizações onde elas importam (tema A9).
- **Ambientes estocásticos.** Guardar a última transição perde a distribuição; seria preciso estimar $p$ por contagens.
- **Só tabelas.** Com muitos estados é preciso aproximação de função (aula 08 em diante).

## 8. Referências

- SUTTON, R. S.; BARTO, A. G. *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018. Usado em: § 3.8 (equação de Bellman de otimalidade para $q_*$); § 6.5 (Q-learning, eq. 6.6 e o valor $0$ no terminal); § 8.1 (planejamento e convergência); § 8.2 (caixa do Dyna-Q, Exemplo 8.1 com o labirinto e os parâmetros, e os resultados de 25, 5 e 3 episódios); § 8.3 (modelo errado, Exemplos 8.2 e 8.3); § 8.4 (sorteio uniforme). A versão consultada é um PDF do livro, cuja numeração de figuras pode diferir da edição impressa.
- LEITE, G. R. *Aulas 01 a 03 e glossário*, PPGI071, UFAL, 2026. Usado em: Aula 01, §§ 05, 07, 08, 09 e 10; Aula 02, § 05; Aula 03, §§ 02, 09 e 10; glossário no README da disciplina.
- **Origem de cada peça.** O código é próprio e usa só NumPy e Matplotlib (sem bibliotecas de RL). O desenho do labirinto (7 paredes, 47 estados livres) segue o Exemplo 8.1 do livro, conferido pelo texto (47 estados, ótimo de 14 passos) mas reconstruído do desenho; os hiperparâmetros vêm do livro. A derivação do § 3.2 é nossa, apoiada nos pontos citados; a observação sobre iteração de valor assíncrona também.

> **Declaração de uso de IA:** Modelos de linguagem foram usados neste material. O Gemini, para revisar os parametros com as aulas, a redação e os símbolos. O Claude (Anthropic), para esboçar, manipular e reproduzir as ideias do autor em código e texto, rodar os experimentos e conferir o material contra a rubrica e o livro. O autor responde pelo conteúdo entregue.
