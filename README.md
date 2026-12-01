# Dyna-Q: planejamento com um modelo aprendido

Autoria: João Hagestedt da Silva Muniz · PPGI071 Aprendizado por Reforço (UFAL)
Referência: Sutton & Barto (2018), § 8.1–8.3 / Aulas 01-03 da disciplina

## 1. Motivação

Em MDPs, a aula 03 mostrou que, se conhecemos a dinâmica $p(s', r \mid s, a)$, dá para calcular valores por varreduras (iteração de valor). O problema é que, na prática, quase nunca conhecemos $p$. O Q-learning (que veremos mais adiante, da classe de Diferenças Temporais) resolve isso aprendendo só pela experiência, sem modelo, mas ele tem um custo: cada transição real $(S_t, A_t, R_{t+1}, S_{t+1})$ serve para **uma** atualização de $Q$ e depois é descartada. 

Isso é caro quando interagir com o ambiente custa tempo ou desgaste (fome de dados no mundo real). A aula 01 já aponta a saída: "com modelo dá para planejar; sem modelo, resta tentativa e erro". O Dyna-Q junta as duas coisas em uma arquitetura unificada. O agente aprende pela experiência real **e** guarda um modelo do que viu, usando esse modelo para simular transições e fazer atualizações extras de $Q$ sem tocar o ambiente, acelerando drasticamente o aprendizado.

No labirinto deste material, o efeito é visível: no segundo episódio, o Q-learning (aprendizado puramente *model-free*) ainda anda ao acaso por centenas de passos, enquanto o Dyna-Q (com planejamento $n = 50$) já chega à meta beirando o caminho ótimo.

## 2. Onde isto se encaixa

1. **Classificação.** 
   - Tabular: os estados são pequenos o suficiente para o agente manter um $Q[s, a]$ exato por par estado-ação, sem aproximação de função.
   - *Model-based*: no sentido de que usa um modelo para planejamento, mas a diferença crucial é que o modelo é **aprendido** a partir da experiência, e a atualização de $Q$ em si (o Q-learning) continua sendo executada da forma *model-free*.
   - *Off-policy*: o alvo da atualização do valor da ação usa $\max_a Q(S_{t+1}, a)$ avaliando sempre a ação ótima, independentemente da ação $\varepsilon$-gulosa efetivamente tomada pela política de comportamento.
   - Controle: o algoritmo estima $q_*$ simultaneamente buscando a política ótima, não se limitando a apenas avaliar uma política fixa (predição).
   - Tarefa episódica: o labirinto possui um estado terminal (a meta), quebrando a interação em episódios finitos, mesmo usando desconto $\gamma < 1$.
2. **Genealogia.** Descende do Q-learning (aula 05 / cap. 6). A regra fundamental de atualização de $Q$ é exatamente a mesma. O que muda radicalmente é a **origem** das transições que alimentam a equação.

   Q-learning (atualização direta com experiência real):
   $$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \big]$$

   Dyna-Q (planejamento): a mesma regra, aplicada $n$ vezes a mais por passo real a pares $(s, a)$ sorteados do modelo, com a recompensa simulada $r$ e o próximo estado $s'$ lidos da memória em vez do ambiente:
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \big]$$

   Com $n = 0$, a etapa de planejamento desaparece e o Dyna-Q **é** o Q-learning puro.
3. **Símbolos e Tradução.** Os símbolos utilizados seguem o glossário oficial da disciplina (Sutton & Barto, 2018):

   | Símbolo | No código | Significado |
   |---|---|---|
   | $S_t, A_t$ | `S_t, A_t` | estado e ação no instante $t$ |
   | $R_{t+1}, S_{t+1}$ | `R_t1, S_t1` | recompensa resultante da ação $A_t$ e o próximo estado observado |
   | $\alpha$ | `alpha` | taxa de aprendizado (passo constante para esquecimento) |
   | $\varepsilon$ | `epsilon` | probabilidade de explorar na política $\varepsilon$-gulosa |
   | $n$ | `n` | número de passos de planejamento (simulações) por passo real |
   | $\text{Model}(s, a)$ | `modelo[(s, a)]` | último $(R_{t+1}, S_{t+1})$ observado; a aproximação empírica da dinâmica $p(s', r \mid s, a)$ |

4. **Hipóteses.**
   - O ambiente é **determinístico**. O modelo armazena apenas a *última* transição observada para cada par $(s, a)$. Se a dinâmica $p$ fosse estocástica, guardar apenas a última transição destruiria a distribuição de probabilidades real.
   - O ambiente é **estacionário**. Se o labirinto mudar (uma porta abrir ou fechar), o modelo fica obsoleto e o agente passa a planejar (e otimizar) em cima de falsas premissas (ver Limites).
   - O espaço de estados é pequeno o suficiente para que varreduras tabulares exatas sejam armazenadas em memória (dicionários e matrizes).

## 3. O método

O Dyna-Q unifica aprendizado e planejamento em um laço fechado simples. A cada passo no ambiente real, o agente observa a transição $(S_t, A_t, R_{t+1}, S_{t+1})$. Imediatamente, ele faz o aprendizado direto (*Direct RL*), atualizando o valor da ação $Q(S_t, A_t)$ puxando-o em direção ao alvo de Bellman de um passo: $R_{t+1} + \gamma \max_a Q(S_{t+1}, a)$. Em seguida, essa mesma experiência é guardada no modelo do ambiente.

Com a memória alimentada, o agente aproveita o intervalo de tempo antes da próxima interação física para "sonhar" com o que já viveu. Ele repete $n$ vezes o processo de sortear aleatoriamente um par $(s, a)$ dentre os já vivenciados, consultar o modelo para ver qual foi o $r$ e o $s'$ resultantes e, então, aplicar a exata mesma equação do Q-learning para atualizar $Q(s, a)$. Como ele só sorteia pares que já visitou no passado, o modelo atua como um banco de dados confiável (dada a hipótese de ambiente determinístico e estacionário), acelerando a propagação do valor de recompensa (a meta) pelos estados que formam o caminho.

## 4. Pseudocódigo

Baseado no capítulo 8 (Sutton & Barto, 2018), adaptado à notação da disciplina.

```text
Dyna-Q tabular (n passos de planejamento)

Parâmetros: α ∈ (0, 1], ε > 0, γ ∈ [0, 1], n ≥ 0
Inicialize Q[s, a] = 0 para todo s ∈ S, a ∈ A(s)
Inicialize Model(s, a) como dicionário vazio

Repita para cada episódio:
    S_t ← estado inicial
    Repita até S_t ser terminal:
        A_t ← ação ε-gulosa em relação a Q[S_t, ·]
        Execute A_t; observe R_t+1 e S_t+1
        
        // (d) Aprendizado direto (Q-learning)
        Q[S_t, A_t] ← Q[S_t, A_t] + α [ R_t+1 + γ max_a Q[S_t+1, a] − Q[S_t, A_t] ]
        
        // (e) Atualização do modelo
        Model(S_t, A_t) ← (R_t+1, S_t+1)
        
        // (f) Planejamento
        Repita n vezes:
            s ← sorteie aleatoriamente um estado previamente observado
            a ← sorteie aleatoriamente uma ação já tomada a partir de s
            (r, s') ← Model(s, a)
            Q[s, a] ← Q[s, a] + α [ r + γ max_a' Q[s', a'] − Q[s, a] ]
            
        S_t ← S_t+1
