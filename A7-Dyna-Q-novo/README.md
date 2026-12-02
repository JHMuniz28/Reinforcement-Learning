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
2. **Genealogia.** Descende do Q-learning (cap. 6). A regra fundamental de atualização de $Q$ é exatamente a mesma. O que muda radicalmente é a **origem** das transições que alimentam a equação.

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
   - **Propriedade de Markov.** O estado $S_t$ (a posição na grade) resume tudo o que importa para prever $S_{t+1}$ e $R_{t+1}$. É isso que permite indexar o modelo apenas por $(s, a)$, sem guardar histórico. Se o estado omitisse algo relevante, a mesma entrada do modelo poderia corresponder a resultados diferentes.
   - **Desconto e término.** A tarefa é episódica (existe estado terminal), então $\gamma = 1$ seria permitido; usamos $\gamma = 0{,}95$. Sem terminal, seria obrigatório $\gamma < 1$ para o retorno $G_t$ convergir (aula 01). Nos estados terminais o valor futuro é tomado como $0$.
   - **Exploração suficiente.** O agente precisa visitar os pares $(s, a)$ para que entrem no modelo; o planejamento só reutiliza o que já foi visto, nunca descobre transições novas.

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
        Execute A_t; observe R_{t+1} e S_{t+1}
        
        // Aprendizado direto (Q-learning)
        Q[S_t, A_t] ← Q[S_t, A_t] + α [ R_{t+1} + γ max_a Q[S_{t+1}, a] − Q[S_t, A_t] ]
        
        // Atualização do modelo
        Model(S_t, A_t) ← (R_{t+1}, S_{t+1})
        
        // Planejamento
        Repita n vezes:
            s ← sorteie aleatoriamente um estado previamente observado
            a ← sorteie aleatoriamente uma ação já tomada a partir de s
            (r, s') ← Model(s, a)
            Q[s, a] ← Q[s, a] + α [ r + γ max_a' Q[s', a'] − Q[s, a] ]
            
        S_t ← S_{t+1}
```

*(Nota: Quando o próximo estado for terminal, o termo $\max_{a'} Q[s', a']$ é considerado 0, pois não há valor futuro)*.

## 5. Implementação

A implementação do pseudocódigo está no script `dyna_q.py`. As decisões estruturais que o pseudocódigo oculta incluem:

- **O Labirinto:** Uma grade $6 \times 9$ fixa (Exemplo 8.1 de Sutton & Barto). As ações levam a deslocamentos (cima, baixo, esquerda, direita). Se a ação levar a uma parede, o agente permanece no mesmo lugar (mas o passo e o custo de tempo contam).
- **A Tabela $Q$:** Implementada como um *array* NumPy `Q[s, a]` de dimensão $(54, 4)$, onde $54$ representa o total de células achatadas. 
- **O Modelo:** Por assumirmos dinâmica determinística, o modelo não precisa contar frequências. É um simples dicionário de mapeamento `(s, a) -> (R_{t+1}, S_{t+1}, terminou)`. Toda visita a `(s, a)` simplesmente substitui (sobrescreve) a entrada anterior, garantindo armazenamento e leitura $O(1)$.
- **Desempate no `argmax`:** Durante a escolha $\varepsilon$-gulosa, o uso direto de `np.argmax(Q[s])` sempre escolheria a primeira ação (ex: 0=cima) quando todos os valores fossem iguais (como no início do treino onde tudo é 0). Foi implementada a função `escolhe_acao` com `np.flatnonzero` e `rng.choice` para garantir que empates resultem em ações aleatórias, evitando vícios de direção na fase inicial de exploração.
- **Hiperparâmetros:** Os valores padrão fixados foram $\alpha = 0,1$, $\varepsilon = 0,1$ (mantendo exploração constante), e o desconto $\gamma = 0,95$. 
- **Sensibilidade aos hiperparâmetros (medida).** Variamos um parâmetro por vez em relação ao padrão (10 sementes, 50 episódios; cada linha se reproduz com os *flags* de `scripts/README.md`, por exemplo `python scripts/dyna_q.py --epsilon 0 --n 50`). Os tempos são de CPU e servem só como ordem de grandeza:

  | configuração | passos no episódio 2 | passos nos últimos 10 episódios | tempo |
  |---|---|---|---|
  | padrão, $n = 0$ | ≈ 605 | ≈ 17,5 | 0,4 s |
  | padrão, $n = 50$ | ≈ 40 | ≈ 17,5 | 0,9 s |
  | $\varepsilon = 0$, $n = 50$ | ≈ 38 | ≈ 15,2 | 1,0 s |
  | $\varepsilon = 0{,}5$, $n = 50$ | ≈ 53 | ≈ 31,3 | 1,4 s |
  | $\alpha = 0{,}9$, $n = 50$ | ≈ 40 | ≈ 17,0 | 1,0 s |
  | $n = 1000$ | ≈ 19 | ≈ 16,7 | 19,2 s |

  - **$\varepsilon = 0$ não trava neste labirinto**, ao contrário do que se poderia esperar: o ambiente é determinístico e o desempate aleatório do `argmax` já produz exploração enquanto $Q$ é zero em todo lugar (até a meta ser encontrada). Isso é particular deste problema; num ambiente que muda, a falta de exploração tenderia a impedir que o agente percebesse a mudança (não testado aqui; é o assunto do Dyna-Q+).
  - **$\varepsilon$ alto piora o patamar final:** com $\varepsilon = 0{,}5$ o agente ainda gasta ≈ 31 passos nos últimos episódios, contra ≈ 17 com $\varepsilon = 0{,}1$, porque metade das ações é aleatória mesmo com $Q$ já aprendido.
  - **$\alpha = 0{,}9$ quase não muda o resultado aqui**, porque o ambiente é determinístico e não há ruído para um passo grande amplificar. Num ambiente estocástico, um $\alpha$ alto faria $Q$ oscilar a cada amostra (não testado aqui).
  - **$n$ muito grande tem retorno decrescente:** com $n = 1000$ o episódio 2 melhora (≈ 19 passos contra ≈ 40), mas o patamar final é o mesmo e o custo é cerca de 20 vezes maior (19,2 s contra 0,9 s).

## 6. Experimento

A pergunta que norteia o experimento é simples: **"Como o esforço computacional (variar $n$) substitui a necessidade de experiência real?"** Para testar, avaliamos o Dyna-Q no labirinto $6 \times 9$, variando a quantidade de passos de planejamento $n \in \{0, 5, 50\}$, onde $n=0$ equivale ao *baseline* do Q-learning clássico. O código roda com 10 sementes fixas para explicitar a variabilidade natural da aleatoriedade do RL.

O comando documentado em `scripts/README.md` (`python scripts/dyna_q.py`, a partir da pasta `A7-Dyna-Q/`) gera a figura abaixo (salva em `media/dyna_q_curvas.png`). Cada curva é a média de 10 sementes e a faixa sombreada é de ± 1 desvio-padrão:

![Passos até a meta por episódio, para n = 0 (Q-learning), n = 5 e n = 50, com média e faixa de ± 1 desvio-padrão em 10 sementes](media/dyna_q_curvas.png)

**O que a figura mostra.** O eixo vertical é o número de passos que o agente gasta para chegar à meta em cada episódio (menos é melhor). A curva de $n = 0$ (Q-learning) cai devagar, leva cerca de 30 episódios para se estabilizar e tem uma faixa larga: sementes diferentes aprendem em ritmos muito diferentes. A de $n = 5$ cai em poucos episódios, e a de $n = 50$ cai quase de imediato, já no episódio 2. As três terminam no mesmo patamar. Em números:

| $n$ | passos no episódio 2 | passos nos últimos 10 episódios |
|---|---|---|
| 0 (Q-learning, linha de base) | ≈ 605 | ≈ 17,5 |
| 5 | ≈ 186 | ≈ 16,4 |
| 50 | ≈ 40 | ≈ 17,5 |

**Por que este é o resultado esperado?**
No Q-learning ($n=0$), a cada episódio, o valor final (a recompensa da meta) só consegue "retropropagar" para **um** estado adjacente por vez — é a maldição da atribuição de crédito atrasada da Aula 01. O agente requer dezenas de iterações reais até que o valor chegue ao estado inicial. 

Ao introduzir o planejamento, o Dyna-Q usa a memória interna para atualizar repetidamente as estimativas de todo o espaço já visitado. Com $n=50$, quando o agente bate na meta no final do primeiro episódio (após andar vagando aleatoriamente), ele imediatamente gasta $50$ simulações retropropagando essa informação valiosa através da cadeia de estados da memória. No segundo episódio, o "cheiro da meta" já viajou até o início, permitindo que a política seja gulosa quase instantaneamente. No longo prazo (episódios finais), todos convergem para o limite ótimo do ambiente (~14 passos mínimos + ruído da exploração $\varepsilon = 0,1$). 

## 7. Limites

Onde o Dyna-Q (nesta formulação) falha e por quê?

- **Mudanças Dinâmicas (Ambientes não estacionários):** Se o labirinto mudar (por exemplo, se um caminho bloqueado for aberto ou se o atalho for fechado após 100 episódios), o modelo ditado no Dyna-Q clássico guardará as transições velhas. Ele gastará seus $n$ ciclos de planejamento reforçando incessantemente mentiras e informações obsoletas nos valores da matriz $Q$. O agente demora a perceber a mudança, e sua performance despenca.
  - **A solução:** Algoritmos como o *Dyna-Q+* (Tema A8) corrigem isso introduzindo um bônus de exploração baseado no tempo decorrido desde a última vez que o par $(s,a)$ foi visitado de fato, forçando o modelo a questionar a própria confiança.
- **Desperdício Amostral:** O planejamento escolhe o par $(s, a)$ uniformemente. Atualizar estados mortos nos cantos do labirinto gasta ciclos de CPU à toa.
  - **A solução:** O *Prioritized Sweeping* (Tema A9) organiza uma fila de prioridade para garantir que apenas as atualizações que de fato causam alto impacto em Bellman sejam processadas, economizando computação.
- **Espaço Dimensional Contínuo:** Como o modelo guarda uma tabela exata dos estados e ações, ele exige que ambos sejam finitos e discretos.

## 8. Referências

- SUTTON, R. S.; BARTO, A. G. *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018. Cap. 8, seções 8.1 a 8.3.
- LEITE, Glauber R. *Aulas 01-03: PPGI071 – Aprendizado por Reforço*. Instituto de Computação, UFAL. 2026. (Notas do Curso, Glossário de Notações e MDPs).

> **Declaração de uso de IA:** Modelos de Linguagem (LLM Gemini) foram utilizados durante a revisão deste material para validar a ancoragem estrutural com as aulas, formatar e organizar as justificativas dos traços teóricos, corrigir o fluxo gramatical e alinhar os símbolos às notações oficiais do material base do curso.
