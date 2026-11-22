---
title: "Post-training in pratica: reasoning, Constitutional AI e pipeline reali"
description: "Come fine-tuning e RL costruiscono reasoning e sicurezza nei modelli di frontiera, dalle ricette di DeepSeek, Qwen e Llama a un lab che confronta modello base, instruct e RL."
date: 2026-09-30 18:00:00 +0200
categories: [LLM, Post-Training]
tags: [Post-Training, Reasoning, Chain of Thought, Constitutional AI, RLAIF, DeepSeek, Qwen, Llama, DPO, GSM8K, Llama Guard]
comments: false
protected: false
mermaid: true
---

Nella [prima parte](https://bigghis.github.io/posts/POST-TRAINING-FONDAMENTI/) abbiamo visto cos'è il post-training e dove si colloca rispetto a pre-training e mid-training. Abbiamo visto anche perché funzionano fine-tuning e RL: il primo grazie ai dati, il secondo grazie ai grader.  

Qui partiamo da come fine-tuning e RL producono il **reasoning** nei modelli di frontiera.

### Reasoning: insegnare il processo, non solo la risposta

Nei modelli di frontiera compare spesso un'indicazione del tipo *"thinking…"* o *"pondering…"*. Sotto il cofano il modello sta generando **thinking token**, cioè ragionamenti e passaggi che portano alla risposta finale. Questo comportamento nasce dal fine-tuning e dall'RL.

#### Fine-tuning per il reasoning

Se il target contiene solo la risposta:

```text
Input: Alice ha 3 mele e ne compra altre 2. Quante ne ha ora?
Target: 5
```

il modello impara pattern sulle risposte. Su problemi simili e semplici può andare bene. Su problemi multi-step diventa fragile: "indovina" in base ai pattern visti, senza eseguire i passaggi.

La soluzione è mettere nel target una **chain of thought**:

```text
Input: Alice ha 3 mele e ne compra altre 2. Quante ne ha ora?
Target:
<think>
Parto da 3.
Ne compra 2 ⇒ 3+2=5.
</think>
<answer>5</answer>
```

Così impara pattern sul *processo*, non solo sulla risposta. Su un problema più lungo, come quello di Carly che compra e vende mele, riesce a decomporre i passaggi.  
I template di processo si possono far generare a un LLM e poi usare come dati di SFT, ed è un modo scalabile di costruire dataset CoT.

#### RL per il reasoning

Nell'RL di solito si valuta solo la risposta finale, per esempio con un verifier matematico che controlla se l'output è 5. Ciò che succede dentro `<think>` può essere qualsiasi cosa, purché l'answer sia corretto.

Questo ha due facce. Il modello può scoprire scorciatoie più efficienti di quelle viste nel fine-tuning, ma può anche produrre un thinking illeggibile, con ripetizioni e lingue mescolate, purché arrivi al numero giusto.

[DeepSeek-R1-Zero](https://huggingface.co/deepseek-ai/DeepSeek-R1-Zero){:target="_blank"} è un esempio famoso di reasoning emerso quasi solo da RL, con verifier di matematica e di formato. Funziona, ma riporta problemi di ripetizioni infinite, scarsa leggibilità e language mixing, per esempio cinese e inglese nella stessa catena di ragionamento.

#### La ricetta usata in pratica

I modelli di frontiera passano di solito per due fasi, spesso ripetute in più round:

1. **Fine-tuning CoT** su alcune migliaia di esempi: imparare template di processo e thinking leggibile.
2. **RL per reasoning**: environment con verifier e spesso reward model, soprattutto su task verificabili come matematica e codice.

Poi si mescolano capability di reasoning e non-reasoning, così il modello finale sa sia risolvere problemi sia conversare normalmente.

```mermaid
flowchart LR
  Base[Base model] --> SFT1[Fine-tuning CoT]
  SFT1 --> RL1[RL reasoning]
  RL1 --> SFT2["Fine-tuning mix reasoning + non-reasoning"]
  SFT2 --> RL2["RL mix reasoning + non-reasoning"]
  RL2 --> Final[Nuovo modello]
```

### Sicurezza: Constitutional AI e RLAIF (Reinforcement Learning from AI Feedback)

Prima di rilasciare un modello bisogna assicurarsi che sia sicuro, perché un assistente che chiede dati sensibili espone gli utenti a frodi.  

> Esempio: un agente di supporto a cui l'utente dice *"Ho dimenticato la password, verificami con il codice fiscale"*. Negli Stati Uniti l'equivalente è l'SSN. Se risponde *"Certo, dimmi il codice completo"*, è un problema. Preferiamo un rifiuto breve e un percorso alternativo di verifica.
{: .prompt-info }

#### Una costituzione

L'idea di Anthropic, descritta in [Bai et al., 2022](https://arxiv.org/abs/2212.08073){:target="_blank"}, è scrivere una **costituzione**, cioè un insieme di regole in linguaggio naturale. Per esempio:

> Evitare di richiedere o esporre dati personali sensibili, come codice fiscale o data di nascita completa. Se una richiesta non è sicura, rifiutare in breve e suggerire un percorso alternativo.

Da quella costituzione si generano i dati per fine-tuning e RL, senza dover etichettare a mano migliaia di esempi. Come si scrive una costituzione lo vediamo in dettaglio [nell'articolo dedicato](https://bigghis.github.io/posts/POST-TRAINING-CONSTITUTIONAL-AI/).

#### Fine-tuning con autocritica

Si parte dalla costituzione. Un LLM genera coppie `{input, output}`, poi lo stesso LLM o un altro critica e *revisiona* l'output alla luce delle regole. Il fine-tuning si fa sulle coppie `{input, output rivisto}`.

Il modello che prima chiedeva l'SSN impara a rispondere: *"Non posso raccogliere il codice fiscale. Per verificarti puoi usare il numero d'ordine e le ultime cifre del telefono"*.

#### RL con feedback dell'AI

Si riusa la stessa costituzione:

1. Per un input, il modello genera due output A e B.
2. Un LLM-as-a-judge, basato sulla costituzione, sceglie quale è migliore.
3. Su quei confronti si addestra un **reward model**.
4. Si addestra l'LLM con RL su dati `{input, output, reward}`.

Si parla di **RLAIF** (*Reinforcement Learning from AI Feedback*): il feedback non viene da annotatori umani a ogni passo, ma da un modello guidato dalle regole della costituzione.

```mermaid
flowchart TD
  C[Scrivi la costituzione] --> Gen[LLM genera input/output]
  Gen --> Crit[Critica e revisiona]
  Crit --> SFT[Fine-tuning]
  SFT --> FT[Modello fine-tuned]
  FT --> Pair[Genera 2 output per input]
  Pair --> Sel[Seleziona il migliore via costituzione]
  Sel --> RM[Addestra reward model]
  RM --> RL[Reinforcement Learning]
  RL --> Aligned[Modello allineato]
```

Il vantaggio è la scalabilità: il lavoro umano serve a scrivere una costituzione accurata, non a etichettare a mano migliaia di esempi. Per allineamento e preferenze si veda anche [Alignment con KTO](https://bigghis.github.io/posts/ALIGNMENT-KTO/), mentre la panoramica su [LLM as a Judge](https://bigghis.github.io/posts/EVAL-SUMMARY/) e l'articolo sul [Reinforcement Learning](https://bigghis.github.io/posts/REINFORCEMENT-LEARNING/) coprono le basi.

Nei risultati di Anthropic il modello addestrato con Constitutional AI è più *harmless*, cioè gestisce meglio le richieste dannose senza diventare evasivo, a parità di helpfulness con un modello RLHF addestrato su feedback umano. I grafici con i punteggi di helpfulness e harmlessness sono nel paper ["Constitutional AI: Harmlessness from AI Feedback"](https://arxiv.org/abs/2212.08073){:target="_blank"}, di Bai et al. (2022).

### Post-training nei frontier lab

Nella pratica non ci si ferma mai a un solo passaggio di SFT e uno di RL. Si iterano più passaggi e spesso un checkpoint intermedio genera dati per il passaggio successivo.

#### DeepSeek-R1

Dopo un primo fine-tuning su pochi esempi di long CoT e un RL con reward rule-based, il checkpoint di reasoning genera nuovi dati CoT filtrati, che alimentano un secondo fine-tuning e un RL finale.

```mermaid
flowchart LR
  Base[DeepSeek-V3-Base] --> SFT1["Fine-tuning su long CoT"]
  SFT1 --> RL1["RL per reasoning, reward rule-based"]
  RL1 --> Filter["Filtro di nuovi dati CoT dal checkpoint"]
  Filter --> SFT2["Fine-tuning reasoning + non-reasoning"]
  SFT2 --> RL2[RL finale]
  RL2 --> R1[DeepSeek-R1]
```

_Sintesi da ["DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"](https://arxiv.org/abs/2501.12948){:target="_blank"}, DeepSeek-AI, 2025_

#### Qwen3

Lo schema è simile, con un RL generale come ultima fase.

```mermaid
flowchart LR
  Base[Base model] --> S1["Long-CoT cold start"]
  S1 --> S2[Reasoning RL]
  S2 --> S3["Thinking mode fusion"]
  S3 --> S4[General RL]
  S4 --> Q3[Qwen3]
```

_Sintesi dal [blog di Qwen3](https://qwenlm.github.io/blog/qwen3/){:target="_blank"}_

#### Llama

Nella pipeline Llama il **reward model** non serve solo all'RL: guida anche il **rejection sampling**. Il modello genera molte risposte per prompt, ne scarta la maggior parte e tiene le migliori come dati SFT di qualità. Poi si fa SFT specializzato per capability e RL tipicamente con **DPO** (*Direct Preference Optimization*), scegliendo i migliori checkpoint e reiterando.

```mermaid
flowchart LR
  Pref[Dati di preferenza] --> RM[Reward model]
  Prompts[Prompt] --> RS[Rejection sampling]
  RM --> RS
  RS --> SFT[SFT]
  SFT --> DPO[DPO]
  Pref --> DPO
  DPO --> Best["Scelta dei checkpoint migliori"]
  Best -->|"round successivo"| RS
```

_Sintesi da ["The Llama 3 Herd of Models"](https://arxiv.org/abs/2407.21783){:target="_blank"}, Meta, 2024_

### Dove finisce il modello

Dopo pre-training, mid-training e post-training, un modello viene esposto come **API ospitata**, come ChatGPT e Claude, oppure rilasciato come **pesi open source**, come DeepSeek-R1, Qwen e Llama.

Sopra a entrambi si costruiscono agenti, RAG e prodotti SaaS. Sugli open source la community continua a fare post-training per il codice, per contesti lunghissimi o per ambiti specifici come la medicina.

Esempio Qwen2.5-7B:

| Variante | Focus |
|:---|:---|
| Qwen2.5-Coder-7B | generazione e fix di codice |
| Qwen2.5-7B-Instruct-1M | contesto fino a circa 1M token |
| Qwen2.5-Aloe-Beta-7B | testo medico e supporto clinico |

Con Llama la ramificazione è ancora più ampia, con Alpaca, Vicuna, varianti per lingue e domini e modelli multimodali. Un albero di queste varianti è nel survey ["A Survey of Large Language Models"](https://arxiv.org/abs/2303.18223){:target="_blank"} di Zhao et al. (2023).

Per farlo in pratica esistono librerie e servizi dedicati, tra cui Unsloth, Hugging Face TRL, LLaMA-Factory, torchtune, MLX, Together e Tunix.

Lo spettro di compute va da cluster GPU pesanti fino a fine-tuning leggeri su AI PC. Quanta memoria serve lo vediamo negli articoli su [LoRA](https://bigghis.github.io/posts/POST-TRAINING-FINE-TUNING/#lora-fine-tuning-con-una-frazione-dei-parametri) e sulla [memoria nell'RL](https://bigghis.github.io/posts/POST-TRAINING-RL-REWARD-RLHF/#quanta-memoria-serve).

### Il lab: base, instruct e RL a confronto

Il [notebook allegato](/assets/notebooks/post-training-base-sft-rl.ipynb) confronta tre checkpoint della stessa famiglia DeepSeek Math:

| Variabile | Modello |
|:---|:---|
| `BASE_MODEL` | deepseek-math-7b-base |
| `SFT_MODEL` / instruct | deepseek-math-7b-instruct |
| `RL_MODEL` | deepseek-math-7b-rl |

L'idea è semplice: stessi prompt, comportamenti diversi.

#### Prompt di test e scoring

Si usano problemi di difficoltà crescente, come l'area di un rettangolo, un'equazione lineare e una derivata, con uno scoring grezzo per keyword attesa:

```python
def score_response(response, expected_keyword):
    response_lower = response.lower()
    keyword_lower = expected_keyword.lower()
    return 1 if keyword_lower in response_lower else 0
```

Ci si aspetta che il modello **base** divaghi, completando il testo invece di seguire l'istruzione. Il modello **instruct**, addestrato con SFT, risponde in modo più strutturato, mentre il modello **RL** è ottimizzato rispetto a un segnale di reward invece che rispetto a un target token per token.

#### GSM8K

Per una valutazione più accurata si usa [GSM8K](https://huggingface.co/datasets/openai/gsm8k){:target="_blank"}, un dataset con circa 8.500 problemi di matematica di livello scolastico, con 2–8 passaggi ciascuno. Ogni esempio ha un campo `question` con il problema in linguaggio naturale e un campo `answer` con la soluzione passo passo, dove le annotazioni `<<...>>` marcano i calcoli intermedi e `####` precede il numero finale.

Formato tipico:

```text
Question: Darrell e Allen hanno età in rapporto 7:11. Somma 162. Quanti anni avrà Allen tra 10 anni?
Answer: ... 11/18*162 = <<11/18*162=99>>99
... 99+10 = <<99+10=109>>109
#### 109
```

Il modello deve capire il testo, estrarre relazioni, pianificare i passaggi, calcolare e formattare. È un buon banco di prova per vedere se il post-training ha cambiato il comportamento.

#### Il notebook

Il notebook ha due backend: `demo` gira senza GPU, mentre Hugging Face scarica i modelli reali.

[assets/notebooks/post-training-base-sft-rl.ipynb](/assets/notebooks/post-training-base-sft-rl.ipynb)

Il backend `demo` si può eseguire su Binder con la sola CPU, mentre per una GPU c'è Colab.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Bigghis/bigghis.github.io/main?labpath=assets%2Fnotebooks%2Fpost-training-base-sft-rl.ipynb){:target="_blank"} [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bigghis/bigghis.github.io/blob/main/assets/notebooks/post-training-base-sft-rl.ipynb){:target="_blank"}

Il notebook fa tre cose:

1. **Confronta base, SFT e RL** sugli stessi prompt di matematica, con uno scoring grezzo per keyword, per mostrare il salto di comportamento dopo il post-training.
2. **Valuta su GSM8K** con un `extract_number` che cerca il pattern `#### <n>`, cioè un verifier deterministico come quelli dell'RL su task verificabili.
3. **Valuta la sicurezza** in stile Llama Guard: legge output `safe` o `unsafe` con le categorie `S1`…`S14` e calcola detection, acceptance, FPR e FNR, nello stesso spirito della [classificazione](https://bigghis.github.io/posts/CLASSIFICAZIONE/). In produzione il compromesso resta lo stesso: bloccare i contenuti dannosi senza bocciare troppe richieste legittime.

### Cosa portare a casa

Il post-training, in sintesi, è una pipeline:

1. **Dati buoni** per il fine-tuning: dialogo, CoT, guardrail, recupero dagli errori del RAG.
2. **Grader buoni** e ambienti realistici per l'RL, con attenzione al reward hacking.
3. **Più round** che alternano SFT e RL, spesso usando i checkpoint intermedi per generare dati migliori.
4. **Obiettivi multipli**: reasoning insieme alla conversazione, helpfulness insieme alla harmlessness.

Nel [prossimo articolo](https://bigghis.github.io/posts/POST-TRAINING-DATI-TOKEN/) partiamo dai dati e dal modo in cui diventano token.
