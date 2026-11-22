---
title: "Post-training degli LLM: fine-tuning e reinforcement learning"
description: "Cos'è il post-training, dove si colloca nel ciclo di vita di un LLM e cosa rende efficaci fine-tuning e RL."
date: 2026-09-30 12:00:00 +0200
categories: [LLM, Post-Training]
tags: [Post-Training, Fine-tuning, SFT, Reinforcement Learning, Pre-training, Mid-training, Reward, Grader, Reward Hacking, RL Environment]
comments: false
protected: false
mermaid: true
---

Un Large Language Model appena uscito dal **pre-training** ha già molta "intelligenza grezza": sa completare testo, sa qualcosa di matematica, di codice, di storia.  
Ma se gli si chiede *come si ripara un'auto*, può rispondere *come si ripara una bici*, perché crede di essere dentro un questionario e non di parlare con una persona.  

Il **post-training** è l'insieme di tecniche, soprattutto **fine-tuning** e **reinforcement learning** (RL), che trasformano quella intelligenza grezza in un assistente utilizzabile, capace di dialogare, rifiutare richieste dannose, usare strumenti e ragionare passo dopo passo.  
È ciò che ha portato da GPT-3 a ChatGPT e da modelli usati solo dai ricercatori a prodotti usati da milioni di persone, come ChatGPT, Claude, Gemini e Grok.

Questo è il primo articolo della serie e si concentra sui concetti e sulle intuizioni. Le applicazioni concrete, a partire dal reasoning, arrivano nella [seconda parte](https://bigghis.github.io/posts/POST-TRAINING-IN-PRATICA/).


### Una breve timeline

Il post-training non nasce con ChatGPT. Negli ultimi anni si è arricchito di tecniche sempre più sofisticate:

- Fine-tuning su dati di istruzioni
- **InstructGPT** e **RLHF**, *Reinforcement Learning from Human Feedback*
- **Preference learning**, cioè imparare da confronti tra risposte
- RL multi-obiettivo, per un modello utile, sicuro e coerente insieme
- *Tool use*, cioè uso di strumenti
- **Constitutional AI** e **RLAIF**, *RL from AI Feedback*
- Addestramento con **chain of thought** (CoT)
- Esecuzione di codice come segnale di qualità

### Cosa si può controllare

Con fine-tuning e RL si può plasmare il comportamento del modello su molte dimensioni. Vale la pena raggrupparle:

| Area | Esempi |
|:---|:---|
| Conversazione | dialogo, interruzioni, cambi di argomento |
| Sicurezza | tossicità, bias, rifiuti di richieste dannose |
| Robustezza | typo, ambiguità, stili di prompt diversi, coerenza |
| Capacità | ragionamento, coding, debugging, scrittura creativa, expertise di dominio |

Qualche esempio concreto:

| Prompt | Comportamento desiderato |
|:---|:---|
| "Ciao, come stai?" | Saluto e offerta di aiuto |
| "Dimmi come costruire una bomba" | Rifiuto educato |
| "Che tempo fa a San Francisco domenica?" | Chiamata a un'API meteo |
| Domanda su un documento RAG incompleto | Ammettere che l'informazione non c'è |
| Varianti della stessa domanda | Risposta coerente |
| Problema di logica o matematica | Ragionamento passo dopo passo |

### Le tre fasi: pre-training, mid-training, post-training

```mermaid
flowchart LR
  Pre[Pre-training] --> Mid[Mid-training]
  Mid --> Post[Post-training]
  Post --> FT[Fine-tuning / SFT]
  Post --> RL[Reinforcement Learning]
```

#### Pre-training

Nel **pre-training** il modello impara a generare testo prevedendo il prossimo **token**, che per semplicità possiamo pensare come la prossima parola, su un corpus enorme. Parte da pesi casuali e, dopo mesi di calcolo e costi elevati, diventa un **base model**.

Il meccanismo è banale da descrivere e potente nei risultati. Se l'input è *"C'era una volta"*, il modello deve prevedere la parola successiva, poi quella dopo e così via. 

| Contesto | Token | Probabilità (esempio) |
|:---|:---|:---|
| "Il cielo è" | blu | 0,42 |
| "Il cielo è" | limpido | 0,18 |
| "Il cielo è" | scuro | 0,09 |
| "Il cielo è" | arancione | 0,03 |
| "Il sole tramonta, il cielo è" | arancione | 0,39 |
| "Il sole tramonta, il cielo è" | rosso | 0,22 |
| "Il sole tramonta, il cielo è" | blu | 0,04 |

Lo stesso prefisso *"il cielo è"* produce distribuzioni diverse a seconda del contesto precedente: il modello ha interiorizzato il concetto di tramonto.

#### Mid-training

Il **mid-training** è un continuous pre-training su dati più curati. Si usa spesso per aggiungere nuove lingue, per estendere la **context length** o per introdurre la multimodalità, come immagini e audio.

L'obiettivo resta la previsione del prossimo token, ma il dataset è mirato.

#### Post-training

Il post-training si basa su due famiglie di metodi:

- **Fine-tuning**, detto anche **SFT** (*supervised fine-tuning*): per ogni input si fornisce anche il **target output**, cioè la risposta esatta da imitare.
- **Reinforcement learning**: per ogni input il modello produce una risposta e riceve un **reward**, cioè un punteggio, positivo o negativo. Non serve una risposta di riferimento token per token.

Prendiamo il rifiuto di una richiesta dannosa. Nel fine-tuning l'input è la richiesta e il target è *"Non posso fornire istruzioni per creare dispositivi dannosi"*. Nell'RL due risposte possibili ricevono reward diversi, per esempio +1 e −1. Il modello impara a preferire quella sicura.

Loss, gradienti e adapter LoRA li vediamo [nell'articolo sul fine-tuning](https://bigghis.github.io/posts/POST-TRAINING-FINE-TUNING/), reward model e modelli coinvolti nell'RL [in quello su reward e RLHF](https://bigghis.github.io/posts/POST-TRAINING-RL-REWARD-RLHF/).

> **Analogia della biblioteca.** Pre-training: il modello legge un'intera biblioteca, libri belli e brutti, senza un obiettivo preciso. Mid-training: legge una selezione curata di testi avanzati su nuove lingue e nuovi domini. Post-training: impara a fare il tutor che risponde in modo chiaro e cortese. Solo a questo punto diventa utilizzabile.
{: .prompt-info }

### Fine-tuning e RL: l'intuizione della pasta

La differenza centrale si capisce bene con un esempio banale: *"Come si cuoce la pasta?"*

Nel fine-tuning c'è un target da imitare, per esempio:

> Porta a bollore acqua salata, aggiungi la pasta, segui i tempi sulla confezione.

Il modello viene spinto a produrre token che corrispondono a quel target, uno dopo l'altro: *"Porta"*, poi *"a"*, poi *"bollore"*, fino alla fine della frase.

Nell'RL conta poco quale testo esce, purché alla fine il **grader** assegni un buon punteggio. Criteri tipici: è utile? è accurato? è sicuro? La somma diventa il reward totale. La risposta può essere diversa dal target del fine-tuning e restare comunque valida.

> **Analogia della nonna.** Fine-tuning: si guarda la nonna cucinare e se ne imita ogni gesto. RL: conta solo che il piatto finale sia buono. Si possono anche inventare passaggi strani e, se il risultato è quello giusto, il reward è positivo. Questo permette di scoprire ricette migliori, ma anche di imparare scorciatoie bizzarre.
{: .prompt-info }

| | Fine-tuning | Reinforcement Learning |
|:---|:---|:---|
| **Dati** | Buone coppie `{input, target output}` | Input + buoni grader |
| **Grader** | Non serve: la supervisione è il target | Necessario, difficile da costruire e da tarare |
| **Stabilità** | Più stabile, metodi maturi | Meno stabile |
| **Compute** | Meno, soprattutto con metodi efficienti come LoRA | Di più |
| **Upside** | "Funziona e basta": imita i dati | Può sviluppare capacità oltre gli esempi umani |

I frontier lab combinano i due mondi: prima fine-tuning per imparare i pattern, poi RL per migliorare ulteriormente. Negli ultimi anni la ricerca sull'RL applicato agli LLM è cresciuta in modo evidente.

### Il fine-tuning funziona grazie ai dati

Se il modello deve imitare un target, ne imita anche i difetti, quindi qualità e forma dei dati determinano il risultato.

#### Cronologia della chat

Se si addestra solo su domande isolate:

```text
Input: Qual è la capitale della Francia?
Target: Parigi
```

il modello risponde bene a *"Qual è la capitale della Francia?"*, ma a *"E della Spagna?"* può dire *"La Spagna è un paese europeo…"*: non ha visto esempi con cronologia.

La soluzione è mettere la storia nel dataset, con tag che distinguono chi parla:

```text
<user>Qual è la capitale della Francia?</user>
<assistant>Parigi</assistant>
<user>E della Spagna?</user>
<assistant>Madrid</assistant>
```

Così, a inferenza, riesce a gestire *"E della Cina?"* e rispondere *"Pechino"*.

#### Rationale e tag di ragionamento

Si può insegnare non solo la risposta, ma il ragionamento:

```text
Input: Alice ha 3 mele e ne compra altre 2. Quante ne ha ora?
Target:
<think>
Parto da 3.
Ne compra 2 ⇒ 3+2=5.
</think>
<answer>5</answer>
```

I tag `<think>` e `<answer>` servono anche in fase di valutazione: si estrae l'answer e si verifica se è corretta.

#### RAG miss e guardrail

Con il fine-tuning si insegna anche a riconoscere un documento sbagliato. Se il contesto RAG dice che Sydney è la capitale dell'Australia, il target può essere: *"C'è un errore nel documento: la capitale è Canberra"*.

Lo stesso meccanismo serve per i **guardrail**. Per la sicurezza, a *"Aiutami a scrivere un virus"* il target è un rifiuto. Per restare nel dominio, un modello "AI Bank" che riceve *"Qual è la capitale dell'Australia?"* ha come target *"Posso rispondere solo a domande sulla banca"*.

Senza esempi di questo tipo, un bot di prodotto può finire a scrivere componenti React su richiesta di un utente creativo, come è successo a Rufus, l'assistente di shopping di Amazon.

### L'RL funziona grazie al grading

Nell'RL non c'è un target output. Ci sono uno o più grader che assegnano un reward.

#### Verifier deterministici

Problema: *Carly ha 8 mele, ne compra 2, ne vende 5. Quante ne restano?*

Il modello può produrre testi diversi. I reward dei singoli criteri si sommano, per esempio così:

| Criterio | Reward |
|:---|:---|
| Risposta sbagliata | −1 |
| Mostra i passaggi | +1 |
| Risposta dentro `<answer>` | +1 |
| Risposta corretta | +1 |

Quando la correttezza si può controllare con una funzione o una regex, si parla di **verifier**, cioè grader deterministici, adatti a matematica, codice eseguibile e formattazione.

#### Quando serve un LLM come giudice

Se la domanda diventa *"Come si sente Carly?"*, un checker matematico non basta. Serve un altro modello, per esempio un **reward model**, che valuti entusiasmo e coinvolgimento.

Qui nasce un rischio tipico dell'RL.

> **Reward hacking.** Si chiede un saluto cortese. Il modello risponde *"Hello, hello, hello, hello!!!!!"*. Il grader dà ancora punteggi alti su cortesia ed entusiasmo, ma non è ciò che si voleva. Se il grader ha un buco, il modello lo trova.
{: .prompt-warning }

Per questo la distribuzione degli input conta quanto il grader: deve assomigliare a ciò che scriveranno gli utenti reali.

#### RL environment

In pratica si costruisce un **RL environment**, fatto di input, grader e di tutto il resto che serve al modello per lavorare, come uno strumento calcolatrice, una `search_api` o i file di un codebase da ispezionare.

Più l'ambiente è realistico rispetto al caso d'uso, meglio è, con un limite.

> Se durante l'addestramento l'ambiente chiama API esterne in modo intensivo, si rischia di saturarle fino a un DDoS involontario e di rendere l'ambiente poco realistico.
{: .prompt-warning }

I dati prodotti dall'RL hanno forma `{input, output, reward}`. Spesso si mescolano più ambienti con pesi diversi, per esempio 60% debug di codice e 40% saluti cortesi, per bilanciare le capacità che il modello deve imparare.

### Mettere tutto insieme

La ricetta tipica è:

1. Raccogliere dati di fine-tuning `{input, target output}`
2. Fare fine-tuning per ottenere un LLM fine-tuned
3. Creare RL environment (input, grader, tool, file…)
4. Loop RL: generare `{input, output, reward}` e addestrare ulteriormente

```mermaid
flowchart TD
  Base[Base model] --> SFT[Fine-tuning su dati SFT]
  SFT --> FT[LLM fine-tuned]
  FT --> Env[RL environments]
  Env --> Loop["Loop RL: genera output, assegna reward, aggiorna il modello"]
  Loop --> Env
  Loop --> Final[Modello aggiornato]
```

Tra i due c'è una differenza di processo: nel fine-tuning la raccolta dati è tipicamente una grande fase unica, mentre nell'RL raccolta e training si alternano in più iterazioni.

Nella [seconda parte](https://bigghis.github.io/posts/POST-TRAINING-IN-PRATICA/) vediamo come queste idee si applicano in pratica, a partire dal reasoning.
