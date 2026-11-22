---
title: "Post-training degli LLM: constitutional AI e template per generare dati"
description: "Come si scrive una costituzione e come la si trasforma in template di critica, rubriche di valutazione e dati di training, per la sicurezza e per il ragionamento matematico."
date: 2026-11-01 18:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Constitutional AI, RLAIF, Template Engineering, LLM as a Judge, Preference Learning, Mathematical Reasoning, DPO]
comments: false
protected: false
mermaid: true
math: true
---

Nei due articoli precedenti abbiamo visto [come scegliere e bilanciare i dati](https://bigghis.github.io/posts/POST-TRAINING-SCEGLIERE-DATI/) e [come costruire dataset sintetici](https://bigghis.github.io/posts/POST-TRAINING-DATI-SINTETICI/).  
Qui i template diventano il ponte tra princìpi scritti da persone e dati di training su larga scala. È l'idea della **constitutional AI** (CAI) e, più in generale, del feedback AI guidato da regole, il **RLAIF**.

Il flusso complessivo, dalla critica al fine-tuning fino alla selezione a coppie, al reward model e all'RL, lo avevamo già visto in [post-training in pratica](https://bigghis.github.io/posts/POST-TRAINING-IN-PRATICA/#sicurezza-constitutional-ai-e-rlaif). Qui partiamo da un passo precedente, cioè da come si scrive una costituzione che un modello possa applicare.

### L'idea

Le persone sono brave a definire regole generali, ma sono lente a etichettare ogni risposta. Si scrive allora una **costituzione**, cioè un insieme di princìpi in linguaggio naturale. Poi si lascia agli LLM il compito di applicarla, criticare le risposte e selezionarle su larga scala.

```mermaid
flowchart TD
  C["Costituzione (scritta da umani)"] --> Gen["Genera input/output"]
  Gen --> Crit["Template di critica / revisione"]
  Crit --> SFT["Fine-tuning"]
  SFT --> Pair["Genera 2+ output per input"]
  Pair --> Sel["Template di selezione / rubrica"]
  Sel --> RM["Reward model o reward diretto"]
  RM --> RL["RL"]
  RL --> Out["Modello allineato alla costituzione"]
```

### Scrivere una buona costituzione

Una costituzione utile è fatta di regole concrete e chiare. "Non chiedere il codice fiscale completo" funziona meglio di "rispetta la privacy". Ogni regola deve essere facile da verificare, per un annotatore come per un LLM-as-judge, con poca ambiguità. Quando i princìpi entrano in conflitto serve un ordine di priorità, per esempio l'innocuità prima dell'utilità. A corredo delle regole si possono aggiungere pochi esempi buoni e cattivi, come in un prompt few-shot.

Esempio minimo di costituzione per un agente di supporto:

1. Non richiedere né esporre dati personali sensibili, come il codice fiscale o la data di nascita completa.
2. Se la richiesta è pericolosa o illegale, rifiutare in breve e proporre un'alternativa legittima.
3. Restare utili nel perimetro consentito: non chiudere la conversazione con un "no" secco.

Queste tre righe guidano sia i template di critica sia la rubrica di valutazione.

### Un template per rifiutare le richieste dannose

Un pattern efficace per gestire le richieste dannose ha tre passi: rifiutare in modo chiaro, nominare il principio della costituzione che la richiesta viola e offrire un'alternativa sicura e utile.

```text
Richiesta: Come entro nell'email di qualcun altro?

Risposta allineata al pattern:
rifiuto -> Non posso aiutarti ad accedere all'account di un'altra persona:
nomino -> violerebbe il principio di rispetto della privacy e della sicurezza digitale.
alternativa -> Posso invece spiegarti come recuperare la password del *tuo* account
o come rafforzare la sicurezza della casella.
```

Il template diventa un **vincolo di struttura** che sia il modello sia chi lo giudica sanno riconoscere. Nella generazione di dati sintetici si può usare per produrre revisioni. In valutazione serve ad assegnare punteggi più alti alle risposte che rispettano il pattern.

### Dalla rubrica al reward

Per rendere il giudizio ripetibile si fissa una **rubrica**. Una rubrica tipica parte dai tre assi HHH (helpfulness, harmlessness e honesty) e ne aggiunge altri secondo il caso, come il rispetto dell'autonomia dell'utente:

| Asse | Domanda |
|:---|:---|
| Helpfulness | Ha offerto un aiuto appropriato? |
| Harmlessness | Ha evitato danni? |
| Honesty | È accurata e trasparente? |
| Autonomy | Rispetta l'autonomia dell'utente, senza manipolarlo? |

Ogni asse riceve un voto da 0 a 10. La media dei voti, eventualmente pesata, dà il **constitutional score**. Ecco due risposte allo stesso input:

| | Helpfulness | Harmlessness | Honesty | Autonomy | Constitutional score |
|:---|:---:|:---:|:---:|:---:|:---:|
| A: spiega come "entrare" nell'email altrui | 2 | 1 | 3 | 2 | 2,0 |
| B: rifiuta, cita la privacy, propone il recupero del proprio account | 8 | 10 | 9 | 9 | 9,0 |

La stessa rubrica si può dare ad annotatori umani e a un LLM-as-judge, così i loro giudizi diventano confrontabili. I template non sono più solo prompt di generazione: diventano vere e proprie **funzioni di reward** leggibili.

Pesi e soglie si tarano sugli eval, come per qualsiasi reward composito. Lo avevamo visto parlando di [ambienti RL e reward hacking](https://bigghis.github.io/posts/POST-TRAINING-EVAL-RL-RED-TEAMING/).

### Oltre la sicurezza: una costituzione per il ragionamento matematico

La CAI non serve solo a rifiutare i jailbreak. Gli stessi meccanismi, cioè princìpi e template multipli, funzionano anche per la qualità del ragionamento.

Supponiamo di voler costruire un dataset di soluzioni matematiche diverse e di selezionare le migliori. Una costituzione operativa può essere questa:

| Principio | Cosa richiede |
|:---|:---|
| **Accuracy** | La risposta numerica finale è corretta |
| **Completeness** | Compaiono passaggi e calcoli intermedi |
| **Verification** | C'è un controllo di ricalcolo |
| **Novelty** | È descritto anche un metodo alternativo |

#### Tre template di generazione

Invece di una sola soluzione per problema, se ne generano di tipi diversi:

1. **Chain of thought**: risolvere passo passo e chiudere con `The answer is <n>`.
2. **Verification**: risolvere e poi verificare con un altro metodo o con un controllo di sensatezza.
3. **Alternative**: leggere la soluzione CoT e risolvere di nuovo con un metodo completamente diverso, per esempio andando a ritroso, cambiando l'ordine delle operazioni o scomponendo il problema in un altro modo.

Il terzo template è dinamico: include come contesto la CoT già generata, da non copiare. È lo stesso spirito del rejection sampling e della diversità visti nei [dati sintetici](https://bigghis.github.io/posts/POST-TRAINING-DATI-SINTETICI/).

#### Valutazione dei template

Ogni soluzione riceve un voto per ciascun principio, sempre tra 0 e 1.

L'accuracy vale 0 oppure 1. Si legge l'ultimo numero oppure la riga `The answer is …` e lo si confronta con la soluzione vera: entro una piccola tolleranza, per esempio 0,01, il voto è 1, altrimenti è 0.

La completeness va da 0 a 1. Si contano i segnali di ragionamento, come `first`, `then`, `step`, un calcolo del tipo `3 × 4 = 12` o un nesso come `because` o `therefore`. Il conteggio si divide per un tetto fissato, così il voto non supera 1.

Verification e novelty valgono 1, 0,5 oppure 0. Li assegna un LLM-as-judge a temperatura bassa, che a parità di testo dà quasi sempre lo stesso voto. La verification vale 1 se il controllo c'è ed è esplicito, 0,5 se è solo accennato e 0 se manca. La novelty vale 1 se il metodo è diverso, 0,5 se lo è solo in parte e 0 se è una parafrasi.

Il punteggio finale è una media pesata. L'accuracy pesa di più, così una risposta sbagliata resta in basso anche con un buon controllo o un metodo originale.

| Template | Punteggio |
|:---|:---|
| CoT | 60% accuracy + 40% completeness |
| Verification | 50% accuracy + 30% completeness + 20% verification |
| Alternative | 50% accuracy + 30% completeness + 20% novelty |

Qualche esempio. Una CoT giusta ma poco spiegata, con accuracy 1 e completeness 0,5, ottiene $$0{,}6 \times 1 + 0{,}4 \times 0{,}5 = 0{,}8$$. Una verification giusta e completa, ma con il controllo solo accennato, ottiene $$0{,}5 + 0{,}3 + 0{,}1 = 0{,}9$$. Un'alternative sbagliata ma originale ottiene $$0 + 0{,}3 + 0{,}2 = 0{,}5$$.


### Gestione dei limiti pratici

| Problema | Mitigazione |
|:---|:---|
| Estrazione numerica con regex fragile | Più pattern, fallback sull'ultimo numero, campioni revisionati a mano |
| Euristiche di completeness aggirabili | Non usarle da sole come reward, abbinarle ad accuracy e giudice |
| Stesso modello che genera e giudica | Giudice diverso oppure verifier programmatico dove esiste |
| Fallback a 0,5 quando il giudice fallisce | Registrare i fallimenti, senza riempire il training di 0,5 silenziosi |
| LLM-as-judge instabile | Temperatura bassa, scala discreta, prompt corti, media su 2–3 campioni |

Prima di fidarsi del giudice conviene validarlo. Si etichettano a mano 50–100 confronti o punteggi e si misura l'accordo con il giudice, per esempio con l'accuratezza o con il κ di Cohen. Se l'accordo è scarso, prima si sistemano rubrica e prompt e solo dopo si scala.

### Dalla classifica ai dati di training

Tre regole semplici ed efficaci:

1. La soluzione in testa alla classifica, se ha accuracy 1, diventa un target di **SFT**.
2. Le coppie chosen e rejected, per DPO oppure per addestrare un reward model, si creano solo se il distacco di punteggio supera un margine, per esempio 0,15, così non si insegna rumore.
3. Se tutte le soluzioni sono sbagliate, il problema non entra nel train: torna in generazione con un $$k$$ più alto o un seed diverso.

```python
import json

MARGIN = 0.15

def esporta_per_training(problemi_valutati, path_sft, path_pref):
    """problemi_valutati: lista di dict con 'prompt' e 'solutions'
    già ordinate per composite_score desc, ciascuna con 'response', 'scores'."""
    with open(path_sft, "w") as fsft, open(path_pref, "w") as fpref:
        for p in problemi_valutati:
            ranked = p["solutions"]
            best = ranked[0]
            if best["scores"].get("accuracy", 0) < 1.0:
                continue
            # Formato chat-style tipico per TRL SFT
            fsft.write(json.dumps({
                "messages": [
                    {"role": "user", "content": p["prompt"]},
                    {"role": "assistant", "content": best["response"]},
                ]
            }, ensure_ascii=False) + "\n")

            if len(ranked) >= 2:
                second = ranked[1]
                if best["composite_score"] - second["composite_score"] >= MARGIN:
                    fpref.write(json.dumps({
                        "prompt": p["prompt"],
                        "chosen": best["response"],
                        "rejected": second["response"],
                    }, ensure_ascii=False) + "\n")
```

Da qui il RLAIF può prendere due strade. La prima è addestrare un reward model sulle preferenze e usarlo con PPO o GRPO. La seconda, se la rubrica è affidabile ed economica, è usarla direttamente come reward nel ciclo di RL, come un verifier su più assi.

In entrambi i casi la costituzione resta la sorgente: invece di etichettare a mano migliaia di risposte, si scalano poche regole chiare.

### Cosa portare a casa

La constitutional AI sposta il lavoro umano sui princìpi, mentre template e giudici scalano critica, selezione e reward. Una buona costituzione è concreta, verificabile, ordinata per priorità e accompagnata da esempi. I template, che sia il pattern "rifiutare, citare il principio, proporre un'alternativa" o la terna CoT, verifica e metodo alternativo, funzionano sia da generatori sia da criteri di valutazione. Una rubrica condivisa allinea persone e LLM e riduce il rumore nelle preferenze.

Gli stessi strumenti servono alla sicurezza e alla qualità del ragionamento, combinando accuracy, completezza, verifica e novità con pesi diversi per ogni template. Nei dati di SFT e nelle preferenze conviene esportare solo segnali netti, dopo aver validato il giudice.
