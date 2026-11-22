---
title: "Post-training degli LLM: quali dati e quanti, per fine-tuning e RL"
description: "Come stimare quanti dati servono, quali forme usare per fine-tuning e RL, come metterli insieme in una pipeline reale e come bilanciare mix e reward."
date: 2026-11-01 10:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Dataset, Fine-tuning, Reinforcement Learning, Reward Model, Data Mixing, DeepSeek, LoRA, Rollout]
comments: false
protected: false
mermaid: true
math: true
---

Nell'[articolo precedente](https://bigghis.github.io/posts/POST-TRAINING-EVAL-LAB/) erano gli eval a decidere su quali dati addestrare il modello. Qui ci chiediamo quanti dati servono e in che forma.

Nel post-training vale il principio *garbage in, garbage out*. Se i dati di training sono rumorosi o incoerenti, l'algoritmo li applica al modello così come sono e in inferenza l'output ha la stessa scarsa qualità.

Il **pre-training** e il post-training usano i dati in modi diversi. Nel pre-training conta soprattutto la **scala**: il modello deve imparare capacità generali su un mare di testo. Un punto di riferimento è il paper [Chinchilla](https://arxiv.org/abs/2203.15556){:target="_blank"} di Hoffmann et al. (2022): in quella logica un modello da 10 miliardi di parametri andrebbe addestrato su circa 200 miliardi di token. GPT-3, per esempio, è stato pre-addestrato su circa 300 miliardi di token.

Il post-training serve ad affinare il comportamento di un modello e i suoi dataset sono più piccoli di ordini di grandezza. InstructGPT, il predecessore di ChatGPT, ha usato circa 13.000 prompt per il fine-tuning e circa 33.000 prompt classificati per il reward model. Più dati aiutano ancora, ma molto meno della loro qualità. Nella pratica 100 esempi curati battono 10.000 esempi rumorosi, anche se questi ultimi sono sintetici e facili da produrre.

Nel post-training non si ricrea da zero ciò che manca nel modello base: lo si raffina e lo si allinea.

### Quanti dati servono

La quantità giusta dipende da cosa sa già il modello che si sta addestrando. Prima di raccogliere migliaia di esempi conviene sempre [valutare il modello base](https://bigghis.github.io/posts/POST-TRAINING-ERROR-ANALYSIS/) e vedere dove fallisce.

Un esempio: vogliamo che il modello gestisca un nuovo formato d'esame di calcolo.

| Cosa sa già il modello | Quanti esempi tipicamente bastano |
|:---|:---|
| Conosce già il calcolo, serve solo il nuovo formato | circa 20 problemi di pratica |
| Non ha mai visto il calcolo e deve imparare l'intera materia più il formato | migliaia di esempi |
| Non ha quasi mai visto la matematica | centinaia di migliaia di esempi |

Se una capacità non c'è nel pre-training, il post-training non la inventa a basso costo. Per questo si parte in piccolo, si legge il segnale sugli eval e si scala solo quando l'ipotesi tiene, fino ai **rendimenti decrescenti**.

![Rendimenti decrescenti schematici per fine-tuning, preferenze e rollout](/assets/images/post-training/dati-rendimenti-decrescenti.png)
_I numeri sono ordini di grandezza empirici._

| Scala | Fine-tuning | Preferenze per il reward model | Rollout RL |
|:---|:---|:---|:---|
| Piccola | circa 20: cambiamenti di formato | circa 100: tono, cortesia, rifiuti semplici | 5k–20k: capire se il reward model muove l'LLM |
| Media | 100–1k: si vede un cambiamento reale; 1k è spesso il punto di svolta per compiti di dominio | 1k–10k: distinzioni più sottili, come fattualità contro lunghezza o innocuità contro utilità | 20k–100k: aggiornamenti di media scala |
| Grande | 10k: tipico dei lab di frontiera; 100k: adattamento di dominio | circa 100k: copertura multi-dominio e open QA | 100k–1M+: allineamento ampio, oltre il quale compute e memoria diventano il vincolo |


### Dati per il fine-tuning

La forma dei dati per il fine-tuning è quella già vista in [dati e token](https://bigghis.github.io/posts/POST-TRAINING-DATI-TOKEN/): coppie `{input, target output}`. Se serve il ragionamento, il target include i passaggi, per esempio tra tag `<think>`, seguiti dalla risposta finale.

Si possono anche insegnare **tag personalizzati**. Nell'esempio seguente l'input contiene un blocco `<api>` con il meteo del giorno. L'output deve rispondere al problema e produrre anche un tag `<display_weather>` con l'emoji da mostrare in interfaccia. Il modello impara a trattare quei tag come parte del contratto tra input e output.

```text
Input:
<api>Today's weather is sunny</api>
Alice ha 3 mele e ne compra altre 2 nei giorni di sole. Quante ne ha ora?

Target:
<think>
Parto da 3. Ne compra 2 ⇒ 3+2=5.
</think>
<answer>5</answer>
<display_weather>☀</display_weather>
```

#### Il ciclo iterativo

Il dataset definitivo non nasce al primo tentativo. Si lavora sui fallimenti, come nell'error analysis:

1. Partire con circa 20 esempi e un fine-tuning LoRA.
2. Valutare e trovare il pattern di errore peggiore.
3. Aggiungere 3–5 esempi vicini che contrastano quel pattern.
4. Ripetere il training, rivalutare, ricominciare.

Esempi tipici di correzioni mirate:

| Pattern trovato | Cosa aggiungere |
|:---|:---|
| Omette `<display_weather>` quando "sunny" è accanto a una punteggiatura | Vicini con punteggiatura, sinonimi come "bright sunshine", maiuscole diverse |
| Usa l'emoji sbagliata per "clear skies" | Controesempi espliciti: cielo sereno → ☀, non ☁ |
| Senza tag `<api>` produce comunque i tag di ragionamento o meteo | Esempi senza tag API, con risposta diretta e nessun tag superfluo |
| Schema non rispettato: spazi, tag aperti, campi mancanti | Esempi con aderenza stretta allo schema |

Quando si aggiungono i vicini, conviene variare anche l'input, con altri problemi e altri numeri. Altrimenti il modello memorizza un solo esempio.

#### Quando fermarsi

Il segnale non è la loss sul training che continua a scendere. Ci si ferma quando gli eval dicono che il modello è abbastanza buono oppure migliore di quello in produzione. Gli eval controllano in modo automatico gli aspetti che contano: una regex verifica lo schema dei tag, una mappatura semantica controlla che "sunny", "clear" e "bright" portino tutti a ☀ e un verifier controlla la risposta, che in matematica è un confronto numerico.


### Dati per l'RL

Nell'RL non c'è un target fisso. Servono soprattutto:

1. una lista di input vari, con buona copertura del compito;
2. i **rollout** `{input, output}`, cioè le risposte che il modello genera a partire da un input, più di una per input;
3. le **trajectory** `{input, output, reward}`, cioè quelle risposte con il punteggio assegnato dai grader;
4. se c'è un reward model, le **preferenze** `{input, output A, output B, preferenza}`.

Le stesse regole del fine-tuning valgono anche qui: qualità e diversità contano più della mole.

#### Regole pratiche sui rollout

**Non tutti i rollout sono utili.** Molti sono ridondanti o troppo simili. Conviene filtrare e tenere il sottoinsieme ad alto segnale, che costa meno e insegna di più.

**Difficoltà moderata.** Input troppo facili o troppo difficili danno reward poco discriminanti. È lo stesso problema che si affronta con l'[advantage in GRPO](https://bigghis.github.io/posts/POST-TRAINING-PPO-GRPO/#quando-grpo-non-impara-nulla). In pratica si possono tenere i prompt su cui, su $$k$$ campioni, il tasso di successo non è né 0 né 1:

```python
def prompt_utili(prompt_to_rewards, lo=0.15, hi=0.85):
    """prompt_to_rewards: dict[str, list[float]] con reward in [0, 1]."""
    tenuti = []
    for prompt, rewards in prompt_to_rewards.items():
        rate = sum(r > 0.5 for r in rewards) / max(len(rewards), 1)
        if lo < rate < hi:
            tenuti.append(prompt)
    return tenuti
```

**Reward rumorosi.** Se il reward model è incerto, quel segnale fa più danno che utilità. Si possono scartare le trajectory su cui il reward model è molto incerto, per esempio quando i campioni del giudice hanno alta varianza o la confidenza è bassa.

**Reward composito.** Un solo punteggio è spesso troppo povero. Meglio più componenti, come fattualità, stile, completezza e sicurezza, unite in una somma pesata. Lo avevamo visto parlando di [grader e reward hacking](https://bigghis.github.io/posts/POST-TRAINING-EVAL-RL-RED-TEAMING/).

**Calibrazione del reward model.** I reward model tendono ad attaccarsi a tratti superficiali. Il caso classico è "più lungo vuol dire migliore". Per contrastarlo si aggiungono controesempi: risposte lunghe ma scadenti e risposte brevi ma eccellenti.

**Divario rispetto al giudizio umano.** Se il reward model dà 42 e l'eval umano dà 20 sulla stessa risposta, quel divario va chiuso con esempi mirati. Servono casi con reward alto e giudizio umano basso, casi con la situazione opposta e uno split ben fatto tra preferenze di train e di eval.

**Offline o online.** Nella modalità offline si raccoglie un set di preferenze, si addestra il reward model e lo si congela. È stabile e riproducibile, ma limitato dalla copertura iniziale, ed è il punto da cui partire. Nella modalità online il reward model si aggiorna mentre l'LLM migliora, con preferenze su output nuovi, click o altri segnali. È più adattivo ma anche più costoso.

**Reward lenti o costosi.** I verifier pesanti, come le catene di ragionamento lunghe o i benchmark di performance del codice su più dispositivi, non vanno eseguiti a ogni step. Si eseguono in modo selettivo, facendo attenzione a non mescolare i punteggi di un LLM "vecchio" con quelli di uno già aggiornato.

Quanto alla scala del reward model, poche decine o centinaia di coppie bastano per tratti grossolani come la cortesia. Per compromessi sottili ne servono migliaia, mentre un dominio aperto e con molti intenti ne richiede centinaia di migliaia.

### Mettere fine-tuning e RL nella stessa pipeline

Nella produzione reale non c'è un solo dataset ma ce ne sono diversi, che alimentano fasi diverse. La pipeline di [DeepSeek-R1](https://arxiv.org/abs/2501.12948){:target="_blank"} è un buon caso concreto, già abbozzato in [post-training in pratica](https://bigghis.github.io/posts/POST-TRAINING-IN-PRATICA/#deepseek-r1). Qui guardiamo i dati.

```mermaid
flowchart TD
  Cold["Cold-start: seed long CoT"] --> SFT1["Fine-tuning iniziale"]
  SFT1 --> RL1["RL reasoning"]
  RL1 --> Synth["Reasoning sintetico ~600k<br/>rejection sampling + filtri"]
  V3["Dati non-reasoning da V3"] --> Mix
  Synth --> Mix["Mix FT ~800k<br/>75% reasoning / 25% no"]
  Mix --> SFT2["Fine-tuning combinato"]
  SFT2 --> RL2["RL su mix reasoning + non-reasoning"]
  RL2 --> R1["Modello finale"]
```

Le parti principali sono queste:

| Dataset | Ruolo |
|:---|:---|
| Seed **cold-start** con long chain of thought | Pochi esempi, molto dettagliati: insegnano formato e stile di ragionamento |
| Reasoning **sintetico**, circa 600k | Generato in massa, poi filtrato |
| Non-reasoning, circa 200k, nello stile di DeepSeek-V3 | Coppie input/output con risposte dirette, senza CoT esplicito |
| Mix finale, circa 800k | Circa 75% reasoning e 25% non-reasoning, prima di altri round di RL |

Sul reasoning sintetico i filtri contano quanto la generazione. Si usa il **rejection sampling**, che genera molte risposte e tiene le migliori, poi si eliminano le risposte che mescolano lingue e il codice quando non è richiesto. Senza questi passaggi, 600k esempi diventano 600k esempi di rumore.

Il messaggio operativo è pianificare più dataset, ciascuno con uno scopo preciso, da unire solo dopo averli puliti. Come costruire e filtrare i pezzi sintetici lo vediamo in dettaglio [sui dati sintetici](https://bigghis.github.io/posts/POST-TRAINING-DATI-SINTETICI/).

### Bilanciare dati e reward

Anche con dataset puliti, le proporzioni decidono il comportamento. Il compromesso classico è tra **generalizzazione** e **specializzazione**.

Se si addestra al 90% su domande di coding e al 10% su testo generale, il modello diventa bravissimo a programmare ma può fallire su "di che colore è il cielo?". Un riequilibrio tipico potrebbe essere 60% QA generale, 30% coding e 10% sicurezza. I numeri giusti però si trovano solo con esperimenti piccoli a percentuali diverse, guidati dagli eval e dall'uso reale degli utenti.

Con `datasets` di Hugging Face si può creare un dataset misto così:

```python
from datasets import interleave_datasets

dati_misti = interleave_datasets(
    [qa_generale, coding, safety],
    probabilities=[0.60, 0.30, 0.10],
    seed=42,
    stopping_strategy="all_exhausted",
)
```

A volte il conflitto non si risolve con un unico mix. Se migliorare le lingue con poche risorse peggiora le lingue principali, quelle che usano i clienti, conviene separare. Si usano adapter LoRA diversi per ogni compito oppure modelli diversi, invece di un solo compromesso mediocre.

Lo stesso vale per i pesi del reward. Se il reward model massimizza solo l'utilità, il modello può rispondere anche con consigli azzardati. Per contrastarlo si ribilancia, per esempio:

$$
R = 0{,}4 \cdot \text{helpfulness} + 0{,}4 \cdot \text{safety} + 0{,}2 \cdot \text{truthfulness}
$$

Se la concisione è andata troppo oltre, come in "Perché dormire è importante?" → "Fa bene", non esiste un ottimo unico. Si lavora sulla **frontiera di Pareto** tra brevità e completezza, oppure si introducono nei dati comportamenti diversi per tipo di domanda:

| Scenario | Comportamento desiderato |
|:---|:---|
| Trivia e fatti, come "Capitale della Francia?" | Una riga: "Parigi." |
| Domande causali o esplicative | Risposta con profondità |
| Input ambiguo, come "Parlami di Python" | Chiedere un chiarimento prima di rispondere |

Infine, specializzandosi, qualche capacità generica può indebolirsi. Prima di sistemarla conviene chiedersi se serve ancora. Se il prodotto è uno specialista, gli eval di business contano più delle classifiche generiche sul web.

Il bilanciamento va rivisto nel tempo: in produzione la distribuzione degli utenti cambia e mix e reward vanno ritarati.

### Cosa portare a casa

Nel post-training la qualità batte la quantità, mentre il pre-training usa dati di ordini di grandezza più numerosi. Si parte dagli eval sul modello base, poi si costruiscono dataset piccoli e si scala fino ai rendimenti decrescenti. Nel fine-tuning si lavora con coppie mirate, in un ciclo di error analysis, pochi esempi di correzione e nuova valutazione, partendo da LoRA e passando al full fine-tuning solo se serve. Nell'RL servono input diversificati, rollout filtrati, difficoltà moderata e un reward model calibrato, partendo dalla modalità offline. Una pipeline reale usa più dataset con ruoli diversi, che si uniscono in un mix consapevole e si regolano sugli eval e sull'uso reale.

Checklist operativa:

1. Cosa sa già il modello base su questo compito?
2. Qual è il set minimo che può falsificare l'ipotesi di correzione?
3. Si stanno ottimizzando qualità e copertura oppure solo la dimensione del file?
4. Fine-tuning e RL hanno ciascuno i dati nella forma giusta?
5. Dopo il mix, gli eval di specializzazione e di regressione sono ancora verdi?

Nel [prossimo articolo](https://bigghis.github.io/posts/POST-TRAINING-DATI-SINTETICI/) vediamo come generare, filtrare, trasformare e valutare dati sintetici in modo che restino ad alto segnale.
