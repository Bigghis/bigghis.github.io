---
title: "Post-training degli LLM: costruire un dataset sintetico"
description: "Come generare, filtrare, trasformare e valutare dati sintetici per il post-training, partendo dagli errori del modello e da esempi reali."
date: 2026-11-01 14:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Synthetic Datasets, Rejection Sampling, Template Engineering, LLM as a Judge, Deduplication, Distilabel, vLLM]
comments: false
protected: false
mermaid: true
math: true
---

Nell'[articolo precedente](https://bigghis.github.io/posts/POST-TRAINING-SCEGLIERE-DATI/) abbiamo visto quali dati servono e quanti. Quando quelli reali non bastano, si possono far produrre a un LLM.

### Perché i dati sintetici

Le persone sono brave a giudicare e a scrivere regole, ma il loro lavoro è lento e costoso. Gli LLM sono l'opposto: veloci, economici e facili da scalare, quindi si possono usare per creare dataset di addestramento. L'output di un LLM però è rumoroso e va filtrato prima di poterlo usare.

Per questo alla **generazione** seguono il **filtro** e la **trasformazione** dei dati.


### La pipeline in quattro fasi

```mermaid
flowchart LR
  Gen["Generare"] --> Fil["Filtrare"]
  Fil --> Tra["Trasformare"]
  Tra --> Sco["Assegnare punteggi"]
  Sco --> Out["Dataset ad alto segnale"]
```

Ogni fase può usare un LLM, regole programmatiche o entrambi. L'ordine conta. Filtrare prima di trasformare evita di "abbellire" spazzatura, mentre assegnare i punteggi alla fine decide cosa entra nell'SFT, nelle preferenze o nei rollout.

### Prima di generare

1. **Obiettivo dagli errori.** Il dataset sintetico risponde a un pattern emerso dall'[error analysis](https://bigghis.github.io/posts/POST-TRAINING-ERROR-ANALYSIS/), non a un generico "ci servono più dati".
2. **Seed reali.** Un seed è un esempio vero, come una domanda, un ticket, un log o un problema. Ne bastano pochi. Con i **template** si generano poi varianti intorno a questi casi reali. Senza seed il modello inventa casi facili e poco utili.
3. **Schema del record.** Un JSONL con provenienza tracciabile, per poterlo filtrare e riprodurre. Nell'esempio, insieme all'input e all'output, si conservano i metadati del processo di generazione.

```json
{
  "id": "math-0042-k3",
  "split": "train",
  "input": "Quanto fa 37 × 42?",
  "output": "<think>...</think><answer>1554</answer>",
  "meta": {
    "generator": "qwen2.5-72b-instruct",
    "template_id": "cot_v3",
    "temperature": 0.7,
    "n_candidates": 8,
    "kept_rank": 1,
    "scores": {"accuracy": 1.0, "completeness": 0.8},
    "filters": ["single_language", "no_code", "verifier_ok"]
  }
}
```

4. **Holdout e contaminazione.** Conviene tenere da parte porzioni di dataset mai usate per decidere template o filtri. Va anche controllato che i dati sintetici non siano near-duplicate del test set, come visto parlando di [MinHash e leakage](https://bigghis.github.io/posts/POST-TRAINING-DATI-TOKEN/#near-duplicate-e-minhash).
5. **Licenze e termini d'uso.** Va verificato che il modello generatore consenta di usare i suoi output per addestrare altri modelli, perché non tutti lo permettono.

### Generare

Le leve pratiche sono tre:

- **Template di prompt** sui seed: `"Risolvi passo passo: {question}"`, con un ciclo sui seed.
- **Diversità di campionamento**: temperatura e top-p più alti per esplorare, più bassi per risposte stabili da tenere come target.
- **Espansione del compito**: riscrivere un problema in versione più facile o più difficile, oppure far rispondere da personaggi diversi, come studente, tutor o revisore, per variare tono e struttura.

#### Rejection sampling

Su certi input il modello sbaglia quasi sempre. Se si genera una sola risposta e la si scarta, quegli input scompaiono dal dataset. Il **rejection sampling** (campionamento con rifiuto) genera $$k$$ candidati e tiene i migliori, con un criterio chiamato best-of-$$k$$.

```text
Input:  Quanto fa 37 × 42?
A: 1600   ← scarta
B: 1564   ← scarta
C: 1554   ← tieni (verifier OK)
```

Con vLLM si possono chiedere più completamenti per prompt:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct")
params = SamplingParams(temperature=0.8, top_p=0.95, n=8, max_tokens=512)

outputs = llm.generate(["Quanto fa 37 × 42? Spiega i passaggi."], params)
candidati = [o.text for o in outputs[0].outputs]

def verifier(testo: str, atteso: int = 1554) -> bool:
    # estrazione semplificata: ultima sequenza di cifre
    import re
    nums = re.findall(r"-?\d+", testo.replace(",", ""))
    return bool(nums) and int(nums[-1]) == atteso

tenuti = [c for c in candidati if verifier(c)][:1]
```

Se dopo $$k$$ tentativi non resta nulla di valido, non va forzato un esempio sbagliato. Si può alzare $$k$$, cambiare template o usare un generatore più capace. In alternativa si segna quel seed come scoperto e lo si tratta a parte, con dati umani o riformulando il problema.

Il giudice può essere un verifier programmatico, come un controllo matematico, un test di unità o uno schema JSON. Può anche essere un **LLM as a judge** guidato da regole, un'idea che riprendiamo con la [constitutional AI](https://bigghis.github.io/posts/POST-TRAINING-CONSTITUTIONAL-AI/).

### Filtrare

Senza filtro, generare di più peggiora il modello. Con un buon filtro si può generare con più fiducia di creare dati utili.

| Tipo di filtro | Esempi |
|:---|:---|
| Regole | Formato dei tag, lunghezza minima e massima, lingua unica, niente codice se non richiesto |
| Qualità | Tossicità, volgarità, accuratezza, coerenza, pertinenza al prompt |
| Verifier "in un altro modo" | Ricalcolo con un metodo diverso, test automatici sul codice |
| Collapse e dedup | Exact match, MinHash, similarità semantica |
| Maggioranza | Tra più candidati si tiene ciò che concorda sul risultato |
| LLM giudice | Costituzione o rubrica → eliminazione dei peggiori → confronti a coppie → top N |

Pipeline tipica con giudice:

```mermaid
flowchart TD
  K["Genera k candidati"] --> Cut["Giudice: scarta cattivi candidati"]
  Cut --> Pair["Confronti a coppie sui candidati mantenuti"]
  Pair --> Agree["Accordo: self-consistency / maggioranza"]
  Agree --> Top["Tieni top N"]
```

Il filtro seguente evita di tenere due volte lo stesso esempio: se due testi sono troppo simili, se ne tiene uno solo. Per misurare la similarità si trasformano i testi in vettori e si calcola la loro **cosine similarity**.

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(testi, normalize_embeddings=True)
sim = cosine_similarity(emb)

tenere = []
usati = np.zeros(len(testi), dtype=bool)
for i in range(len(testi)):
    if usati[i]:
        continue
    tenere.append(i)
    usati |= sim[i] >= 0.92   # soglia da calibrare sul dominio
```

Nell'esempio, se la similarità tra due testi supera 0,92, se ne tiene uno solo.

### Trasformare

È la fase più sottoutilizzata: spesso si hanno già dati utili, ma nel formato sbagliato.

| Trasformazione | A cosa serve |
|:---|:---|
| Distillazione | Da una CoT verbosa a una risposta concisa oppure, al contrario, da una risposta a una serie di passaggi |
| Normalizzazione | Stesso tono e stile in tutto il dataset |
| Augmentation | Parafrasi del prompt, traduzione, varianti passo passo |
| Curriculum | Bucket easy, medium e hard, allineati alla difficoltà moderata utile in RL |
| Reformat | Documentazione, wiki, ticket → coppie `{input, target}` per SFT |

Esempio di distillazione:

```text
Grezzo (verboso):
Step 1: la Terra ti attira… Step 2: tu attiri la Terra… Step 3: …

Trasformato:
La gravità è un'attrazione reciproca tra masse; la massa enorme della Terra la rende dominante.
```

### Assegnare punteggi

I modi per assegnare un punteggio sono tre e si completano a vicenda. Il primo è un giudice multi-asse che restituisce un JSON, accompagnato da una soglia, per esempio tenere solo gli esempi con `final_score > 0.7`:

```json
{
  "correctness": 0.9,
  "completeness": 0.8,
  "conciseness": 0.7,
  "style_fit": 0.6,
  "final_score": 0.75
}
```

Il secondo sono i crediti parziali euristici, come il conteggio dei passaggi, dei calcoli intermedi o di frasi come "perché" e "quindi". Sono utili come segnale debole, ma il modello impara facilmente ad aggirarli riempiendo le risposte di parole chiave, quindi non vanno usati da soli come reward in produzione. Il terzo sono i confronti a coppie, del tipo "quale è migliore?", che servono a costruire preferenze per il reward model o per DPO.

### Template engineering

Invece di correggere migliaia di esempi a mano, si lavora su diverse **varianti di template**. Il template si corregge quando l'error analysis mostra un pattern da sistemare.

Esempio per il supporto clienti con placeholder:

```text
Ciao [customer_name], capisco il problema con [product_name]:
[specific_issue]. Ho provveduto a [resolution_step].
```

Con liste di valori per ogni placeholder si ottengono combinazioni diverse senza riscrivere ogni messaggio. Versionare i template nei metadati del JSONL permette di sperimentarne diverse varianti senza ripartire ogni volta da capo.

Quando il modello è in produzione e gli utenti danno un feedback, i template si possono modificare per tenerne conto. Dal template adattato escono esempi nuovi, che si filtrano e si usano per riaddestrare il modello. Poi il ciclo riparte.

#### Il ciclo in produzione

```mermaid
flowchart LR
  Model["Modello in produzione"] --> Feedback["Feedback utenti"]
  Feedback --> Tpl["Template aggiornato"]
  Tpl --> Data["Dati sintetici filtrati"]
  Data --> Train["Nuovo training"]
  Train --> Model
```

### Strumenti

Per creare e controllare i dataset sintetici ci si può appoggiare a diversi strumenti. [vLLM](https://github.com/vllm-project/vllm){:target="_blank"} genera tante risposte in poco tempo. La libreria [`datasets`](https://huggingface.co/docs/datasets){:target="_blank"} di Hugging Face tiene insieme i dati e li mescola. [distilabel](https://github.com/argilla-io/distilabel){:target="_blank"} collega generazione, giudice e preferenze in una sola pipeline. [Argilla](https://github.com/argilla-io/argilla){:target="_blank"} serve quando una persona deve rivedere un campione e segnare cosa tenere.

Gli stessi controlli si fanno anche sul testo già generato. `sentence-transformers` e [`datasketch`](https://github.com/ekzhu/datasketch){:target="_blank"} trovano i duplicati, per significato e per parole. fastText riconosce la lingua, mentre Llama Guard e Detoxify segnalano tossicità e contenuti rischiosi. [TRL](https://huggingface.co/docs/trl){:target="_blank"} scrive i dati nei formati usati da fine-tuning, DPO e GRPO. Per variare il tono dei prompt, un dataset di profili come [Persona Hub](https://huggingface.co/datasets/proj-persona/PersonaHub){:target="_blank"} basta a non far uscire sempre la stessa voce.

Non serve usarli tutti. Un minimo che funziona comprende un generatore, come un'API o vLLM, qualche regola o un verifier, un giudice, `datasets` e una revisione umana a campione, per esempio con Argilla.

### Controlli finali e trappole

- **Leggere a campione**: anche 50–100 esempi letti da una persona esperta evitano disastri silenziosi.
- **Ablation**: confrontare un piccolo set curato con un grosso set sintetico filtrato. Se il curato vince, il filtro non basta ancora.
- **Omogeneizzazione**: troppa sintesi dallo stesso modello appiattisce stile e copertura. Conviene mescolare generatori, temperature, personaggi e seed reali.
- **Bias del generatore**: gli errori sistematici del modello che genera passano ai modelli addestrati sui suoi dati.
- **Self-preference**: se lo stesso modello genera e giudica, tende a preferire le proprie risposte. Quando possibile si usa un giudice diverso, oppure regole e verifier.

### Cosa portare a casa

I dati sintetici scalano solo se generazione, filtro, trasformazione e punteggio lavorano insieme. Si parte dall'error analysis e da seed reali, con un JSONL tracciabile e split puliti. Rejection sampling e filtri su lingua, codice, duplicati e correttezza decidono se 600k esempi sono una risorsa o un costo. Il lavoro si fa sui template e non sui singoli esempi. Versionarli fa parte del mestiere. Il risultato va sempre misurato contro un piccolo set curato e contro gli eval, perché la velocità di generazione non è qualità.

Nel [prossimo articolo](https://bigghis.github.io/posts/POST-TRAINING-CONSTITUTIONAL-AI/) vediamo come una costituzione può guidare il giudice e i template che generano i dati.
