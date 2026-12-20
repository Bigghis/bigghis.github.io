---
title: "On-device receipt cataloguing: from a fine-tuned LLM to a token-tagging encoder"
description: "Technical report on Scontrini 3 and Scontrini 4, two pipelines that turn a photo of a receipt into structured data directly on the phone."
date: 2026-12-20 16:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Fine-tuning, LoRA, Qwen3, Token Classification, Encoder, OCR, On-device, ONNX, llama.cpp, Synthetic Data]
comments: false
protected: false
mermaid: true
math: false
---

Ho creato un'app per smartphone che cataloga gli scontrini dopo averli fotografati e funziona in modalità offline, senza scambiare dati con l'esterno, ed è anche estremamente veloce :) nella sua versione finale.

Lo scopo dell'app è di estrarre dati dagli scontrini come esercente, data, ora, importi e voci di spesa. Le voci di spesa sono poi catalogate in varie categorie di spesa. 

Una volta estratti questi dati è semplice poi creare delle statistiche e mostrare grafici nell'app.  

Tutti gli aspetti che riguardano la lettura della foto, l'individuazione e catalogazione dei dati sono stati trattati usando reti neurali.

Avendo come vincolo principale di non usare modelli in cloud, e potendo sfruttare solo la potenza relativamente ridotta di uno smartphone per le elaborazioni, si è da subito rivelato fondamentale usare modelli piccoli, ben addestrati e soprattutto veloci, perché elaborazioni che durano troppo tempo consumano batteria e... anche la pazienza dell'utente.  

Per estrarre il testo dalle foto ho usato un modello OCR basato su reti neurali open source **docTR**.
Ho poi provveduto a prendere questo testo estratto e passarlo attraverso modelli di reti neurali open weights che ho post-trainato su dataset di scontrini presi da Hugging Face e su dataset sintetici creati in autonomia a partire da esempi reali. Gli scontrini reali, invece, li ho tenuti da parte e usati solo per la valutazione.

i modelli sono stati addestrati sul mio pc, in locale, sfruttando le due NVIDIA RTX 3090 (24GB ciascuna) che ho a disposizione, facendole anche lavorare in parallelo su training separati per velocizzare i tempi di addestramento durante i vari esperimenti.
Come Dispositivo target ho usato un Google Pixel 8 (Tensor G3, 8 GB di RAM, Android 16).

### Architettura (versione generativa)

Ho creato due versioni di pipeline di modelli:

- **Scontrini 3 (generativo).** Il testo OCR va a **Qwen3-0.6B**. Lo ho sottoposto a fine-tuning con LoRA, quantizzato in GGUF ed eseguito con llama.cpp sullo smartphone. Il modello *scrive* la risposta token per token, come griglia compatta separata da tab. Sul Pixel 8 uno scontrino medio richiede **circa 30 secondi**.

- **Scontrini 4 (discriminativo).** Il testo OCR va a un **encoder multilingue MiniLM da 107M di parametri** che *etichetta* ogni pezzo di testo: nome articolo, prezzo, sconto, totale e così via. Un insieme di regole deterministiche ricostruisce lo scontrino dalle etichette. Una seconda testa di encoder, piccola, che condivide la stessa tabella del vocabolario, assegna la categoria di ogni articolo. Entrambi girano come modelli ONNX. Sul Pixel 8 uno scontrino medio richiede **circa 300 millisecondi**.  

Per documentare il lavoro che ho fatto seguendo una sorta di timeline, inizierò a spiegare da dove sono partito, dalla prima versione architetturale e come poi ho iniziato a fare fine tuning su di essa effettuando poi varie iterazioni di evaluation, correzioni, e nuovi esperimenti di training. 

All'inizio sono partito da una classica architettura (generativa) che prevede l'utilizzo di **docTR** per estrarre il testo dallo scontrino, che poi viene letto da Qwen3 0.6B addestrato a leggere dati di scontrini, per produrre dati in JSON e catalogare voci di spesa.

```mermaid
flowchart TB
  subgraph read["1. Reading the photo"]
    direction LR
    photo["Receipt photo"] --> scan["Document scan<br/>and deskew"]
    scan --> ocr["docTR OCR<br/>pretrained, not retrained"]
  end
  subgraph extract["2. Generative extraction"]
    direction LR
    prompt["Prompt<br/>instructions + categories<br/>+ OCR text"] --> llm["Qwen3-0.6B + LoRA<br/>GGUF, llama.cpp on CPU"]
    llm -->|"token by token"| json["JSON<br/>fields, items, categories"]
  end
  read -->|"OCR text"| extract
  extract --> review["Review screen<br/>and local database"]
```

### Dataset per il fine-tuning

All'inizio, come base di partenza, ho usato [synthetic-receipts-ocr](https://huggingface.co/datasets/albertobarnabo/synthetic-receipts-ocr), un dataset pubblico di scontrini sintetici in più lingue disponibile su Hugging Face. Ne ho tenuto solo la parte italiana, circa 4.800 scontrini, ognuno con la sua immagine e l'annotazione dei campi da estrarre. Per evitare che il modello si abitui a un solo formato, ho aggiunto con uno script alcune variazioni di layout che negli scontrini veri si incontrano spesso: articoli acquistati più volte stampati su righe separate, a volte lontane tra loro, righe di subtotale, colonna dell'IVA e sconti.  

Accanto a questi ho usato **CORD**, un dataset pubblico disponibile su Hugging Face con circa 1.000 scontrini indonesiani reali già annotati. Può sembrare strano addestrare su scontrini indonesiani un modello che deve leggere scontrini italiani, ma un layout diverso fa da contrappeso e aiuta il modello a generalizzare. Me ne sono accorto in un esperimento in cui ho provato a toglierlo: l'accuratezza sugli scontrini reali è crollata e il modello ha iniziato ad attaccare l'aliquota IVA ai nomi degli articoli.  

#### Com'è fatto un esempio di training

Un esempio di training parte sempre dal testo generato dall'OCR e produce in output lo scontrino in forma strutturata.

![Testo OCR di uno scontrino Conad nella schermata di revisione dell'app](/assets/images/scontrini/testo-ocr-conad.png){: width="360"}
_Un esempio di testo letto da docTR a partire da una foto di uno scontrino_

Questo testo, inserito nel prompt, diventa l'input. Qui le istruzioni sono accorciate, nel dataset sono una trentina di righe.

```text
Paese: IT
Estrai i campi dello scontrino. Rispondi SOLO con un JSON valido con queste chiavi:
- merchant: nome dell'esercente.
- tax_id: partita IVA, solo se è stampata (riga "P.IVA"); altrimenti null.
- lines: lista delle voci, ognuna {name, qty, price, category}
  - category: una sola tra alimentari, bevande, ristorazione, cura persona, casa,
    abbigliamento, elettronica, salute, animali, trasporti, altro.
    altro: sacchetti, shopper e il resto.
- total: importo della riga TOTALE, così com'è; null se la riga non c'è, senza calcolarlo.
...
Copia numeri e nomi come compaiono nel testo OCR.

--- SCONTRINO (OCR) ---
CONAD
SPESA FACILE
PAGEMA SUPERMERCATI SNC DI
PASQUINELLI P
P.Vendita: Via Beniamino Gigli 19-21
Fabriano AN
P.Iva: 02921290421
Tel. 0732-63581
Tel. 0732-63581
DOCUMENTO COMMERCIALE
di vendita 0 prestazione
DESCRIZIONE PREZZO(E) IVA
NUII 3 STECCHI BURRO 3,99 C
POLPA IN ARROSTO VIT 7.16 C
CONAD SPORTINE GRAND 0.12 D
TON SUP NAT G56X3+1 3.99 C
--- FINE ---
```

L'output è il JSON che il modello deve generare, indentato per leggibilità.

```json
{
  "merchant": "CONAD",
  "tax_id": "P.Iva: 02921290421",
  "date": null,
  "time": null,
  "currency": "EUR",
  "lines": [
    {"name": "NUII 3 STECCHI BURRO", "qty": "1", "price": "3,99", "category": "alimentari"},
    {"name": "POLPA IN ARROSTO VIT", "qty": "1", "price": "7.16", "category": "alimentari"},
    {"name": "CONAD SPORTINE GRAND", "qty": "1", "price": "0.12", "category": "altro"},
    {"name": "TON SUP NAT G56X3+1", "qty": "1", "price": "3.99", "category": "alimentari"}
  ],
  "subtotal": null,
  "tax": null,
  "total": null,
  "payment": null,
  "cash": null,
  "change": null
}
```

### Valutazione e iterazioni

Per decidere se un modello è migliore del precedente uso un insieme di scontrini reali annotati a mano, che non entrano mai nel training. La metrica da usare per la valutazione è lo **scontrino corretto**: tutti gli articoli giusti per nome, quantità e prezzo, più il totale giusto. È una misura severa, ma è quella che conta nell'uso reale, perché uno scontrino con un solo articolo sbagliato va comunque corretto a mano. Accanto a questa misuro quanti articoli ricevono la categoria giusta.

#### 1. Primo fine-tuning

Senza addestramento Qwen3-0.6B sbaglia quasi tutti gli scontrini, quindi il fine-tuning è necessario. Al mix descritto sopra ho aggiunto tre dataset generati con script miei: scontrini nel formato del documento commerciale previsto dall'Agenzia delle Entrate, scontrini di vari tipi di negozio con la categoria di ogni articolo e ricevute del POS senza articoli. Il primo fine-tuning con LoRA, con output in JSON, porta il modello a leggere correttamente più della metà degli scontrini, mi è sembrato un buon riferimento da usare per migliorie future.

#### 2. Errori trovati e correzioni sui dati

Leggendo gli errori uno per uno sono emersi tre problemi. Il modello perdeva molti sconti. Inventava articoli su scontrini che non ne hanno, come le ricevute del POS. Sbagliava spesso categorie come bevande, casa e animali.

Per ogni problema ho aggiunto ai dati esempi mirati: più sconti, più scontrini vuoti, rumore simile a quello dell'OCR, cataloghi di prodotti per le categorie. Sui dati sintetici il problema migliorava, ma sugli scontrini reali il modello peggiorava, perdendo scontrini corretti o categorie. Per questo non ho adottato nessuna di queste correzioni. Migliorare sui dati sintetici non garantisce di migliorare su quelli reali.

#### 3. Distinguere i miglioramenti dal rumore

Riaddestrando lo stesso modello con seed diversi, i risultati cambiano da soli di qualche scontrino e di parecchi articoli di categoria. Da qui in poi ho considerato rumore ogni differenza di questa grandezza. Diversi miglioramenti che su un solo training sembravano buoni si sono rivelati casuali.

#### 4. Reinforcement learning

Per le categorie ho valutato anche **GRPO**, che avevo descritto [in un articolo precedente](https://bigghis.github.io/posts/POST-TRAINING-PPO-GRPO/). Sugli scontrini reali un margine di miglioramento c'era. Sui dati sintetici, gli unici utilizzabili per il training, il modello però sbagliava già pochissimo, quindi non aveva niente da imparare. Un tentativo fatto comunque ha peggiorato le categorie, così ho scartato il RL.

#### 5. Da JSON a griglia, per la velocità

Sul telefono il tempo di risposta dipende dal numero di token da generare. Nel JSON ogni articolo ripete chiavi, virgolette e parentesi. Ho riscritto gli stessi dati come griglia separata da tab, che accorcia la risposta in modo sensibile senza perdere accuratezza oltre il rumore.

La griglia ha una posizione fissa per ogni campo. La prima riga contiene esercente, partita IVA, data, ora e valuta. Segue una riga per ogni articolo con nome, quantità, prezzo e categoria. L'ultima riga contiene subtotale, IVA, totale, metodo di pagamento, contanti versati e resto. Un campo che manca resta una cella vuota. Per lo scontrino Conad dell'esempio precedente il modello genera questa risposta, dove `⇥` indica il carattere di tabulazione.

```text
CONAD⇥P.Iva: 02921290421⇥⇥⇥EUR
NUII 3 STECCHI BURRO⇥1⇥3,99⇥alimentari
POLPA IN ARROSTO VIT⇥1⇥7.16⇥alimentari
CONAD SPORTINE GRAND⇥1⇥0.12⇥altro
TON SUP NAT G56X3+1⇥1⇥3.99⇥alimentari
⇥⇥⇥⇥⇥
```

Data e ora mancano, quindi nella prima riga restano due celle vuote tra la partita IVA e la valuta. L'ultima riga è fatta solo di tabulazioni, perché nel testo letto dall'OCR non c'è nessuno dei sei campi finali. Rispetto al JSON spariscono i nomi delle chiavi, le virgolette e le parentesi, che il modello dovrebbe generare un token alla volta.

#### 6. Nomi abbreviati delle casse

Gli articoli di casa, cura della persona e animali restavano deboli, perché le casse stampano nomi abbreviati come `FINISH LAVAST.` che il modello non riconosceva. Ho creato un nuovo dataset con molti nomi di questo tipo presi da cataloghi di supermercati. Per l'addestramento ho usato anche esattamente il prompt dell'app. Il risultato complessivo è peggiorato e il nuovo errore più frequente sono diventati i piatti da ristorante scambiati per alimentari o bevande. Alcuni piccoli round di correzione mirata non hanno cambiato le cose oltre il rumore.

### Quantizzazione e velocità

Il modello addestrato e quantizzato a 6 bit, anche a 4 bit, gira sul telefono e funziona decentemente, anche quello a 4 bit. Scendere invece a 2 bit produce risultati sconfortanti e output malformattati, sia nelle versioni JSON che quelle tabulari. 
Tuttavia generare la risposta token per token richiede circa 40 secondi per uno scontrino di medie dimensioni che è troppo per un utilizzo reale, bisogna decisamente trovare alternative valide!

### Architettura (versione discriminativa)



