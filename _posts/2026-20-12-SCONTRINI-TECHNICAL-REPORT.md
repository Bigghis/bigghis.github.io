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

Guardando le risposte di Qwen3 mi sono accorto che quasi ogni token generato è già presente nel testo OCR. Nome dell'articolo, prezzo e totale vengono copiati così come sono. Il modello impiega quindi decine di secondi a riscrivere un token alla volta qualcosa che ha già davanti. Il compito si può quindi riformulare. Invece di generare lo scontrino, basta indicare quale pezzo del testo è un nome di articolo, quale è un prezzo, quale è il totale e quale non serve. Questo approccio si chiama estrazione di informazioni per **classificazione di token** ed è lo stesso dei benchmark sugli scontrini come CORD e SROIE.

L'idea mi è venuta dal progetto open source [newmean-ai/pii](https://github.com/newmean-ai/pii), che riconosce i dati personali in un testo con un modello di pochi milioni di parametri. Il modello è addestrato su oltre un milione di testi sintetici le cui etichette nascono insieme al testo. Lo stesso schema, un modello piccolo che etichetta più una fabbrica di dati già etichettati, si adatta bene agli scontrini.

La lettura della foto resta sempre affidata a docTR, quindi in partenza usiamo sempre lo stesso metodo per estrarre il testo dallo scontrino.

```mermaid
flowchart TB
  subgraph read["1. Reading the photo"]
    direction LR
    photo["Receipt photo"] --> scan["Document scan<br/>and deskew"]
    scan --> ocr["docTR OCR<br/>pretrained, not retrained"]
  end
  subgraph tag["2. Token tagging"]
    direction LR
    tok["Tokenizer<br/>with newline token"] --> tagger["Tagger<br/>MiniLM encoder, ONNX"]
    tagger -->|"one label per token"| rules["Hand-written rules<br/>no learning"]
  end
  subgraph cat["3. Categories"]
    direction LR
    categorizer["Categorizer<br/>MiniLM encoder, ONNX"] --> memory["User corrections<br/>memory"]
  end
  read -->|"OCR text"| tag
  tag -->|"fields and items"| cat
  cat --> review["Review screen<br/>and local database"]
```

#### Encoder e decoder: due modi di usare un transformer

Qwen3 e il modello che lo sostituisce sono entrambi **transformer**, cioè reti costruite impilando layer di attenzione e di feed-forward. In ogni layer ciascun token aggiorna la propria rappresentazione guardando gli altri token del testo. La differenza tra i due sta in quali token può guardare e in cosa si fa con l'uscita.

Qwen3 è un **decoder**. Ogni token vede solo quelli che lo precedono e l'uscita dell'ultimo serve a prevedere il token successivo. Per produrre una risposta il modello ripete questo passo una volta per ogni token generato, aggiungendo ogni volta in coda quello appena scritto. Uno scontrino in griglia richiede centinaia di passi in sequenza, ciascuno dei quali attraversa tutti i layer del modello.

Un encoder, come BERT e i suoi derivati, legge invece l'intero testo in una volta e ogni token vede tutti gli altri, sia quelli prima sia quelli dopo. In uscita produce un vettore per ogni token, che lo descrive nel suo contesto. Per etichettare basta aggiungere sopra un layer lineare, la **testa di classificazione**, che trasforma ciascun vettore in una delle etichette possibili. Lo scontrino intero si etichetta così con un solo forward pass, cioè un solo passaggio attraverso la rete.

Come encoder ho scelto [mMiniLMv2-L6-H384](https://huggingface.co/nreimers/mMiniLMv2-L6-H384-distilled-from-XLMR-Large), una versione multilingue di MiniLM ottenuta per **distillazione** da XLM-R Large, addestrando cioè un modello piccolo a imitare uno più grande. Ha 6 layer e vettori di dimensione 384, per un totale di 107M di parametri. Circa 96M di questi sono la tabella del vocabolario, che associa a ciascuno dei 250.000 token di XLM-R il suo vettore di partenza e a ogni token costa solo una lettura in memoria. I layer del transformer, quelli che eseguono i calcoli, hanno circa 11M di parametri contro i circa 440M di Qwen3-0.6B escluso il vocabolario.

#### Il tagger: un'etichetta per ogni token

Il primo encoder, il **tagger**, l'ho sottoposto a full fine-tuning, aggiornando tutti i pesi, per assegnare un'etichetta a ogni token del testo OCR. I campi da riconoscere sono gli stessi della griglia di Scontrini 3, più lo sconto. Per ogni campo ci sono due etichette secondo lo schema **BIO**: `B-` marca il primo token di un valore, `I-` i token successivi, `O` tutto quello che non interessa. Con 15 campi si arriva a 31 etichette. La distinzione tra `B-` e `I-` serve a separare valori vicini, così due nomi di articolo su righe consecutive restano due articoli distinti.

Prendiamo come esempio le righe `BISCOTTI D'AVENA 5,71`, `2 X 1,50` e `TOTALE 8,71`. Il simbolo `▁` indica l'inizio di una parola nel tokenizer di XLM-R.

| Token | Etichetta |
|:---|:---|
| `▁B` `ISCO` `TTI` `▁D` `'` `AVE` `NA` | `B-ITEM_NAME`, poi `I-ITEM_NAME` |
| `▁5` `,` `71` | `B-ITEM_PRICE`, poi `I-ITEM_PRICE` |
| `▁2` | `B-ITEM_QTY` |
| `▁X` `▁1` `,` `50` | `O` |
| `▁TOT` `ALE` | `O` |
| `▁8` `,` `71` | `B-TOTAL`, poi `I-TOTAL` |

Due accorgimenti hanno reso il tagger adatto agli scontrini. Il tokenizer di XLM-R tratta l'a capo come uno spazio, ma su uno scontrino la riga è molto importante, perché nome e prezzo stanno sulla stessa riga e la quantità può trovarsi la riga dopo, per esempio. Ho quindi aggiunto al vocabolario un token speciale `<nl>` da inserire tra una riga e l'altra. L'encoder inoltre legge al massimo 512 token, perciò i pochi scontrini più lunghi si leggono in finestre che finiscono a fine riga e si sovrappongono in parte alla finestra precedente.

#### Dalle etichette allo scontrino

Un insieme di regole deterministiche ci permette di ricomporre lo scontrino dalle etichette che abbiamo generato.
Scorrendo il testo in ordine, ogni nome di articolo apre un nuovo articolo e il prezzo o lo sconto che segue gli assegna l'importo. Il segno dello sconto viene dall'etichetta e non dal testo, perché le casse lo stampano in modi diversi, come `2,99-` o senza segno. Una quantità va all'articolo sulla stessa riga, altrimenti a quello vicino per cui quantità per prezzo unitario dà il prezzo al centesimo. Le regole sono volutamente semplici perché vanno riscritte identiche nel codice dell'app.

Prima di addestrare il tagger ho fatto passare attraverso le regole le etichette esatte dei dati di training, controllando di riottenere lo scontrino atteso. Il test ha fatto emergere dei bug nelle regole deterministiche prima che potessero confondersi con gli errori del modello.

#### Da dove vengono le etichette

Per addestrare il tagger servono scontrini etichettati token per token, ma non ne esistono. Scriverne a mano migliaia non è fattibile, quindi ogni etichetta è prodotta in automatico.

Il primo passo è stato riusare i dataset di Scontrini 3. Per ogni scontrino cerco nel testo OCR ciascun valore della risposta attesa, in modo esatto per i campi di testata e approssimato per i nomi rovinati dall'OCR. Tengo lo scontrino solo se trovo tutti i valori, così un valore mancato non diventa mai un falso `O`. Addestrato solo su questi dati, il tagger trovava bene gli articoli ma ne inventava molti nelle intestazioni e nelle ricevute del POS stampate dopo il totale. Ho aggiunto allora copie degli stessi scontrini con intestazioni e code realistiche, cioè indirizzi, telefoni, codici del terminale e punti fedeltà, tutte etichettate `O`.

Una prova con XLM-R base, un encoder più grande da 278M di parametri, non ha migliorato oltre il rumore. Il limite non era la dimensione del modello ma la varietà dei layout. Per aumentarla ho scritto un generatore nello stile del progetto PII, che compone scontrini con i tag già inseriti nel testo. Un parser trasforma poi i tag in etichette. Il generatore combina a caso tipo di negozio, nomi di prodotto, intestazioni di colonna, numero di articoli, sconti e ricevute del POS. Ho così prodotto 100.000 scontrini in tempi brevissimi. A questi ho applicato un rumore simile a quello dell'OCR, con lettere scambiate, nomi spezzati su due righe e prezzi spostati sulla riga successiva, che conserva le etichette esatte.

Ho provato anche a disegnare gli scontrini generati come foto, con prospettiva, pieghe della carta, ombre e sfocatura, per poi farli leggere a docTR. Le foto ottenute erano però più pulite di quelle reali e non hanno portato miglioramenti. Gli errori rimasti sugli scontrini reali riguardavano soprattutto i confini, come un nome che si allarga fino a includere altro testo o una riga come `VENDITA *NS` trattata da articolo. Su questi casi ho aggiunto qualche migliaio di esempi mirati.

Il tagger finale è addestrato su circa 124.000 scontrini sintetici e un training completo richiede circa 8 minuti su una RTX 3090. Rispetto a Qwen3 legge un po' meno scontrini completamente corretti, perché aggiunge ancora qualche articolo di troppo quando l'OCR è disordinato. Trova però più articoli e più sconti e non inventa articoli sulle ricevute vuote. Non può nemmeno inventare un importo, perché ogni valore è un pezzo del testo OCR.

#### Il categorizer

Prima di addestrare un modello per le categorie ho provato una regola di due righe. Se nel testo compare una parola da ristorante, come `RISTOR`, `PIZZER` o `COPERTO`, tutti gli articoli sono ristorazione, altrimenti sono alimentari, salvo i sacchetti che vanno in altro. Questa regola indovina le categorie quanto Qwen3. Sugli scontrini reali infatti la categoria dipende soprattutto dal tipo di documento, ristorante o negozio. Gli errori che restano riguardano gli articoli non alimentari del supermercato, stampati con nomi abbreviati come `FINISH LAVAST.`. Al categorizer servono quindi due capacità: riconoscere il tipo di scontrino dal testo intero e conoscere le abbreviazioni delle casse.

Anche il categorizer è un encoder e parte dai pesi del tagger, che conosce già il testo degli scontrini. La tabella del vocabolario resta congelata e condivisa con il tagger, mentre i layer del transformer vengono di nuovo sottoposti a fine-tuning. Il categorizer legge le stesse finestre di token del tagger e per ogni articolo trovato calcola due medie. La media dei vettori dei token del nome descrive l'articolo, la media dei vettori dell'intera finestra descrive il tipo di scontrino, cioè lo stesso segnale sfruttato dalla regola. Le due medie affiancate passano per un layer lineare con 11 uscite, una per categoria. Gli sconti prendono la categoria dell'articolo sopra di loro.

Per i dati di training non ho usato un altro LLM. Ho costruito un lessico di circa 35.000 nomi di articoli, ciascuno con la sua categoria e i tipi di negozio in cui vale, partendo da cataloghi di prodotti e dall'assortimento di un supermercato con i reparti mappati a mano sulle 11 categorie. Uno script imita le abbreviazioni delle casse, per cui `DENTIFRICIO` diventa `DENT.` con la marca davanti e il formato in fondo, come `500G` o `X6`. Alcuni nomi cambiano categoria con il negozio: acqua, birra e caffè sono bevande al supermercato e ristorazione al bar. Con il lessico ho riempito gli scontrini del generatore del tagger. In un terzo di questi il nome dell'esercente non rivela il tipo di negozio, così il modello deve dedurlo dal resto del testo. Gli articoli di training sono quelli trovati dal tagger e non quelli delle etichette esatte, perché nell'app il categorizer riceve nomi a volte troncati o allargati.

Sugli scontrini di valutazione il categorizer raggiunge Qwen3 e riconosce gran parte degli articoli non alimentari che la regola sbagliava. Su un lotto di scontrini reali nuovi però scende parecchio, pur restando sopra la regola. Pizzerie, un agriturismo e il ristorante di un negozio di mobili non contengono nessuna parola da ristorante. Il lessico sintetico, inoltre, non si è trasferito a negozi mai visti. Per questo nell'app il categorizer è affiancato da una memoria delle correzioni. Quando l'utente cambia la categoria di un articolo, l'app ricorda la coppia esercente e nome dell'articolo e la applica agli scontrini successivi.

#### Dal training all'app

Tagger e categorizer sono esportati in ONNX e girano con ONNX Runtime. La tabella del vocabolario, la parte più pesante, è identica nei due modelli e viene salvata una sola volta, quantizzata a 8 bit. I due corpi restano invece in fp32. La quantizzazione int8 standard su tutte le moltiplicazioni di matrici rompeva il tagger, che perdeva più di metà degli scontrini corretti. La causa erano le proiezioni di uscita dei feed-forward, che dopo l'attivazione GELU ricevono i valori più estremi. Tenendo quelle in fp32 il tagger torna quasi al livello originale, ma il guadagno di velocità è piccolo e ho lasciato fp32 come default.

Tokenizer, finestre, decodifica delle etichette, regole di ricostruzione e medie del categorizer sono riscritti nel codice dell'app. Un test di parità contro la versione Python dà etichette, scontrini e categorie identiche, quindi le misure fatte sul PC valgono anche sul telefono. Sul Pixel 8 uno scontrino medio richiede circa 300 millisecondi dopo l'OCR, circa cento volte meno di Scontrini 3.


