---
title: "Un'app che cataloga gli scontrini con reti neurali sullo smartphone, addestrate su dati sintetici"
description: "Report tecnico su due pipeline che trasformano la foto di uno scontrino in dati strutturati direttamente sul telefono."
date: 2026-12-20 16:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Fine-tuning, LoRA, Qwen3, Token Classification, Encoder, OCR, On-device, ONNX, llama.cpp, Synthetic Data]
comments: false
protected: false
mermaid: true
math: false
---

_Questo articolo è disponibile anche in [inglese](https://bigghis.github.io/posts/RECEIPTS-TECHNICAL-REPORT/)._

Ho creato un'app per smartphone che cataloga gli scontrini a partire dalle loro foto. Funziona offline, senza scambiare dati con l'esterno :). Nella versione finale elabora uno scontrino in poco più di due secondi.

![Scontrini app](/assets/images/scontrini/intro.jpg){: width="360"}


Lo scopo dell'app è estrarre dagli scontrini dati come esercente, data, ora, importi e voci di spesa, assegnando poi ogni voce a una categoria.

Con questi dati è semplice costruire statistiche e grafici.

![Scontrini app stats](/assets/images/scontrini/intro-charts.jpg){: width="360"}

La lettura della foto, l'individuazione dei dati e la loro catalogazione sono affidate a reti neurali, affiancate da poche regole scritte a mano.

Avendo come vincolo principale di non usare modelli in cloud e potendo sfruttare solo la potenza relativamente ridotta di uno smartphone, è stato necessario fin da subito usare modelli piccoli, ben addestrati e soprattutto veloci, perché le elaborazioni troppo lunghe consumano batteria e anche la pazienza dell'utente 😅

Per estrarre il testo dalle foto ho usato [**docTR**](https://github.com/mindee/doctr){:target="_blank"}, una libreria OCR open source con due reti: `db_mobilenet_v3_large` trova le zone di testo e `crnn_vgg16_bn` ne legge i caratteri. Le ho usate già addestrate ed esportate in ONNX. Sullo smartphone leggono uno scontrino in meno di 2 secondi.

Il testo estratto passa poi a modelli open weights che ho sottoposto a post-training su dataset di scontrini presi da Hugging Face e su dataset sintetici generati a partire da esempi reali. Gli scontrini reali, invece, li ho tenuti da parte e usati solo per la valutazione.

I modelli sono stati addestrati sul mio PC, in locale, sfruttando le due NVIDIA RTX 3090 (24 GB ciascuna) che ho a disposizione, facendole anche lavorare in parallelo su training separati per accelerare gli esperimenti.
Come dispositivo target ho usato un Google Pixel 8 (Tensor G3, 8 GB di RAM, Android 16).

### Due versioni della pipeline

Ho creato due versioni di pipeline di modelli:

- **Versione generativa.** Il testo OCR va a **Qwen3-0.6B**. L'ho sottoposto a fine-tuning con LoRA, quantizzato in GGUF ed eseguito con llama.cpp sullo smartphone. Il modello *scrive* la risposta token per token, come griglia compatta separata da tab. Sul Pixel 8 uno scontrino medio richiede circa 40 secondi.

- **Versione discriminativa.** Il testo OCR va a un **encoder** multilingue MiniLM da 107M di parametri che *etichetta* ogni pezzo di testo: nome articolo, prezzo, sconto, totale e così via. Un insieme di regole deterministiche ricostruisce lo scontrino dalle etichette. Un secondo encoder, che condivide con il primo l'embedding table', assegna la categoria di ogni articolo. Entrambi girano come modelli ONNX. Sul Pixel 8 uno scontrino medio richiede circa 300 ms dopo l'OCR, poco più di 2 secondi in tutto.

Il racconto segue l'ordine cronologico del lavoro, partendo dalla prima architettura e dalle iterazioni di valutazione e fine-tuning che l'hanno seguita.

### Architettura (versione generativa)

Sono partito da un'architettura generativa classica, in cui docTR estrae il testo dallo scontrino e Qwen3-0.6B, addestrato sugli scontrini, lo trasforma in un JSON con i campi e le voci di spesa già catalogate.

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

Come base di partenza, ho usato [synthetic-receipts-ocr](https://huggingface.co/datasets/albertobarnabo/synthetic-receipts-ocr){:target="_blank"}, un dataset pubblico di scontrini sintetici in più lingue disponibile su Hugging Face. Ne ho tenuto solo la parte italiana, circa 4.800 scontrini, ognuno con la sua immagine e l'annotazione dei campi da estrarre. Per evitare che il modello si abitui a un solo formato, ho aggiunto con uno script alcune variazioni di layout che negli scontrini veri si incontrano spesso: articoli acquistati più volte stampati su righe separate, a volte lontane tra loro, righe di subtotale, colonna dell'IVA e sconti.  

Accanto a questi ho usato [**CORD**](https://huggingface.co/datasets/naver-clova-ix/cord-v2){:target="_blank"}, un dataset pubblico disponibile su Hugging Face con circa 1.000 scontrini indonesiani reali già annotati. Può sembrare strano addestrare su scontrini indonesiani un modello che deve leggere scontrini italiani, ma un layout diverso fa da contrappeso e aiuta il modello a generalizzare. Me ne sono accorto in un esperimento in cui ho provato a toglierlo: l'accuratezza sugli scontrini reali è crollata e il modello ha iniziato ad attaccare l'aliquota IVA ai nomi degli articoli.  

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
- date, time: data e ora come stampate.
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
15/03/24 18:42
--- FINE ---
```

L'output è il JSON che il modello deve generare, indentato per leggibilità.

```json
{
  "merchant": "CONAD",
  "tax_id": "P.Iva: 02921290421",
  "date": "15/03/24",
  "time": "18:42",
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

Per decidere se un modello è migliore del precedente uso un insieme di scontrini reali annotati a mano, che non entrano mai nel training. La metrica principale è lo **scontrino corretto**: tutti gli articoli giusti per nome, quantità e prezzo, più il totale giusto. È una misura severa, ma è quella che conta nell'uso reale, perché uno scontrino con un solo articolo sbagliato va comunque corretto a mano. Accanto a questa misuro quanti articoli ricevono la categoria giusta.

#### Primo fine-tuning

Senza addestramento Qwen3-0.6B sbaglia quasi tutti gli scontrini, quindi il fine-tuning è indispensabile. Al mix descritto sopra ho aggiunto tre dataset generati con script miei: scontrini nel formato del documento commerciale previsto dall'Agenzia delle Entrate, scontrini di vari tipi di negozio con la categoria di ogni articolo e ricevute del POS senza articoli. Per scegliere la configurazione ho confrontato la loss su scontrini sintetici esclusi dal training, prima di guardare quelli reali. LoRA con rank 16 e learning rate 4e-4 ha battuto LoRA con rank 64 allo stesso learning rate e il full fine-tuning a 2e-5, ed è diventata la ricetta dei training successivi, con 3 epoche e decadimento a coseno. Come optimizer ho lasciato quello predefinito di Hugging Face Transformers, AdamW senza weight decay, senza cercare alternative. Il primo fine-tuning con LoRA, con output in JSON, porta il modello a leggere correttamente più della metà degli scontrini. Da qui in poi è il riferimento con cui confronto le versioni successive.

#### Errori trovati e correzioni sui dati

Leggendo gli errori uno per uno sono emersi tre problemi. Il modello perdeva molti sconti. Inventava articoli su scontrini che non ne hanno, come le ricevute del POS. Sbagliava spesso categorie come bevande, casa e animali.

Per ogni problema ho aggiunto ai dati esempi mirati: più sconti, più scontrini vuoti, rumore simile a quello dell'OCR, cataloghi di prodotti per le categorie. Sui dati sintetici il problema migliorava, ma sugli scontrini reali il modello peggiorava, perdendo scontrini corretti o categorie. Per questo non ho adottato nessuna di queste correzioni. Migliorare sui dati sintetici non garantisce di migliorare su quelli reali.

#### Distinguere i miglioramenti dal rumore

Riaddestrando lo stesso modello con seed diversi, i risultati cambiano da soli di qualche scontrino e di parecchi articoli di categoria. Da qui in poi ho considerato rumore ogni differenza di questa grandezza. Diversi miglioramenti che su un solo training sembravano buoni si sono rivelati casuali.

#### Reinforcement learning

Per le categorie ho valutato anche **GRPO**, che avevo descritto [in un articolo precedente](https://bigghis.github.io/posts/POST-TRAINING-PPO-GRPO/). Sugli scontrini reali un margine di miglioramento c'era. Sui dati sintetici, gli unici utilizzabili per il training, il modello però sbagliava già pochissimo, quindi non aveva niente da imparare. Un tentativo fatto comunque ha peggiorato le categorie, così ho scartato il RL.

#### Griglia alternativa al JSON

Sul telefono il tempo di risposta dipende dal numero di token da generare. Nel JSON ogni articolo ripete chiavi, virgolette e parentesi. Ho riscritto gli stessi dati come griglia separata da tab, che accorcia la risposta in modo sensibile senza perdere accuratezza oltre il rumore.

La griglia ha una posizione fissa per ogni campo. La prima riga contiene esercente, partita IVA, data, ora e valuta. Segue una riga per ogni articolo con nome, quantità, prezzo e categoria. L'ultima riga contiene subtotale, IVA, totale, metodo di pagamento, contanti versati e resto. Un campo che manca resta una cella vuota. Per lo scontrino Conad dell'esempio precedente il modello genera questa risposta, dove `⇥` indica il carattere di tabulazione.

```text
CONAD⇥P.Iva: 02921290421⇥15/03/24⇥18:42⇥EUR
NUII 3 STECCHI BURRO⇥1⇥3,99⇥alimentari
POLPA IN ARROSTO VIT⇥1⇥7.16⇥alimentari
CONAD SPORTINE GRAND⇥1⇥0.12⇥altro
TON SUP NAT G56X3+1⇥1⇥3.99⇥alimentari
⇥⇥⇥⇥⇥
```

L'ultima riga è fatta solo di tabulazioni, perché nel testo letto dall'OCR non c'è nessuno dei sei campi finali. Rispetto al JSON spariscono i nomi delle chiavi, le virgolette e le parentesi, che il modello dovrebbe generare un token alla volta. Sul telefono la generazione si accorcia così di qualche secondo.

#### Nomi abbreviati delle voci di spesa

Gli articoli di casa, cura della persona e animali restavano deboli, perché le casse stampano nomi abbreviati come `FINISH LAVAST.` che il modello non riconosceva. Ho creato un nuovo dataset con molti nomi di questo tipo presi da cataloghi di supermercati. Per l'addestramento ho usato anche lo stesso prompt dell'app. Su questi dati ho ripetuto dal modello base la scelta del learning rate, provando 1e-4, 2e-4, 4e-4 e 8e-4, con una loss di 0,0360, 0,0315, 0,0309 e 0,0307. Ho tenuto 8e-4, anche se oltre 2e-4 le differenze sono minime. Il risultato complessivo è peggiorato e l'errore più frequente è diventato un altro, cioè i piatti da ristorante scambiati per alimentari o bevande. Alcuni piccoli round di correzione mirata, ripartendo dal modello già addestrato con learning rate 5e-5 per una sola epoca, non hanno cambiato le cose oltre il rumore.

### Quantizzazione e velocità

Quantizzato a 6 bit e anche a 4 bit, il modello gira sul telefono con un'accuratezza accettabile. A 2 bit invece i risultati crollano e l'output è spesso malformato, sia in JSON sia in griglia.
Generare la risposta token per token richiede però circa 40 secondi per uno scontrino di medie dimensioni, un tempo troppo lungo per l'uso reale. Per questo serve assolutamente un approccio diverso.

### Architettura (versione discriminativa)

Guardando le risposte di Qwen3 mi sono accorto che quasi ogni token generato è già presente nel testo OCR. Nome dell'articolo, prezzo e totale vengono letteralmente copiati così come sono. Il modello impiega quindi decine di secondi a riscrivere un token alla volta per copiare del testo che ha già davanti e metterlo in un JSON. Il compito si può allora riformulare. Invece di generare lo scontrino, basta indicare quale pezzo del testo è un nome di articolo, quale è un prezzo, quale è il totale e quale non serve. Questo approccio si chiama estrazione di informazioni per **classificazione di token**.

L'idea mi è venuta dal progetto open source [newmean-ai/pii](https://github.com/newmean-ai/pii){:target="_blank"}, che riconosce i dati personali in un testo con un modello di pochi milioni di parametri. Il modello è addestrato su oltre un milione di testi sintetici le cui etichette nascono insieme al testo. Lo stesso schema, un modello piccolo che etichetta più una fabbrica di dati già etichettati, può essere adattato anche agli scontrini.

La lettura della foto resta affidata a docTR, come nella versione generativa.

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

Qwen3 e il modello che lo sostituisce sono entrambi **transformer**, reti fatte di layer in cui ogni token aggiorna la propria rappresentazione guardando gli altri token del testo. Cambia quali token può guardare e come si usa l'uscita.

Qwen3 è un **decoder**: ogni token vede solo quelli precedenti e la rete produce la risposta un token alla volta. Uno scontrino in griglia richiede quindi centinaia di passaggi in sequenza attraverso tutto il modello.

Un encoder, come BERT, legge invece il testo intero in una volta e ogni token vede sia quelli prima sia quelli dopo. Per ogni token produce un vettore che una **testa di classificazione**, cioè un layer lineare, trasforma in un'etichetta. Lo scontrino si etichetta così con un solo passaggio attraverso la rete.

Come encoder ho scelto [mMiniLMv2-L6-H384](https://huggingface.co/nreimers/mMiniLMv2-L6-H384-distilled-from-XLMR-Large){:target="_blank"}, una versione multilingue di MiniLM ottenuta per **distillazione** da XLM-R Large, cioè addestrata a imitare un modello più grande. Ha 6 layer e vettori di dimensione 384, per 107M di parametri in tutto. L'**embedding table**, cioè la tabella che rappresenta i 250.000 token possibili in formato vettoriale, occupa circa 96M di parametri, quasi tutto il modello. Per ogni token però basta leggerne una riga, senza effettuare calcoli. I calcoli avvengono nei layer del transformer, che hanno solo circa 11M di parametri contro i circa 440M di Qwen3-0.6B, embedding table esclusa.

#### Un'etichetta per ogni token

Il primo encoder, il **tagger**, l'ho sottoposto a full fine-tuning, aggiornando tutti i pesi, per assegnare un'etichetta a ogni token del testo OCR. I campi da riconoscere sono gli stessi della griglia usata nella versione generativa tranne la categoria, che passa al categorizer, più lo sconto. Per ogni campo ci sono due etichette secondo lo schema **BIO**: `B-` marca il primo token di un valore, `I-` i token successivi, `O` tutto quello che non interessa. Con 15 campi si arriva a 31 etichette. La distinzione tra `B-` e `I-` serve a separare valori vicini, così due nomi di articolo su righe consecutive restano due articoli distinti.

Come esempio prendo le righe `BISCOTTI D'AVENA 3,00`, `2 X 1,50` e `TOTALE 3,00`. Il simbolo `▁` indica l'inizio di una parola nel tokenizer di XLM-R.

| Token | Etichetta |
|:---|:---|
| `▁B` `ISCO` `TTI` `▁D` `'` `AVE` `NA` | `B-ITEM_NAME`, poi `I-ITEM_NAME` |
| `▁3` `,` `00` | `B-ITEM_PRICE`, poi `I-ITEM_PRICE` |
| `▁2` | `B-ITEM_QTY` |
| `▁X` `▁1` `,` `50` | `O` |
| `▁TOT` `ALE` | `O` |
| `▁3` `,` `00` | `B-TOTAL`, poi `I-TOTAL` |

Per adattare il tagger agli scontrini sono serviti due accorgimenti. Il tokenizer di XLM-R tratta l'a capo come uno spazio, ma su uno scontrino le righe sono molto importanti, perché nome e prezzo di un articolo stanno di solito sulla stessa riga. Per questo ho aggiunto al vocabolario un token `<nl>` che segna il passaggio da una riga all'altra. L'encoder legge inoltre al massimo 512 token, quindi i pochi scontrini più lunghi vengono divisi in finestre parzialmente sovrapposte, che si chiudono sempre a fine riga.

#### Dalle etichette allo scontrino

Un insieme di regole deterministiche ricompone lo scontrino a partire dalle etichette.
Scorrendo il testo in ordine, ogni nome di articolo apre un nuovo articolo e il prezzo o lo sconto che segue gli assegna l'importo. Il segno dello sconto viene dall'etichetta e non dal testo, perché le casse lo stampano in modi diversi, come `2,99-` o senza segno. Una quantità va all'articolo sulla stessa riga, altrimenti a quello vicino per cui quantità per prezzo unitario dà il prezzo al centesimo. Le regole sono volutamente semplici perché vanno riscritte identiche nel codice dell'app.

Prima di addestrare il tagger ho fatto passare attraverso le regole le etichette esatte dei dati di training, controllando di riottenere lo scontrino atteso. Il test ha fatto emergere dei bug nelle regole deterministiche ancora prima che potessero confondersi con gli errori del modello.

#### Da dove vengono le etichette

Scontrini etichettati token per token non esistono e scriverne a mano migliaia non è fattibile, quindi tutte le etichette sono prodotte in automatico.

Ho iniziato dai dataset della versione generativa, cercando nel testo OCR i valori della risposta attesa e tenendo solo gli scontrini in cui li trovavo tutti. Il tagger addestrato così inventava però articoli nelle intestazioni e nelle ricevute del POS, quindi ho aggiunto copie degli scontrini con intestazioni e code realistiche etichettate `O`.

Un encoder più grande, XLM-R base da 278M di parametri, non ha migliorato i risultati, perché il limite era la varietà dei layout. Per aumentarla ho scritto un generatore, sullo stile del progetto PII, che compone scontrini con i tag già inseriti nel testo. Ne ho prodotti 100.000, a cui ho aggiunto un rumore simile a quello dell'OCR. Trasformarli in foto da far leggere a docTR non ha aiutato, perché le foto risultavano più pulite di quelle vere. Gli ultimi errori, come una riga `VENDITA *NS` scambiata per un articolo, li ho corretti con qualche migliaio di esempi mirati.

Il tagger finale è addestrato su circa 124.000 scontrini sintetici in circa 8 minuti su una RTX 3090. Rispetto a Qwen3 ottiene un po' meno scontrini completamente corretti, perché con un OCR disordinato aggiunge qualche articolo di troppo. In compenso trova più articoli e più sconti, non inventa articoli sulle ricevute vuote e non può inventare importi, perché ogni valore è un pezzo del testo OCR.

#### Il categorizer

Prima di addestrare un modello per le categorie ho provato una regola di due righe: se nel testo compare una parola da ristorante, come `RISTOR` o `PIZZER`, tutti gli articoli sono ristorazione, altrimenti alimentari, tranne i sacchetti che vanno in altro. La regola ottiene gli stessi risultati di Qwen3, perché sugli scontrini reali la categoria dipende soprattutto dal tipo di scontrino, ristorante o negozio. Sbaglia invece gli articoli non alimentari del supermercato, spesso stampati con nomi abbreviati. Il categorizer deve quindi riconoscere sia il tipo di scontrino sia gli articoli con il nome abbreviato.

Anche il categorizer è un encoder e parte dai pesi del tagger, che conosce già il testo degli scontrini. L'embedding table resta congelata e condivisa con il tagger, mentre i layer del categorizer vengono riaddestrati. Per ogni articolo il categorizer calcola due medie di vettori: quella dei token del nome che descrive l'articolo, quella dell'intera finestra che descrive il tipo di scontrino. Un layer lineare le combina e sceglie una delle 11 categorie. Gli sconti prendono la categoria dell'articolo precedente.

Per i dati di training non ho usato un LLM ma un lessico di circa 35.000 nomi di articoli con la loro categoria, ricavato da cataloghi di prodotti vari e dall'assortimento di un supermercato. Uno script imita le abbreviazioni delle casse, per cui `DENTIFRICIO` diventa `DENT.`. Alcuni nomi cambiano categoria con il negozio, come il caffè, che è una bevanda al supermercato e ristorazione al bar. Con il lessico ho riempito gli scontrini del generatore del tagger. In un terzo di questi il nome dell'esercente non rivela il tipo di negozio, che il modello deve dedurre dal resto del testo. Come input uso gli articoli trovati dal tagger e non quelli esatti, perché nell'app il categorizer riceve nomi a volte troncati o allargati.

Sugli scontrini di valutazione il categorizer raggiunge Qwen3 e corregge gran parte degli errori della regola sugli articoli non alimentari. Su un lotto di scontrini reali nuovi però scende parecchio, pur restando sopra la regola. Alcuni locali, come pizzerie e agriturismi, non contengono parole da ristorante. Il lessico sintetico inoltre non copre i negozi mai visti. Per questo nell'app il categorizer è affiancato da una memoria delle correzioni: quando l'utente cambia la categoria di un articolo, l'app ricorda la scelta per quell'articolo di quell'esercente e la riapplica agli scontrini successivi.

#### Dal training all'app

Tagger e categorizer sono esportati in ONNX e girano con ONNX Runtime. L'embedding table, la parte più pesante, è identica nei due modelli e viene salvata una sola volta, quantizzata a 8 bit. I due corpi restano invece in fp32. La quantizzazione int8 standard su tutte le moltiplicazioni di matrici rompeva il tagger, che perdeva più di metà degli scontrini corretti. La causa erano le proiezioni di uscita dei feed-forward, che dopo l'attivazione GELU ricevono i valori più estremi. Tenendo quelle in fp32 il tagger torna quasi al livello originale, ma il guadagno di velocità è piccolo e ho lasciato fp32 come default.

Tokenizer, finestre, decodifica delle etichette, regole di ricostruzione e medie del categorizer sono riscritti nel codice dell'app. Un test di parità contro la versione Python dà etichette, scontrini e categorie identiche, quindi le misure fatte sul PC valgono anche sul telefono. Sul Pixel 8 uno scontrino medio richiede circa 300 millisecondi dopo l'OCR, più di cento volte meno della versione generativa.

### Lezioni imparate

Le cose che mi porto via da questo progetto riguardano più il metodo che i singoli modelli.

#### Adattare il compito all'hardware

Passare dal JSON alla griglia e quantizzare Qwen3 hanno tolto qualche secondo, ma il tempo per scontrino restava lontano da quello accettabile per un'app. Il cambiamento è arrivato guardando l'output invece del modello. Quasi tutta la risposta era una copia dell'input, quindi il compito era etichettare il testo e non generarlo. Questa riformulazione ha permesso di usare un modello molto più piccolo, che legge lo scontrino in un solo passaggio e per costruzione non può inventare importi. Prima di comprimere o accelerare un modello conviene chiedersi se il compito richiede di generare testo.

#### Sul telefono la velocità cambia il prodotto

La versione discriminativa legge correttamente un po' meno scontrini completi di quella generativa, eppure è quella che uso nell'app. Ogni scontrino passa comunque dalla schermata di revisione, dove un articolo sbagliato si corregge con pochi tocchi. L'attesa invece si paga su ogni scontrino, consuma batteria, scalda il telefono e rende impraticabile importare molti scontrini insieme dalla galleria. Su un dispositivo mobile un modello un po' meno preciso ma immediato si è rivelato più utile di uno più preciso ma lento.

#### Gli scontrini reali sono l'unico giudice

Quasi ogni correzione fatta sui dati ha migliorato i risultati sui dati sintetici, ma molte hanno peggiorato quelli sugli scontrini reali. Il caso più evidente è il categorizer, che sugli scontrini di valutazione raggiungeva Qwen3 e su un lotto di scontrini nuovi è sceso parecchio. Gli scontrini reali però si consumano. Ogni volta che li uso per scegliere tra due idee smettono un po' di essere un test indipendente, perché le scelte finiscono per adattarsi a loro. Per una conferma pulita serve un lotto mai visto prima, da aprire una volta sola.

#### Decidere prima di guardare i risultati

Dopo aver visto quanto cambiano i risultati tra un seed e l'altro, ho preso l'abitudine di scrivere prima di ogni training la soglia che il nuovo modello deve superare per sostituire il precedente. Questa pratica si chiama **pre-registrazione** ed evita di convincersi a posteriori che un risultato incerto sia un miglioramento. Più di una modifica che sembrava promettente non ha superato la soglia e, ripetendo il training con altri seed, si è rivelata rumore oppure dannosa sugli scontrini reali. Senza una soglia fissata in anticipo l'avrei adottata.

#### Verificare che il RL abbia qualcosa da imparare

Il reinforcement learning rinforza le risposte giuste tra quelle che il modello genera da solo. Una verifica con **pass@k**, che controlla se almeno una tra k risposte campionate è corretta, richiede pochi minuti e dice quanto margine c'è. Se il modello non trova mai la risposta giusta, il RL non ha niente da premiare. Se la trova sempre, non ha niente da correggere. Nel mio caso gli errori di estrazione dipendevano dall'OCR e non dal modello, mentre sulle categorie i dati sintetici erano già risolti quasi del tutto. L'unico training con GRPO fatto comunque lo ha confermato.

#### Cercare l'errore fuori dal modello

Diversi problemi che sembravano limiti del modello erano errori intorno al modello. Una perdita di accuratezza che attribuivo alla quantizzazione era causata da un context troppo corto, che troncava gli scontrini lunghi e produceva output non valido. Una loss che diventava NaN dipendeva da pesi caricati in fp16, una precisione in cui l'epsilon di AdamW si arrotonda a zero. Il controllo delle regole sulle etichette esatte, descritto in [Dalle etichette allo scontrino](#dalle-etichette-allo-scontrino), ha trovato bug nella ricostruzione prima ancora di addestrare il tagger. Da allora, quando un risultato peggiora, controllo prima i dati, il context e il codice che circonda il modello.

#### Le etichette si possono costruire

Per il tagger non esisteva nessuno scontrino etichettato token per token e annotarne a mano abbastanza non era fattibile. Tutte le etichette sono nate da script. Una parte viene dall'allineamento tra le risposte dei dataset esistenti e il testo OCR, la maggior parte da un generatore che compone scontrini con i tag già inseriti nel testo. Quando il compito ha una struttura regolare, scrivere un generatore costa meno che annotare e permette di produrre esempi mirati proprio sui casi in cui il modello sbaglia.

#### Partire da una baseline semplice

Prima di addestrare il categorizer ho provato una regola di poche righe, che sulle categorie ha ottenuto gli stessi risultati di Qwen3. Oltre a fissare un riferimento da battere, la regola ha mostrato che la categoria dipende soprattutto dal tipo di scontrino e solo in parte dal nome dell'articolo. Da questa osservazione è nata l'architettura del categorizer, che guarda sia il nome dell'articolo sia l'intera finestra di testo.



