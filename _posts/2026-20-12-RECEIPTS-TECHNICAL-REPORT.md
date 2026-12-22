---
title: "An app that catalogs receipts with on-device neural networks trained on synthetic data"
description: "Technical report on two pipelines that turn the photo of a receipt into structured data directly on the phone."
date: 2026-12-20 16:00:00 +0100
categories: [LLM, Post-Training]
tags: [Post-Training, Fine-tuning, LoRA, Qwen3, Token Classification, Encoder, OCR, On-device, ONNX, llama.cpp, Synthetic Data]
comments: false
protected: false
mermaid: true
math: false
---

_This article is also available in [Italian](https://bigghis.github.io/posts/SCONTRINI-TECHNICAL-REPORT/)._

I built a smartphone app that catalogs receipts from their photos. It works offline, without exchanging data with the outside world :). In its final version it processes a receipt in just over two seconds.

![Scontrini app](/assets/images/scontrini/intro.jpg){: width="360"}


The app extracts data such as merchant, date, time, amounts and line items from receipts, then assigns each item to a category.

With this data it is easy to build statistics and charts.

![Scontrini app stats](/assets/images/scontrini/intro-charts.jpg){: width="360"}

Reading the photo, finding the data and cataloging it are handled by neural networks, supported by a few hand-written rules.

My main constraint was to avoid cloud models and rely only on the relatively limited power of a smartphone. From the start this meant small, well-trained and above all fast models, because long processing drains both the battery and the user's patience 😅

To extract the text from the photos I used [**docTR**](https://github.com/mindee/doctr){:target="_blank"}, an open source OCR library with two networks: `db_mobilenet_v3_large` finds the text regions and `crnn_vgg16_bn` reads their characters. I used them pretrained and exported to ONNX. On the smartphone they read a receipt in under 2 seconds.

The extracted text then goes to open-weights models that I post-trained on receipt datasets from Hugging Face and on synthetic datasets generated from real examples. I kept the real receipts aside and used them only for evaluation.

I trained the models locally on my PC, using my two NVIDIA RTX 3090 GPUs (24 GB each) and running separate trainings on them in parallel to speed up the experiments.
As the target device I used a Google Pixel 8 (Tensor G3, 8 GB of RAM, Android 16).

### Two versions of the pipeline

I built two versions of the model pipeline:

- **Generative version.** The OCR text goes to **Qwen3-0.6B**. I fine-tuned it with LoRA, quantized it to GGUF and ran it with llama.cpp on the smartphone. The model *writes* the answer token by token, as a compact tab-separated grid. On the Pixel 8 an average receipt takes about 40 seconds.
- **Discriminative version.** The OCR text goes to a multilingual MiniLM **encoder** with 107M parameters that *labels* each piece of text: item name, price, discount, total and so on. A set of deterministic rules rebuilds the receipt from the labels. A second encoder, which shares the embedding table with the first, assigns each item's category. Both run as ONNX models. On the Pixel 8 an average receipt takes about 300 ms after OCR, just over 2 seconds in total.

The story follows the chronological order of the work, starting from the first architecture and the evaluation and fine-tuning iterations that followed it.

### Architecture (generative version)

I started from a classic generative architecture, where docTR extracts the text from the receipt and Qwen3-0.6B, trained on receipts, turns it into a JSON with the fields and the line items already categorized.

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

### Fine-tuning datasets

As a starting point I used [synthetic-receipts-ocr](https://huggingface.co/datasets/albertobarnabo/synthetic-receipts-ocr){:target="_blank"}, a public multilingual dataset of synthetic receipts available on Hugging Face. I kept only the Italian part, about 4,800 receipts, each with its image and the annotation of the fields to extract. To keep the model from getting used to a single format, I used a script to add some layout variations that are common on real receipts: items bought several times and printed on separate lines, sometimes far apart, subtotal lines, a VAT column and discounts.

Alongside these I used [**CORD**](https://huggingface.co/datasets/naver-clova-ix/cord-v2){:target="_blank"}, a public Hugging Face dataset with about 1,000 real Indonesian receipts, already annotated. Training a model that must read Italian receipts on Indonesian ones may seem odd, but a different layout acts as a counterweight and helps the model generalize. I noticed this in an experiment where I tried removing it: accuracy on real receipts collapsed and the model started attaching the VAT rate to item names.

#### What a training example looks like

A training example always starts from the text produced by the OCR and outputs the receipt in structured form.

![OCR text of a Conad receipt in the app's review screen](/assets/images/scontrini/testo-ocr-conad.png){: width="360"}
_An example of text read by docTR from the photo of a receipt_

This text, inserted into the prompt, becomes the input. The instructions are shortened here, while in the dataset they run to about thirty lines. The prompt and the category labels stay in Italian, as they are in the dataset. In English the 11 categories are groceries, beverages, dining, personal care, household, clothing, electronics, health, pets, transport and other.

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

The output is the JSON the model must generate, indented for readability.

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

### Evaluation and iterations

To decide whether a model is better than the previous one, I use a set of real receipts annotated by hand, which never enter training. The main metric is the **correct receipt**: all items right in name, quantity and price, plus the right total. It is a strict measure, but it is the one that matters in real use, because a receipt with a single wrong item still has to be fixed by hand. Alongside it I measure how many items get the right category.

#### First fine-tuning

Without training, Qwen3-0.6B gets almost every receipt wrong, so fine-tuning is required. To the mix described above I added three datasets generated with my own scripts: card terminal receipts with no items, receipts in the *documento commerciale* format defined by the Italian Revenue Agency and receipts from various kinds of shops, labeled with each item's category. To choose the configuration I compared the loss on synthetic receipts held out from training, before looking at the real ones. LoRA with rank 16 and a learning rate of 4e-4 beat LoRA with rank 64 at the same learning rate and full fine-tuning at 2e-5, and it became the recipe for the later trainings, with 3 epochs and cosine decay. As the optimizer I kept the Hugging Face Transformers default, AdamW without weight decay, without trying alternatives. The first LoRA fine-tuning, with JSON output, gets the model to read more than half of the receipts correctly. From here on it is the reference I compare later versions against.

#### Errors found and data fixes

Reading the errors one by one, I found three problems. The model missed many discounts. It invented items on receipts that have none, such as card terminal receipts. It often got categories such as beverages, household and pets wrong.

For each problem I added targeted examples to the data: more discounts, more empty receipts, OCR-like noise, product catalogs for the categories. On synthetic data the problem improved, but on real receipts the model got worse, losing correct receipts or categories. For this reason I adopted none of these fixes. Improving on synthetic data does not guarantee improving on real data.

#### Telling improvements from noise

When I retrain the same model with different seeds, the results shift on their own by a few receipts and by many item categories. From then on I treated any difference of that size as noise. Several improvements that looked good on a single training run turned out to be random.

#### Reinforcement learning

For the categories I also evaluated **GRPO**, which I described [in an earlier article](https://bigghis.github.io/posts/POST-TRAINING-PPO-GRPO/), written in Italian. On real receipts there was room for improvement. On synthetic data, the only data usable for training, the model already made very few mistakes, so it had nothing to learn. An attempt I made anyway made the categories worse, so I dropped RL.

#### A grid instead of JSON

On the phone, response time depends on the number of tokens to generate. In JSON every item repeats keys, quotes and brackets. I rewrote the same data as a tab-separated grid, which shortens the answer noticeably without losing accuracy beyond the noise.

The grid has a fixed position for each field. The first row holds merchant, VAT number, date, time and currency. Then comes one row per item with name, quantity, price and category. The last row holds subtotal, VAT, total, payment method, cash given and change. A missing field stays an empty cell. For the Conad receipt in the previous example the model generates this answer, where `⇥` marks the tab character.

```text
CONAD⇥P.Iva: 02921290421⇥15/03/24⇥18:42⇥EUR
NUII 3 STECCHI BURRO⇥1⇥3,99⇥alimentari
POLPA IN ARROSTO VIT⇥1⇥7.16⇥alimentari
CONAD SPORTINE GRAND⇥1⇥0.12⇥altro
TON SUP NAT G56X3+1⇥1⇥3.99⇥alimentari
⇥⇥⇥⇥⇥
```

The last row is made only of tabs, because none of the six final fields appears in the OCR text. Compared with JSON, the grid drops the key names, quotes and brackets that the model would otherwise generate one token at a time. On the phone this cuts generation by a few seconds.

#### Abbreviated item names

Household, personal care and pet items stayed weak, because cash registers print abbreviated names such as `FINISH LAVAST.`, a dishwasher detergent, that the model did not recognize. I built a new dataset with many names of this kind taken from supermarket catalogs. For training I also used the same prompt as the app. On this data I repeated the learning rate choice from the base model, trying 1e-4, 2e-4, 4e-4 and 8e-4, with a loss of 0.0360, 0.0315, 0.0309 and 0.0307. I kept 8e-4, although above 2e-4 the differences are minimal. The overall result got worse and the most frequent error became a different one, namely restaurant dishes mistaken for groceries or beverages. A few small rounds of targeted fixes, starting from the already trained model with a learning rate of 5e-5 for a single epoch, did not change things beyond the noise.

### Quantization and speed

Quantized to 6 bits and also to 4 bits, the model runs on the phone with acceptable accuracy. At 2 bits, however, the results collapse and the output is often malformed, both in JSON and in grid form.
Generating the answer token by token still takes about 40 seconds for an average-sized receipt, which is too long for real use. A different approach was needed.

### Architecture (discriminative version)

Looking at Qwen3's answers I realized that almost every generated token is already in the OCR text. Item name, price and total are copied literally, exactly as they appear. The model therefore spends tens of seconds rewriting, one token at a time, text it already has in front of it, just to put it into a JSON. The task can be reframed. Instead of generating the receipt, it is enough to point out which piece of text is an item name, which is a price, which is the total and which is not needed. This approach is called information extraction by **token classification**.

The idea came from the open source project [newmean-ai/pii](https://github.com/newmean-ai/pii){:target="_blank"}, which detects personal data in a text with a model of a few million parameters. The model is trained on over a million synthetic texts whose labels are created together with the text. The same pattern, a small labeling model plus a factory of already labeled data, can be adapted to receipts too.

Reading the photo is still docTR's job, as in the generative version.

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

#### Encoder and decoder: two ways to use a transformer

Qwen3 and the model that replaces it are both **transformers**, networks made of layers in which each token updates its own representation by looking at the other tokens in the text. What changes is which tokens it can look at and how the output is used.

Qwen3 is a **decoder**: each token sees only the previous ones and the network produces the answer one token at a time. A receipt in grid form therefore takes hundreds of sequential passes through the whole model.

An encoder such as BERT, instead, reads the whole text at once and each token sees both the tokens before it and those after it. For each token it produces a vector that a **classification head**, that is a linear layer, turns into a label. The whole receipt is labeled with a single pass through the network.

As the encoder I chose [mMiniLMv2-L6-H384](https://huggingface.co/nreimers/mMiniLMv2-L6-H384-distilled-from-XLMR-Large){:target="_blank"}, a multilingual version of MiniLM obtained by **distillation** from XLM-R Large, that is trained to imitate a larger model. It has 6 layers and vectors of size 384, for 107M parameters in total. The **embedding table**, the table that represents each of the 250,000 possible tokens as a vector, takes about 96M parameters, almost the whole model. For each token, though, the model only reads one row of it, with no computation. The computation happens in the transformer layers, which have only about 11M parameters against about 440M for Qwen3-0.6B, embedding table excluded.

#### One label per token

I trained the first encoder, the **tagger**, with full fine-tuning, updating all its weights, to assign a label to each token of the OCR text. The fields to recognize are the same as in the grid of the generative version, minus the category, which moves to the categorizer, plus the discount. Each field gets two labels following the **BIO** scheme: `B-` marks the first token of a value, `I-` the following tokens and `O` everything that is not of interest. With 15 fields that makes 31 labels. The distinction between `B-` and `I-` separates adjacent values, so two item names on consecutive lines stay two distinct items.

As an example I take the lines `BISCOTTI D'AVENA 3,00`, `2 X 1,50` and `TOTALE 3,00`. The symbol `▁` marks the start of a word in the XLM-R tokenizer.

| Token | Label |
|:---|:---|
| `▁B` `ISCO` `TTI` `▁D` `'` `AVE` `NA` | `B-ITEM_NAME`, then `I-ITEM_NAME` |
| `▁3` `,` `00` | `B-ITEM_PRICE`, then `I-ITEM_PRICE` |
| `▁2` | `B-ITEM_QTY` |
| `▁X` `▁1` `,` `50` | `O` |
| `▁TOT` `ALE` | `O` |
| `▁3` `,` `00` | `B-TOTAL`, then `I-TOTAL` |

Adapting the tagger to receipts took two adjustments. The XLM-R tokenizer treats a newline as a space, but on a receipt line breaks carry information, because an item's name and price usually sit on the same line. So I added to the vocabulary a `<nl>` token that marks the move from one line to the next. The encoder also reads at most 512 tokens, so the few longer receipts are split into partially overlapping windows that always end at a line break.

#### From labels to the receipt

A set of deterministic rules rebuilds the receipt from the labels.
Going through the text in order, each item name opens a new item and the price or discount that follows gives it its amount. The sign of the discount comes from the label and not from the text, because cash registers print it in different ways, such as `2,99-` or with no sign at all. A quantity goes to the item on the same line, otherwise to the nearby item for which quantity times unit price gives the price to the cent. The rules are deliberately simple because they have to be rewritten identically in the app code.

Before training the tagger, I ran the exact labels of the training data through the rules and checked that I got back the expected receipt. The test exposed bugs in the deterministic rules before they could get mixed up with the model's errors.

#### Where the labels come from

Receipts labeled token by token do not exist and writing thousands of them by hand is not feasible, so all the labels are produced automatically.

I started from the datasets of the generative version, searching the OCR text for the values of the expected answer and keeping only the receipts where I found all of them. The tagger trained this way, however, invented items in headers and on card terminal receipts, so I added copies of the receipts with realistic headers and footers labeled `O`.

A larger encoder, XLM-R base with 278M parameters, did not improve the results, because the limit was the variety of layouts. To increase it I wrote a generator, in the style of the PII project, that composes receipts with the tags already embedded in the text. I produced 100,000 of them and added OCR-like noise. Turning them into photos for docTR to read did not help, because the photos came out cleaner than real ones. I fixed the last errors, such as a `VENDITA *NS` line mistaken for an item, with a few thousand targeted examples.

The final tagger is trained on about 124,000 synthetic receipts in about 8 minutes on an RTX 3090. Compared with Qwen3 it gets slightly fewer fully correct receipts, because with messy OCR it adds a few extra items. On the other hand it finds more items and more discounts, does not invent items on empty receipts and cannot invent amounts, because every value is a piece of the OCR text.

#### The categorizer

Before training a model for the categories I tried a two-line rule: if a restaurant word such as `RISTOR` or `PIZZER` appears in the text, all items are dining, otherwise they are groceries, except bags, which go to other. The rule gets the same results as Qwen3, because on real receipts the category depends mostly on the type of receipt, restaurant or shop. It fails, however, on the non-food items of supermarkets, which are often printed with abbreviated names. The categorizer therefore has to recognize both the type of receipt and the items with abbreviated names.

The categorizer is an encoder too and starts from the tagger's weights, which already know the text of receipts. The embedding table stays frozen and shared with the tagger, while the categorizer's layers are retrained. For each item the categorizer computes two averages of vectors: the average over the name tokens, which describes the item, and the average over the whole window, which describes the type of receipt. A linear layer combines them and picks one of the 11 categories. Discounts take the category of the previous item.

For the training data I did not use an LLM but a lexicon of about 35,000 item names with their category, built from various product catalogs and from a supermarket's product range. A script imitates cash register abbreviations, so `DENTIFRICIO`, toothpaste, becomes `DENT.`. Some names change category depending on the shop, such as coffee, which is a beverage at the supermarket and dining at a café. I used the lexicon to fill the receipts produced by the tagger's generator. In a third of them the merchant name does not reveal the type of shop, which the model has to infer from the rest of the text. As input I use the items found by the tagger and not the exact ones, because in the app the categorizer receives names that are sometimes truncated or extended.

On the evaluation receipts the categorizer matches Qwen3 and fixes most of the rule's errors on non-food items. On a batch of new real receipts, however, it drops considerably, while staying above the rule. Some places, such as pizzerias and farm-stay restaurants, print no restaurant words. The synthetic lexicon also does not cover shops the model has never seen. For this reason, in the app the categorizer works alongside a memory of corrections: when the user changes an item's category, the app remembers the choice for that item at that merchant and applies it again to later receipts.

#### From training to the app

Tagger and categorizer are exported to ONNX and run with ONNX Runtime. The embedding table, the heaviest part, is identical in the two models and is stored only once, quantized to 8 bits. The two bodies stay in fp32. Standard int8 quantization on all matrix multiplications broke the tagger, which lost more than half of its correct receipts. The cause was the output projections of the feed-forward blocks, which receive the most extreme values after the GELU activation. Keeping those in fp32 brings the tagger almost back to its original level, but the speed gain is small and I left fp32 as the default.

Tokenizer, windows, label decoding, reconstruction rules and categorizer averages are rewritten in the app code. A parity test against the Python version gives identical labels, receipts and categories, so the measurements made on the PC also hold on the phone. On the Pixel 8 an average receipt takes about 300 milliseconds after OCR, more than a hundred times less than the generative version.

### Lessons learned

What I take away from this project is more about method than about individual models.

#### Fit the task to the hardware

Switching from JSON to the grid and quantizing Qwen3 saved a few seconds, but the time per receipt was still far from acceptable for an app. The change came from looking at the output instead of the model. Almost the whole answer was a copy of the input, so the task was to label the text, not to generate it. This reframing made it possible to use a much smaller model, which reads the receipt in a single pass and by construction cannot invent amounts. Before compressing or speeding up a model, it is worth asking whether the task requires generating text at all.

#### On the phone, speed changes the product

The discriminative version reads slightly fewer complete receipts correctly than the generative one, yet it is the one I use in the app. Every receipt goes through the review screen anyway, where a wrong item is fixed with a few taps. Waiting, by contrast, is paid on every receipt: it drains the battery, heats up the phone and makes it impractical to import many receipts at once from the gallery. On a mobile device a slightly less accurate but immediate model turned out to be more useful than a more accurate but slow one.

#### Real receipts are the only judge

Almost every data fix improved the results on synthetic data, but many made the results on real receipts worse. The clearest case is the categorizer, which matched Qwen3 on the evaluation receipts and dropped considerably on a batch of new receipts. Real receipts, however, wear out. Every time I use them to choose between two ideas they become a little less of an independent test, because my choices end up fitting them. A clean confirmation needs a batch never seen before, to be opened only once.

#### Decide before looking at the results

After seeing how much the results vary from one seed to another, I got into the habit of writing down, before each training run, the threshold the new model must beat to replace the previous one. This practice is called **pre-registration** and it keeps me from convincing myself after the fact that an uncertain result is an improvement. More than one change that looked promising did not pass the threshold and, when I repeated the training with other seeds, turned out to be noise or harmful on real receipts. Without a threshold set in advance I would have adopted them.

#### Check that RL has something to learn

Reinforcement learning reinforces the correct answers among those the model generates on its own. A check with **pass@k**, which tests whether at least one of k sampled answers is correct, takes a few minutes and shows how much room there is. If the model never finds the right answer, RL has nothing to reward. If it always finds it, RL has nothing to correct. In my case the extraction errors came from the OCR and not from the model, while on the categories the synthetic data was already almost entirely solved. The only GRPO training I ran anyway confirmed it.

#### Look for the error outside the model

Several problems that looked like limits of the model were errors around the model. An accuracy loss I blamed on quantization was caused by a context that was too short, which truncated long receipts and produced invalid output. A loss that turned into NaN came from weights loaded in fp16, a precision in which the AdamW epsilon rounds to zero. Checking the rules on the exact labels, as described in [From labels to the receipt](#from-labels-to-the-receipt), found bugs in the reconstruction before I even trained the tagger. Since then, when a result gets worse, I first check the data, the context and the code around the model.

#### Labels can be built

For the tagger no receipt labeled token by token existed and annotating enough of them by hand was not feasible. All the labels came from scripts. Some come from aligning the answers of existing datasets with the OCR text, most from a generator that composes receipts with the tags already embedded in the text. When the task has a regular structure, writing a generator costs less than annotating and makes it possible to produce targeted examples on the exact cases where the model fails.

#### Start from a simple baseline

Before training the categorizer I tried a rule a few lines long, which got the same category results as Qwen3. Besides setting a reference to beat, the rule showed that the category depends mostly on the type of receipt and only partly on the item name. The architecture of the categorizer came from this observation, so it looks at both the item name and the whole text window.
