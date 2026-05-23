# Завдання 2

Семантичний, фільтрований, `chunk-based` і гібридний пошук по підмножині `arXiv` за допомогою `Pinecone`, локальних метрик схожості та `BM25`.

## Налаштування

#### Створити `API key` у `Pinecone`.
#### Створити файл `.env` у корені проєкту:

```env
PINECONE_API_KEY=your-api-key-here
```

#### Встановити залежності:

```bash
pip install -r requirements.txt
```

#### Завантажити датасет:

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

#### Запустити етапи:

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

`.env`, `data/` і `embeddings/` додані в `.gitignore`

#### Відповідні скріншоти у папці `screenshoots`:

    01_prepare_data.png
    02_embed.png
    03_load_to_pinecone.png
    04_search.png
    05_chunking_01.png
    05_chunking_02.png
    06_hybrid_search_01.png
    06_hybrid_search_02.png

## Частина 1. Підготовка даних і вибір інструментів

### 1. `Pinecone`, `Qdrant` і `Chroma`

`Pinecone` відрізняється тим, що це насамперед повністю керована хмарна `vector database`: користувач створює `serverless index`, задає розмірність і метрику, а операційні питання масштабування, доступності й оновлень бере на себе сервіс. У документації `Pinecone` для `serverless` індексів вказано оплату за `read units`, `write units` і `storage`, а також ліміти `Starter`-плану, зокрема обмеження на кількість індексів, `storage` і `metadata size per record`. `Pinecone` є закритим комерційним сервісом, тому його варто обирати для `production`-сценаріїв, де важливі швидкий старт, керована інфраструктура, прогнозована затримка й мінімум `DevOps`-роботи. Для цього завдання `Pinecone` зручний, бо дає готовий `managed index` з фільтрами за `metadata` і простим `Python SDK`.

`Qdrant` має іншу модель: його можна запускати `self-hosted` або використовувати `Qdrant Cloud`. Репозиторій `Qdrant` поширюється під `Apache License` 2.0, тому це сильний вибір, коли потрібен контроль над інфраструктурою, локальне або приватне розгортання, `open-source` стек і гнучке масштабування власними силами. Я б обрав `Qdrant` для компанії, яка не хоче виносити `embeddings` у зовнішній `SaaS` або має власний `Kubernetes/VM`-кластер і готова адмініструвати базу. `Chroma` також `open-source` під `Apache` 2.0 і добре підходить для локальних прототипів, `notebooks`, `RAG`-пайплайнів і малих команд: воно дуже просте для старту, підтримує локальний, `self-hosted` і `cloud`-режими. Для швидкого експерименту на ноутбуці я б узяв `Chroma`, для контрольованого `self-hosted production` - `Qdrant`, для `managed production` без адміністрування - `Pinecone`.

Джерела: [`Pinecone limits`](https://docs.pinecone.io/docs/limits), [`Pinecone product`](https://www.pinecone.io/product/), [`Qdrant deployment docs`](https://qdrant.tech/documentation/deploy-intro/), [`Qdrant GitHub`](https://github.com/qdrant/qdrant), [`Chroma introduction`](https://docs.trychroma.com/docs/overview/introduction).

### 2. Чому `SPECTER2`, а не `all-MiniLM-L6-v2`

Для пошуку по наукових текстах обрана `allenai/specter2_base`, бо вона навчалася саме на наукових документах і `citation-based` сигналах, а не як універсальна компактна `sentence embedding` модель. У картці `HuggingFace` зазначено, що `SPECTER2` може генерувати `task-specific embeddings` для `scientific tasks`, якщо використовується з `adapters`, а також що модель навчена на понад 6 млн `triplets` наукових цитувань. Це важливо, бо заголовок і `abstract` статті мають специфічну лексику, структуру й латентні зв'язки через тематику та цитування. `all-MiniLM-L6-v2` швидка й корисна універсальна модель, але вона не спеціалізована на науковій близькості, `citation recommendation` або пошуку наукових праць.

У картці моделі прямо перелічені `task formats`, на яких `SPECTER2` тренували: `Classification`, `Regression`, `Proximity (Retrieval)`, `Adhoc Search`. Також у `direct use` вказано, що `proximity`-варіант використовується для кодування `papers` як `queries` і `candidates`, наприклад для `link prediction` і `nearest neighbor search`, а `adhoc query adapter` - для коротких `raw text queries`. Отже, для корпусу `arXiv` модель краще відповідає домену: вона бачила наукові назви, `abstract`-и, цитування і типові відношення між роботами. Джерело: [`HuggingFace model card: allenai/specter2_base`](https://huggingface.co/allenai/specter2_base).

### 3. Рекомендована метрика схожості

У цьому проєкті ембеддинги створюються з `normalize_embeddings=True`, тому кожен вектор має приблизно одиничну `L2`-норму. Для таких векторів `cosine similarity` і `dot product` дають однаковий порядок ранжування, бо `cosine` дорівнює скалярному добутку, поділеному на добуток норм, а добуток норм дорівнює 1. Через це індекс `Pinecone` створено з `metric="cosine"`: це прямо відповідає семантичній інтерпретації близькості за напрямком векторів і не залежить від довжини `embedding`-вектора. `Pinecone` також підтримує `cosine`, `dotproduct` і `euclidean`, тому метрику треба вибрати під те, як модель навчалася і як ембеддинги нормалізуються.

Це важливо при створенні індексу, бо метрика є частиною структури пошуку: якщо індекс побудований з невідповідною метрикою, результати `nearest neighbor` можуть змінитися. Для нормалізованих `embedding`-векторів `cosine` і `dot product` практично еквівалентні за ранжуванням, але для ненормалізованих `dot product` починає враховувати ще й довжину вектора. Джерела: [`Pinecone create index docs`](https://docs.pinecone.io/guides/index-data/create-an-index), [`Sentence Transformers similarity docs`](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html).

### 4. Чому `cosine` еквівалентна `dot product` для нормалізованих ембеддингів

`Cosine similarity` визначається як `cos(a, b) = (a · b) / (||a|| ||b||)`. Якщо обидва `embedding`-вектори нормалізовані до одиничної довжини, то `||a|| = 1` і `||b|| = 1`, тому знаменник дорівнює `1 * 1 = 1`. Отже, `cos(a, b) = a · b`. Це означає, що для нормалізованих ембеддингів `cosine similarity` і `dot product` не просто схожі, а математично збігаються за значенням, з поправкою лише на дрібні числові похибки `float`-обчислень.

Практичний наслідок: якщо всі вектори в `embeddings.npy` і `query embedding` нормалізовані, то топ-5 за `cosine` і `dot product` мають збігатися. У коді `04_search.py` це перевіряється локально: `cosine scores` і `dot scores` обчислюються як `embeddings @ query_embedding`, бо для одиничних векторів додаткове ділення на норми нічого не змінює.

## Частина 2. Завантаження даних і метадані

Скрипт `03_load_to_pinecone.py` створює індекс `arxiv-papers` із розмірністю `768` та метрикою `cosine`, читає `parquet` і `.npy`, формує `id` вигляду `paper_0`, `paper_1`, ... і додає `metadata`: `arxiv_id`, `title`, `abstract`, `authors`, `year`, `category`. `Abstract` обрізається до 500 символів, бо `Pinecone` має ліміт `metadata` одного `record` до 40 `KB`. Повний `abstract` залишається в `data/arxiv_subset.parquet`, і його можна підтягувати локально за `id` після пошуку.

## Частина 3. Пошукові запити

### Теоретичні відповіді

Топ-5 для `cosine` і `dot product` мають збігатися, якщо всі `embeddings` нормалізовані. Причина математична: `cosine similarity` для одиничних векторів дорівнює `dot product`. Якщо у результатах є відмінність, це зазвичай означає, що або частина векторів не була нормалізована, або порівняння зроблене різними `query embeddings`, або виникли дуже близькі `scores` і порядок змінився через числову похибку.

`L2-distance` для нормалізованих векторів також пов'язана з `cosine`: `||a - b||^2 = ||a||^2 + ||b||^2 - 2a·b = 2 - 2cos(a, b)`. Тому для строго одиничних векторів `ranking` за мінімальною `L2-distance` має бути еквівалентним `ranking` за максимальною `cosine similarity`. На практиці невеликі відмінності можливі через `float`-похибки або якщо `query/document vectors` нормалізовані не однаково. Якщо ж вектори не нормалізовані, `L2` починає сильно залежати від довжин векторів, а не лише від напрямку семантики.

Якби ембеддинги не були нормалізовані, `dot product` міг би віддавати перевагу векторам з більшою нормою, навіть якщо їх напрямок семантично не найкращий. `Cosine similarity` залишалася б інваріантною до масштабу вектора, бо ділить `dot product` на норми. `L2-distance` теж змінилася б: документи з меншою або більшою нормою могли б отримувати перевагу через геометричну відстань, не обов'язково через змістову близькість.

## Частина 4. `Chunking`

`Semantic chunking` зазвичай дає більш осмислені чанки, бо він намагається не розривати речення й групує повні смислові одиниці до заданого ліміту слів. `Fixed-size chunking` простіший і стабільний за розміром, але може розрізати речення посередині. Для `embedding`-моделі це гірше, бо фрагмент може втратити підмет, висновок або контекст, а `embedding` відображатиме неповну думку.

Випадки розрізаних речень можливі саме у `fixed-size` підході, оскільки він працює зі словами, а не з синтаксисом. Якщо речення розрізане, один `chunk` може містити вступ без головного твердження, а наступний - продовження без контексту. Це може знижувати якість пошуку: `query` буде потрапляти в `chunk`, де є частина потрібних термінів, але немає повної семантики. `Semantic chunking` зменшує цю проблему, хоча теж не ідеальний, якщо речення дуже довге або містить багато різних ідей.

`Overlap` збільшує кількість чанків, але покращує покриття меж між чанками. Якщо `overlap` занадто малий, важлива фраза на межі може бути розділена, і жоден `chunk` не матиме повного контексту. Якщо `overlap` занадто великий, індекс роздувається, зростають витрати на `storage/upsert/query`, а результати можуть дублюватися. У цьому проєкті `fixed-size chunking` використовує 120 слів і `overlap` 30 слів як компроміс між контекстом і кількістю векторів.

## Частина 5. Гібридний пошук

`BM25` краще працює для точних термінів, назв моделей, абревіатур та імен авторів. Наприклад, у запиті `BERT fine-tuning` він має перевагу, якщо потрібні документи з буквальним входженням `BERT` і `fine-tuning`. Векторний пошук краще працює з перефразуваннями, наприклад `making computers understand human emotions from text`, бо може знайти роботи про `sentiment analysis`, `affective computing` або `emotion recognition` навіть без точного збігу слів. `Hybrid RRF` поєднує ці сигнали: документ отримує високий `score`, якщо добре ранжується хоча б одним методом, а особливо якщо обома.

У `top-5` гібридного пошуку можуть з'являтися документи, яких немає в `top-5` окремих методів. Причина в тому, що `RRF` бере ширші списки `TOP_K=10` і додає внески за позицію в кожному `ranking`: документ на 6-му місці `BM25` і 6-му місці `vector search` може мати сильніший сумарний `RRF-score`, ніж документ, який випадково високий тільки в одному списку. Це корисно, бо гібридний пошук зменшує ризик пропустити документи, які стабільно релевантні за двома різними ознаками.

Параметр `k` у `RRF` контролює, наскільки сильно винагороджуються перші позиції. При `k=60` різниця між 1-м і 10-м місцем згладжена, тому `fusion` більш стабільний і менш агресивний. При `k=1` верхні позиції отримують набагато більшу вагу, тому один метод може сильніше "продавити" свій `top-1/top-2` у фінальну видачу. Для навчального пошуку `k=60` є типовим консервативним значенням, а `k=1` корисний як експеримент, щоб побачити чутливість до найвищих рангів.

### Порівняльна таблиця методів

| Запит | `BM25 top-5` | `Vector top-5` | `Hybrid RRF top-5` |
| --- | --- | --- | --- |
| `BERT fine-tuning` | `A New Measure of Fine Tuning`; `The NMSSM Solution to the Fine-Tuning Problem`; `Fine-Tuning in Brane-antibrane Inflation`; `Natural SUSY Dark Matter`; `Conformal dynamics in gauge theories...` | `Misere quotients for impartial games`; `Introduction to Phase Transitions in Random Optimization Problems`; `Abstract Convexity and Cone-Vexing Abstractions`; `The Compositions of the Differential Operations...`; `Experimental local realism tests...` | `A New Measure of Fine Tuning`; `Misere quotients for impartial games`; `The NMSSM Solution...`; `Introduction to Phase Transitions...`; `Fine-Tuning in Brane-antibrane Inflation` |
| `Yann LeCun convolutional networks` | `On Punctured Pragmatic Space-Time Codes...`; `Trellis-Coded Quantization...`; `Response of degree-correlated scale-free networks...`; `Optimization in Gradient Networks`; `Simulation of Robustness against Lesions...` | `Multilayer Perceptron with Functional Inputs`; `The Netsukuku network topology`; `The Compositions of the Differential Operations...`; `Modeling the field of laser welding melt pool by RBFNN`; `Adaptive classification of temporal signals...` | `Optimization in Gradient Networks`; `On Punctured Pragmatic Space-Time Codes...`; `Multilayer Perceptron with Functional Inputs`; `Trellis-Coded Quantization...`; `The Netsukuku network topology` |
| `making computers understand human emotions from text` | `On the Development of Text Input Method`; `Towards Understanding the Origin of Genetic Languages`; `An Automated Evaluation Metric for Chinese Text Entry`; `Detecting anchoring in financial markets`; `Philosophy and Relativity` | `Opinion Dynamics and Sociophysics`; `On the Development of Text Input Method`; `Extracting the hierarchical organization of complex systems`; `Novelty and Collective Attention`; `Narratives within immersive technologies` | `On the Development of Text Input Method`; `Opinion Dynamics and Sociophysics`; `Towards Understanding the Origin of Genetic Languages`; `An Automated Evaluation Metric for Chinese Text Entry`; `Extracting the hierarchical organization...` |

## Частина 6. Аналіз і висновки

Семантичний пошук виграє, коли запит сформульований людською мовою або як перефразування: наприклад, `teaching machines to recognize objects in pictures` має знайти роботи про `computer vision`, `object recognition` і `image classification`, навіть якщо слова запиту не збігаються буквально з `abstract`. `BM25` виграє на запитах із точними маркерами: `BERT fine-tuning`, `Yann LeCun`, `cs.LG`, назви методів, абревіатури, формули або рідкісні терміни. Загальне правило: якщо користувач пам'ятає точні слова, імена чи назви - `BM25` або `hybrid`; якщо описує сенс іншими словами - `vector search` або `hybrid`.

Розмір чанка суттєво впливає на якість пошуку. Якщо `chunk` занадто маленький, наприклад 10-15 слів, він часто не містить достатньо контексту: `embedding` може відображати уривок речення, а не повну ідею. Якщо `chunk` занадто великий, наприклад 500+ слів, у ньому змішується кілька тем, і `embedding` стає усередненим: релевантний фрагмент може "потонути" в зайвому тексті. Оптимальний розмір залежить від задачі, моделі й типу документів: для `abstract`-ів достатньо 80-150 слів, для юридичних або технічних документів можуть знадобитися більші `chunks` з `overlap`.

Якщо створити `Pinecone index` з метрикою `euclidean`, але використовувати нормалізовані `vectors`, результати можуть бути дуже близькі до `cosine ranking`, бо для одиничних векторів `||a - b||^2 = 2 - 2cos(a, b)`. Мінімізація `L2-distance` еквівалентна максимізації `cosine similarity`, оскільки `2 - 2cos` монотонно спадає при зростанні `cosine`. Тобто математично для `unit vectors euclidean` не є катастрофічною помилкою. Але все одно краще задавати метрику, яка відповідає моделі та очікуваному способу `scoring`, бо якщо нормалізація десь зникне, `euclidean` і `cosine` почнуть давати різні результати.

На `Starter`-плані `Pinecone` можна зіткнутися з обмеженнями на кількість `serverless` індексів, `storage`, `read/write units`, регіон і розмір `metadata`. Для 10 000 статей це не проблема, але для 10 млн статей потрібно інакше проєктувати `ingestion`: батчеве завантаження через `bulk/import` механізми, `namespaces` або шардовані індекси, мінімальні `metadata`, зберігання повного тексту в `object storage/parquet/warehouse`, кешування популярних `query`, моніторинг `read units` і `write units`. Також варто розглянути `dedicated read nodes` або альтернативи на кшталт `self-hosted Qdrant`, якщо бюджет і вимоги до приватності важливіші за `managed simplicity`.

## Вивід скриптів

Нижче наведено скорочений фактичний вивід запусків. Дані, `embeddings` і `.env` не комітяться, тому повні артефакти залишаються локально.

### `scripts/01_prepare_data.py`

```text
Читаємо датасет: 10000it [00:00, 47017.44it/s]
Завантажено статей: 10000
Розподіл за категоріями (топ-10):
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Розподіл за роками:
2007    10000
Збережено в data/arxiv_subset.parquet
```

### `scripts/02_embed.py`

```text
Завантажено текстів: 10000
Модель ембеддингів: allenai/specter2_base
Пристрій: mps
Batch size: 8
Batches: 100%|...
Загальна кількість оброблених текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Ембеддинги збережено у embeddings/embeddings.npy
```

### `scripts/03_load_to_pinecone.py`

```text
Індекс arxiv-papers вже існує
Завантажуємо 10000 векторів у arxiv-papers
Upsert у Pinecone: 100%|...
Загальна кількість векторів в індексі: 10000
```

### `scripts/04_search.py`

```text
Чистий семантичний пошук
1. score=0.8288 | Capturing knots in polymers (cond-mat.soft, 2007)
2. score=0.8263 | Symbolic sensors : one solution to the numerical-symbolic interface (physics.ins-det, 2007)
3. score=0.8256 | The Mathematics (math.HO, 2007)
4. score=0.8170 | Modeling the field of laser welding melt pool by RBFNN (physics.comp-ph, 2007)
5. score=0.8146 | Why should anyone care about computing with anyons? (quant-ph, 2007)

Фільтр A: reinforcement learning, cs.LG, з 2021 року
Результатів немає, бо локальна підвибірка містить лише статті 2007 року.

Фільтр B: старіші статті до 2015 року
1. score=0.8565 | Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa (cs.MA, 2007)
2. score=0.8369 | Architecture for Pseudo Acausal Evolvable Embedded Systems (cs.NE, 2007)
3. score=0.8360 | Introduction to Phase Transitions in Random Optimization Problems (cond-mat.stat-mech, 2007)
4. score=0.8223 | Why only few are so successful ? (physics.pop-ph, 2007)
5. score=0.8179 | Misere quotients for impartial games: Supplementary material (math.CO, 2007)

Локальне порівняння метрик
cosine similarity
1. Capturing knots in polymers
2. Symbolic sensors : one solution to the numerical-symbolic interface
3. The Mathematics
4. Modeling the field of laser welding melt pool by RBFNN
5. Python for Education: Computational Methods for Nonlinear Systems
dot product
Той самий top-5, що й cosine similarity.
L2-distance
Той самий top-5, але з мінімальною L2-відстанню.
```

### `scripts/05_chunking.py`

```text
Fixed-size chunks: 117
Semantic chunks: 122
arxiv-chunks-fixed: 117 векторів
arxiv-chunks-semantic: 122 векторів

Запит: neural networks for image recognition
Індекс: arxiv-chunks-fixed
1. CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei
2. The Color Magnitude Distribution of Field Galaxies to z~3
3. CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei
4. Probing Inward Motions in Starless Cores Using The HCN J = 1-0
5. Geochemistry of U and Th...
Індекс: arxiv-chunks-semantic
1. CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei
2. Geochemistry of U and Th...
3. Probing Inward Motions in Starless Cores Using The HCN J = 1-0
4. Sensitivity of solar off-limb line profiles...
5. CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei
```

### `scripts/06_hybrid_search.py`

```text
Запит: BERT fine-tuning
BM25 top-5
1. A New Measure of Fine Tuning
2. The NMSSM Solution to the Fine-Tuning Problem
3. Fine-Tuning in Brane-antibrane Inflation
4. Natural SUSY Dark Matter
5. Conformal dynamics in gauge theories via non-perturbative renormalization group
Vector top-5
1. Misere quotients for impartial games: Supplementary material
2. Introduction to Phase Transitions in Random Optimization Problems
3. Abstract Convexity and Cone-Vexing Abstractions
4. The Compositions of the Differential Operations and Gateaux Directional Derivative
5. Experimental local realism tests without fair sampling assumption
Hybrid RRF top-5 (k=60)
1. A New Measure of Fine Tuning
2. Misere quotients for impartial games: Supplementary material
3. The NMSSM Solution to the Fine-Tuning Problem
4. Introduction to Phase Transitions in Random Optimization Problems
5. Fine-Tuning in Brane-antibrane Inflation

Запит: Yann LeCun convolutional networks
Hybrid top-1: Optimization in Gradient Networks

Запит: making computers understand human emotions from text
Hybrid top-1: On the Development of Text Input Method - Lessons Learned
```
