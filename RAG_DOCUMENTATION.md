# RAG (Retrieval-Augmented Generation) — Complete Guide

A reference for this project and for RAG in general. Diagrams are Mermaid (render on GitHub, or in VS Code via *Markdown Preview Mermaid Support*).

## Table of contents

1. [What is RAG and why use it](#1-what-is-rag-and-why-use-it)
2. [Architecture overview](#2-architecture-overview)
3. [This project's stack and files](#3-this-projects-stack-and-files)
4. [Ingestion pipeline](#4-ingestion-pipeline)
5. [Chunking](#5-chunking)
6. [Embeddings and dimensions](#6-embeddings-and-dimensions)
7. [Vector storage](#7-vector-storage)
8. [Retrieval pipeline](#8-retrieval-pipeline)
9. [Search alternatives](#9-search-alternatives)
10. [BM25](#10-bm25)
11. [Hybrid search and rank fusion](#11-hybrid-search-and-rank-fusion)
12. [Reranking](#12-reranking)
13. [Generation](#13-generation)
14. [Conversational RAG](#14-conversational-rag-history-aware)
15. [Evaluation](#15-evaluation)
16. [Common problems and fixes](#16-common-problems-and-fixes)
17. [Glossary](#17-glossary)

---

## 1. What is RAG and why use it

An LLM only knows what was in its training data. It does not know your private documents, and it can hallucinate. **RAG** fixes this by *retrieving* relevant text from your own data at question time and putting it into the prompt, so the LLM *generates* an answer grounded in that text.

| Without RAG | With RAG |
|---|---|
| Answers from frozen training memory | Answers from your documents |
| Cannot cite sources | Can cite the chunk and file |
| Hallucinates on unknown topics | Can say "I don't know from the documents" |
| Updating knowledge means retraining | Updating knowledge means re-ingesting files |

**RAG vs fine-tuning:** RAG injects *knowledge* at query time (cheap, updatable, citable). Fine-tuning changes *behavior or style* (expensive, static). Most "chat with my docs" problems need RAG, not fine-tuning.

---

## 2. Architecture overview

RAG has two phases. **Ingestion** is offline and runs once per document update. **Retrieval and generation** is online and runs for every question.

```mermaid
flowchart LR
    subgraph OFFLINE["OFFLINE: Ingestion (run once / on updates)"]
        direction LR
        A[Raw documents<br/>txt, pdf, html] --> B[Load]
        B --> C[Clean + add metadata]
        C --> D[Chunk / split]
        D --> E[Embed<br/>text to vector]
        E --> F[(Vector store<br/>+ optional BM25 index)]
    end

    subgraph ONLINE["ONLINE: Query time (every question)"]
        direction LR
        Q[User question] --> QE[Embed query]
        QE --> R[Retrieve top-k]
        R --> RR[Rerank<br/>optional]
        RR --> P[Build prompt<br/>question + context]
        P --> L[LLM]
        L --> ANS[Grounded answer<br/>+ sources]
    end

    F -. search .-> R
```

### Sequence of one question

```mermaid
sequenceDiagram
    participant U as User
    participant App as RAG app
    participant Emb as Embedding model
    participant VS as Vector store
    participant LLM as LLM (Ollama / Gemini)

    U->>App: "When was the first operational Dragon launched?"
    App->>Emb: embed(question)
    Emb-->>App: 384-dim vector
    App->>VS: nearest neighbours (k=5, threshold=0.3)
    VS-->>App: top chunks + scores
    App->>App: build prompt (rules + question + context)
    App->>LLM: invoke(messages)
    LLM-->>App: answer using only the context
    App-->>U: answer (or "I don't know from the documents")
```

---

## 3. This project's stack and files

| Concern | What this project uses | Where |
|---|---|---|
| Loader | `DirectoryLoader` + `TextLoader` (`docs/*.txt`) | `1_ingestion_pipeline.py` |
| Splitter | `CharacterTextSplitter`, `chunk_size=800`, `chunk_overlap=0` | `1_ingestion_pipeline.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384 dims, CPU) | `1_ingestion_pipeline.py` |
| Vector store | Chroma, persisted at `db/chroma_db`, cosine (HNSW) | `1_ingestion_pipeline.py` |
| Retriever | `similarity_score_threshold`, `k=5`, `score_threshold=0.3` | `2_retrival_pipeline.py` |
| Generator | Ollama (`gemma4`; `qwen2.5-coder:7b` in file 4) | `3_rag_with_llm.py` |
| History-aware chat | Question rewriting, then retrieval (`k=10`) | `4_history_aware_generation.py` |
| Chunking experiments | Character, Recursive, Semantic, agentic | `5_chunking technique.ipynb` |
| Retrieval experiments | Similarity, MMR, threshold | `6_retrival_techniques.ipynb` |
| Multi-query | LLM generates query variants | `7_multi_query_retrival.ipynb` |
| Rank fusion | Reciprocal Rank Fusion | `8_reciprocal_rank_fussion.ipynb` |
| Hybrid search | Vector + keyword | `9_hybrid_search.ipynb` |

```mermaid
flowchart TB
    subgraph Files
        F1[1_ingestion_pipeline.py]
        F2[2_retrival_pipeline.py]
        F3[3_rag_with_llm.py]
        F4[4_history_aware_generation.py]
        N5[5 chunking notebook]
        N6[6 retrieval techniques]
        N7[7 multi-query]
        N8[8 RRF]
        N9[9 hybrid]
    end
    DOCS[(docs/*.txt)] --> F1 --> DB[(db/chroma_db)]
    DB --> F2 --> F3 --> F4
    DB --> N6 --> N7 --> N8 --> N9
    N5 -.improves.-> F1
```

---

## 4. Ingestion pipeline

Goal: turn raw files into searchable vectors. Implemented in `1_ingestion_pipeline.py`.

```mermaid
flowchart TD
    S([Start]) --> L1{docs/ folder exists?}
    L1 -- no --> E1[/FileNotFoundError/]
    L1 -- yes --> L2[DirectoryLoader glob *.txt<br/>TextLoader reads each file]
    L2 --> L3{Any documents?}
    L3 -- no --> E2[/FileNotFoundError/]
    L3 -- yes --> D[Document objects<br/>page_content + metadata.source]
    D --> SP[CharacterTextSplitter<br/>chunk_size=800, overlap=0]
    SP --> CH[Chunks<br/>each keeps source metadata]
    CH --> EM[HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2 on CPU]
    EM --> V[384-dim vector per chunk]
    V --> ST[(Chroma.from_documents<br/>persist db/chroma_db<br/>hnsw:space = cosine)]
    ST --> Z([Done])
```

### Step by step

| # | Step | What happens | Output |
|---|---|---|---|
| 1 | **Load** | Read files from disk. Loaders exist for txt, PDF, DOCX, HTML, CSV, web pages, Notion and more. | `Document(page_content, metadata)` |
| 2 | **Clean** | Remove boilerplate, headers and footers, duplicate text, and bad encoding. (Not in this project yet.) | Cleaner text |
| 3 | **Enrich metadata** | Add source, page, date, section, author, ACL tags. This enables filtering later. | Metadata dict |
| 4 | **Chunk** | Split long documents into small pieces (see [section 5](#5-chunking)). | List of chunks |
| 5 | **Embed** | A neural model converts each chunk to a vector (see [section 6](#6-embeddings-and-dimensions)). | N vectors of dimension d |
| 6 | **Index and store** | Save vectors, text, and metadata in a vector DB, with an ANN index such as HNSW. | Persisted DB |

**Important rule:** the **same embedding model** must be used at ingestion and at query time. If you change the model, re-ingest everything. Vectors from different models are not comparable.

### What a stored record looks like

```
id        : 8f3a...
embedding : [0.021, -0.113, 0.058, ... 384 numbers]
document  : "SpaceX launched the first operational Dragon ... "
metadata  : {"source": "docs/SpaceX.txt"}
```

---

## 5. Chunking

### Why chunk at all

1. Embedding models have a maximum input length (MiniLM truncates at about 256 word-pieces).
2. One vector for a whole 50-page document is a blurry average, so precise matches are lost.
3. The LLM context window is limited and costs money, so send only the relevant parts.

### Chunking parameters

| Parameter | Meaning | Typical values | Effect |
|---|---|---|---|
| `chunk_size` | Maximum size of each chunk (characters, or tokens if a token-based splitter) | 200 to 1500 chars (about 50 to 400 tokens) | **Small** gives precise retrieval but loses context. **Large** keeps context but is noisy and dilutes the embedding. |
| `chunk_overlap` | Amount repeated between consecutive chunks | 10 to 20% of `chunk_size` | Prevents a sentence or idea from being cut in half at a boundary. **0** (this project) risks lost context. |
| `separator(s)` | Where the splitter prefers to cut | `"\n\n"`, `"\n"`, `" "`, `""` | Cutting at natural boundaries preserves meaning. |
| `length_function` | How size is measured | `len` or a tokenizer | Use tokens when you care about model limits. |
| `k` (retrieval) | How many chunks to fetch | 3 to 10 | Related: chunk size times k equals the context you send. |

Rule of thumb: **`chunk_size * k` must fit in the LLM context** with room left over for the question and the answer.

**Overlap illustration** (`chunk_size=40`, `overlap=10`):

```
Text:   The quick brown fox jumps over the lazy dog near the river bank.
Chunk1: [The quick brown fox jumps over the lazy]
Chunk2:                         [the lazy dog near the river bank.]
                                 ^^^^^^^^ overlap carries context across the cut
```

### Chunking techniques with examples

Use this sample text for all examples:

```
# Dragon Spacecraft
SpaceX built Dragon to carry cargo and crew. The first operational flight was in 2020.

# Falcon 9
Falcon 9 is a reusable rocket. It first landed an orbital booster in 2015.
```

#### 1. Fixed-size / Character splitting (**used in this project**)
Cut every N characters (or at a single separator such as `\n\n`). Fast and simple, but can cut mid-sentence.

```python
from langchain_text_splitters import CharacterTextSplitter
splitter = CharacterTextSplitter(separator="\n\n", chunk_size=800, chunk_overlap=0)
chunks = splitter.split_documents(documents)
```
Result: a chunk may end mid-sentence like `"...The first operational fl"`.

> **Heads-up:** `CharacterTextSplitter` splits on one separator (default `"\n\n"`) and only then merges pieces up to `chunk_size`. A paragraph longer than `chunk_size` stays **un-split**. If your `.txt` files have few blank lines, you will get chunks bigger than 800.

#### 2. Recursive character splitting (best general default)
Tries separators in order (`\n\n`, `\n`, `. `, ` `, `""`) and recurses until pieces fit. It keeps paragraphs, then sentences, then words together.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=75)
```
Result: `["# Dragon Spacecraft\nSpaceX built Dragon ... 2020.", "# Falcon 9\nFalcon 9 is ... 2015."]`

#### 3. Sentence-based splitting
Split on sentence boundaries (NLTK / spaCy), then group N sentences per chunk. Good for prose and Q&A.

```python
from langchain_text_splitters import NLTKTextSplitter
splitter = NLTKTextSplitter(chunk_size=300)
```

#### 4. Token-based splitting
Measure chunk size in model tokens, so it never exceeds the embedding or LLM limit.

```python
from langchain_text_splitters import TokenTextSplitter
splitter = TokenTextSplitter(chunk_size=200, chunk_overlap=20)
```

#### 5. Document-structure splitting (Markdown / HTML / code)
Split on headers or code syntax and keep the header as metadata.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title")])
```
Result: chunk 1 has `metadata={"title": "Dragon Spacecraft"}` and chunk 2 has `{"title": "Falcon 9"}`.
Language-aware: `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` splits at function and class boundaries.

#### 6. Semantic chunking (in `5_chunking technique.ipynb`)
Embed each sentence, then start a new chunk where the similarity between neighbours drops (a topic change).

```python
from langchain_experimental.text_splitter import SemanticChunker
splitter = SemanticChunker(embedding_model, breakpoint_threshold_type="percentile")
```
Pros: topic-coherent chunks. Cons: slower (embeds everything twice), and the size is variable.

```mermaid
flowchart LR
    T[Sentences s1..s8] --> E[Embed each]
    E --> D[Distance between s_i and s_i+1]
    D --> B{Distance above<br/>threshold?}
    B -- yes --> N[Start new chunk]
    B -- no --> K[Keep in same chunk]
```

#### 7. Agentic / LLM-based chunking (in the notebook, uses Gemini)
Ask an LLM to decide where the logical boundaries are, or to rewrite each section as a standalone proposition. This is the highest quality and the most expensive, so use it for small, high-value corpora.

#### 8. Parent-document (small-to-big) retrieval
Embed **small** chunks for precise matching, but return the **larger parent** chunk or section to the LLM for full context.

```mermaid
flowchart LR
    DOC[Document] --> P[Parent chunks ~2000 chars]
    P --> C[Child chunks ~300 chars]
    C --> EMB[(Embed + index children)]
    Q[Query] --> EMB --> HIT[Matched child]
    HIT --> MAP[Look up its parent] --> LLM[Send parent to LLM]
```

#### 9. Sliding window / sentence-window
Embed one sentence, but at retrieval expand to include the `±n` neighbouring sentences.

#### 10. Contextual chunking
Prepend a short LLM-generated summary ("This chunk is from the SpaceX doc, section on Dragon...") to each chunk before embedding. Anthropic reported large retrieval gains from this approach.

### Choosing a technique

| Content | Recommended |
|---|---|
| General text, unknown structure | Recursive, 500 to 1000 chars, 10 to 20% overlap |
| Markdown, docs, wikis | Header-based, then recursive inside sections |
| Source code | Language-aware splitter |
| Legal, medical, high-stakes | Semantic or parent-document |
| Q&A, FAQ | One Q&A pair per chunk |
| Tables / PDFs | Layout-aware parser first (Unstructured, Docling, LlamaParse) |

---

## 6. Embeddings and dimensions

### What is an embedding

An embedding is a list of numbers (a **vector**) that represents the *meaning* of a text. Texts with similar meaning land close together in vector space, even if they share no words.

```
"first Dragon launch"       -> [0.21, -0.40, 0.07, ...]  \  close together
"initial Dragon spaceflight"-> [0.19, -0.38, 0.10, ...]  /
"chocolate cake recipe"     -> [-0.55, 0.12, 0.61, ...]     far away
```

```mermaid
flowchart LR
    T["text chunk"] --> TOK[Tokenizer] --> NN[Transformer encoder] --> POOL[Mean pooling] --> NORM[Normalize] --> V["vector<br/>[0.02, -0.11, ... d numbers]"]
```

### What is "dimension"

The **dimension** (`d`) is the length of that vector, meaning how many numbers describe each text. This project's `all-MiniLM-L6-v2` produces **384 dimensions**.

| Higher dimension | Lower dimension |
|---|---|
| Captures more nuance | Less nuance |
| More memory (`N * d * 4 bytes` for float32) | Smaller index |
| Slower search | Faster search |
| Usually better accuracy | Usually slightly worse |

**Storage math:** 1,000,000 chunks x 384 dims x 4 bytes is about **1.5 GB**. At 1536 dims it is about **6 GB**, and at 3072 dims about **12 GB**.

**Constraints:**
- The vector store's dimension is fixed by the first insert. You cannot mix 384-d and 768-d vectors in one collection.
- Query and document vectors must come from the **same model** (same `d`).
- **Matryoshka** models (OpenAI `text-embedding-3`, Nomic, Jina v3) let you truncate vectors, for example 3072 to 512, with small quality loss.
- **Quantization** (int8 or binary) shrinks storage 4x to 32x.

### Similarity metrics

| Metric | Formula idea | Notes |
|---|---|---|
| **Cosine similarity** (used here, `hnsw:space: cosine`) | Angle between vectors, ignores length | Standard for text. Range -1..1 |
| **Dot product / inner product** (`ip`) | Angle and length | Same as cosine if vectors are normalized. Fastest |
| **Euclidean / L2** (`l2`) | Straight-line distance | Sensitive to magnitude |

> Note: in `2_retrival_pipeline.py` there is a stray comment `# "12","ip"`. The valid Chroma values are `"l2"` (lowercase L, not the digit 12), `"ip"`, `"cosine"`.
> `score_threshold=0.3` in LangChain's relevance score is on a 0 to 1 scale, where higher means more similar.

### Embedding model options (alternatives to MiniLM)

| Model | Dim | Hosted | Notes |
|---|---|---|---|
| **all-MiniLM-L6-v2** (current) | 384 | Local | Tiny, fast on CPU, 256-token limit. Great for learning, average quality |
| all-mpnet-base-v2 | 768 | Local | Better quality than MiniLM, slower |
| **BAAI/bge-small / base / large-en-v1.5** | 384 / 768 / 1024 | Local | Strong open-source choice |
| **intfloat/e5-base / large / multilingual-e5** | 768 / 1024 | Local | Needs `query:` and `passage:` prefixes |
| **nomic-embed-text** | 768 | Local (Ollama) | Long context (8k). Easy: `ollama pull nomic-embed-text` |
| mxbai-embed-large | 1024 | Local (Ollama) | High quality |
| **Qwen3-Embedding** / gte-Qwen | 1024 to 4096 | Local | Top of MTEB leaderboard class |
| OpenAI `text-embedding-3-small / large` | 1536 / 3072 | API | Matryoshka, paid |
| Google `gemini-embedding` / `text-embedding-004` | 768 to 3072 | API | You already use Gemini in notebooks |
| Cohere `embed-v3 / v4` | 1024 | API | Multilingual, strong |
| Voyage AI `voyage-3` | 1024 | API | Strong for retrieval and code |
| **Sparse**: BM25, SPLADE | vocab-size | Local | Keyword or learned-sparse (see [section 10](#10-bm25)) |
| **Multi-vector**: ColBERT / ColPali | per-token | Local | Late interaction, higher accuracy, bigger index |

**How to choose:** check the **MTEB leaderboard** for retrieval scores, then weigh language support, max tokens, dimension (cost), license, and local-versus-API (privacy).

Swapping the model in this project (remember to **delete `db/chroma_db` and re-ingest**):

```python
# Local, better quality
HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5",
                      encode_kwargs={"normalize_embeddings": True})

# Via Ollama
from langchain_ollama import OllamaEmbeddings
OllamaEmbeddings(model="nomic-embed-text")
```

---

## 7. Vector storage

A vector store holds embeddings and answers: *"which stored vectors are nearest to this query vector?"*

### How fast search works (ANN indexes)

Exact (brute-force) search compares the query to every vector, which is O(N). **Approximate Nearest Neighbour (ANN)** indexes trade a little recall for a huge speed-up.

| Index | Idea | Trade-off |
|---|---|---|
| **Flat** | Compare against everything | 100% accurate, slow at scale |
| **HNSW** (Chroma default) | Multi-layer graph; hop towards the query | Fast and high recall, high RAM |
| **IVF** | Cluster vectors, search the nearest clusters only | Lower RAM, needs training |
| **PQ / SQ** | Compress vectors | Small memory, some accuracy loss |
| **DiskANN** | Graph index on SSD | Billion scale on one box |

```mermaid
flowchart TD
    Q[Query vector] --> L2[Top layer: few nodes, long jumps]
    L2 --> L1[Middle layer: more nodes]
    L1 --> L0[Bottom layer: all vectors, fine search]
    L0 --> R[Top-k nearest neighbours]
```

### Vector store comparison

| Store | Type | Best for | Hybrid / BM25 | Notes |
|---|---|---|---|---|
| **Chroma** (current) | Embedded / local server | Prototypes, learning, small apps | Limited | Easiest, file-based persistence |
| **FAISS** | Library (Meta) | Fast in-process, research | No (vectors only) | No metadata filtering or server; save and load to disk |
| **Qdrant** | DB, open source or cloud | Production, filtering | Yes (sparse and dense) | Rust, very fast filters |
| **Weaviate** | DB, open source or cloud | Hybrid, modules | Yes (BM25 + vector) | GraphQL API |
| **Milvus / Zilliz** | Distributed DB | Billions of vectors | Yes | Heavy to run |
| **pgvector** (Postgres) | Extension | Already on Postgres | With Postgres FTS | One DB for everything, SQL joins |
| **Pinecone** | Managed SaaS | Zero ops | Yes (sparse-dense) | Paid |
| **Elasticsearch / OpenSearch** | Search engine | BM25 + vectors in one | **Best-in-class BM25** | Mature, heavy |
| **MongoDB Atlas Vector Search** | Managed | Already on Mongo | Yes | |
| **LanceDB** | Embedded | Local, columnar, multimodal | Yes | Serverless-style |
| **Redis** | In-memory | Low latency | Yes | Needs RAM |
| **SQLite-vec / DuckDB-VSS** | Embedded | Tiny local apps | No | Very light |

**Selection guide:**
- Learning or prototype: **Chroma or FAISS**.
- Production with filters and hybrid search: **Qdrant, Weaviate, or Elasticsearch**.
- Already have Postgres: **pgvector**.
- No ops team: **Pinecone**.
- Giant scale: **Milvus**.

### Metadata filtering

Store metadata with each chunk to narrow the search *before or during* the vector search:

```python
retriever = db.as_retriever(search_kwargs={"k": 5, "filter": {"source": "docs/SpaceX.txt"}})
```

---

## 8. Retrieval pipeline

Goal: given a question, find the best chunks. Implemented in `2_retrival_pipeline.py`.

```mermaid
flowchart TD
    Q["User query<br/>when was the first Dragon launched?"] --> EMB["Embed query<br/>same model (MiniLM)"]
    EMB --> QV["Query vector (384-d)"]
    QV --> ANN[("Chroma HNSW<br/>cosine search")]
    ANN --> CAND["Candidates + similarity scores"]
    CAND --> TH{"score >= 0.3 ?"}
    TH -- no --> DROP[Discard weak match]
    TH -- yes --> TOPK["Keep top k = 5"]
    TOPK --> OUT["relevant_docs<br/>(page_content + metadata)"]
```

| Step | What happens | Setting in this project |
|---|---|---|
| 1. Load DB | Open the persisted Chroma with the **same embedding model** | `persist_directory="db/chroma_db"` |
| 2. Embed query | Query text becomes a 384-d vector | MiniLM, CPU |
| 3. Search | ANN finds the nearest chunks | cosine |
| 4. Filter | Drop chunks below the threshold | `score_threshold=0.3` |
| 5. Limit | Keep the top results | `k=5` |
| 6. Return | `Document` list for the prompt | `retriever.invoke(query)` |

### Retriever `search_type` options (LangChain)

| `search_type` | Behavior | When to use |
|---|---|---|
| `"similarity"` | Top-k by distance | Default |
| `"similarity_score_threshold"` (current) | Top-k but drop below the threshold | Avoid irrelevant context and enable "I don't know" |
| `"mmr"` (Maximal Marginal Relevance) | Balances relevance and diversity (`fetch_k`, `lambda_mult`) | Avoids 5 near-duplicate chunks |

Tuning guide:
- Too many irrelevant chunks: raise `score_threshold`, lower `k`.
- Answers missing information: raise `k`, lower the threshold, increase chunk overlap, add reranking.
- Returns nothing: threshold too high, or the question is phrased very differently from the text (try multi-query or hybrid).

---

## 9. Search alternatives

Dense vector search is not the only option. Each strategy has different strengths.

```mermaid
flowchart TD
    ROOT[Retrieval strategies]
    ROOT --> A[Lexical / keyword]
    ROOT --> B[Semantic / dense]
    ROOT --> C[Combined]
    ROOT --> D[Query transformation]
    ROOT --> E[Structure aware]
    A --> A1[BM25 / TF-IDF]
    B --> B1[Similarity top-k]
    B --> B2[MMR]
    B --> B3[Score threshold]
    B --> B4[Sparse learned: SPLADE]
    B --> B5[Late interaction: ColBERT]
    C --> C1[Hybrid: BM25 + vector]
    C --> C2[Rank fusion: RRF]
    C --> C3[Rerank: cross-encoder]
    D --> D1[Multi-query]
    D --> D2[HyDE]
    D --> D3[Step-back]
    D --> D4[Query decomposition]
    D --> D5[History-aware rewrite]
    E --> E1[Parent document]
    E --> E2[Metadata self-query]
    E --> E3[Graph RAG]
    E --> E4[SQL / text-to-SQL]
```

| Technique | How it works | Strength | Weakness | In this repo |
|---|---|---|---|---|
| **Similarity (top-k)** | Nearest vectors | Simple, semantic | Duplicates, misses exact terms | file 2, notebook 6 |
| **Score threshold** | Top-k above a minimum | Filters noise | Threshold needs tuning | file 2 |
| **MMR** | Pick results that are relevant **and** different | Diverse context | Slightly slower | notebook 6 |
| **BM25 keyword** | Term-frequency scoring | Exact names, IDs, rare words | No synonyms | notebook 9 |
| **Hybrid** | BM25 + vector, fused | Best of both | More moving parts | notebook 9 |
| **Reciprocal Rank Fusion** | Merge ranked lists by rank | No score normalization needed | Ignores score magnitude | notebook 8 |
| **Multi-query** | LLM writes N paraphrases, search all, merge | Handles vague wording | N times more searches, plus an LLM call | notebook 7 |
| **HyDE** | LLM writes a *hypothetical answer*, embed that instead of the question | Bridges the question-to-answer gap | Can hallucinate the seed | — |
| **Step-back prompting** | Ask a broader question first | Retrieves background context | Extra LLM call | — |
| **Query decomposition** | Split a complex question into sub-questions | Multi-hop questions | Latency | — |
| **History-aware rewrite** | Rewrite "what about its price?" into a standalone question | Needed for chat | Extra LLM call | file 4 |
| **Self-query / metadata filter** | LLM turns the question into a query plus filters (`year>2020`) | Precise scoping | Needs good metadata | — |
| **Parent-document** | Match small, return big | Precision plus context | More storage | — |
| **Reranking** | Re-score the top-N with a stronger model | Large precision boost | Latency and cost | see section 12 |
| **ColBERT / late interaction** | Per-token vectors, MaxSim scoring | Very accurate | Large index | — |
| **SPLADE (learned sparse)** | Neural keyword expansion | Keyword-like but semantic | Needs special index | — |
| **Graph RAG** | Build a knowledge graph of entities and relations, traverse it | Global and multi-hop questions | Expensive to build | — |
| **Agentic / iterative RAG** | The LLM decides when and what to search, loops until satisfied | Complex research | Slow, hard to control | — |
| **Text-to-SQL** | LLM writes SQL for structured data | Exact aggregates | Schema risk | — |

### Multi-query flow (notebook 7)

```mermaid
flowchart LR
    Q[Original question] --> LLM[LLM: generate 3 to 5 variants]
    LLM --> V1[Variant 1] & V2[Variant 2] & V3[Variant 3]
    V1 --> S1[Search] --> L1[List 1]
    V2 --> S2[Search] --> L2[List 2]
    V3 --> S3[Search] --> L3[List 3]
    L1 & L2 & L3 --> F[Merge + de-duplicate<br/>or RRF]
    F --> TOP[Final top-k]
```

### HyDE flow

```mermaid
flowchart LR
    Q[Question] --> LLM[LLM writes a fake but plausible answer]
    LLM --> E[Embed the fake answer]
    E --> S[Vector search]
    S --> R[Real chunks that resemble the answer]
```

---

## 10. BM25

**BM25** (Best Matching 25) is the classic keyword ranking function used by Elasticsearch, Lucene, and most search engines. It scores a document by how often the query terms appear in it, adjusted for how rare each term is and for document length. No neural network or embeddings are involved.

```
score(D, Q) = sum over each query term t of:
      IDF(t) * ( f(t,D) * (k1 + 1) ) / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )
```

| Symbol | Meaning |
|---|---|
| `f(t,D)` | How many times term `t` appears in document `D` (term frequency) |
| `IDF(t)` | Inverse document frequency: rare words score higher, so "the" is about 0 and "Starship" is high |
| `k1` (about 1.2 to 2.0) | Term-frequency saturation: the 10th occurrence adds less than the 1st |
| `b` (about 0.75) | Length normalization: stops long documents winning just because they are long |
| `\|D\|`, `avgdl` | Document length and average document length |

### BM25 vs vector search

| | BM25 | Dense vectors |
|---|---|---|
| Matches | **Exact words** | **Meaning** |
| "automobile" finds "car"? | No | Yes |
| Finds `ERR_4021`, product SKUs, names | Yes | Often fails |
| Needs a model or GPU? | No | Yes |
| Index | Inverted index (tiny) | Vector index (large) |
| Explainable | Yes | No |
| Typical failure | Vocabulary mismatch | Misses rare identifiers |

### Code

```python
from langchain_community.retrievers import BM25Retriever   # pip install rank_bm25
bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 5
docs = bm25.invoke("Dragon spacecraft 2020")
```

---

## 11. Hybrid search and rank fusion

**Hybrid search** runs BM25 (keyword) and vector (semantic) **in parallel** and merges the results. It is the most reliable single upgrade to a basic RAG system.

```mermaid
flowchart TD
    Q[Query] --> V[Dense vector search<br/>top 20]
    Q --> B[BM25 keyword search<br/>top 20]
    V --> LV["Ranked list A<br/>d3, d1, d7, d2"]
    B --> LB["Ranked list B<br/>d1, d9, d3, d4"]
    LV --> F[Fusion<br/>RRF or weighted]
    LB --> F
    F --> M["Merged ranking<br/>d1, d3, d9, d7 ..."]
    M --> RR[Optional: rerank]
    RR --> OUT[Top k to LLM]
```

### Fusion methods

**1. Reciprocal Rank Fusion (RRF)** (notebook 8). It uses only the **rank**, not the raw scores. That matters because BM25 scores and cosine scores are on different scales.

```
RRF_score(d) = sum over each ranked list of   1 / (k + rank_in_that_list(d))      (k is usually 60)
```

Worked example (`k=60`):

| Doc | Rank in vector list | Rank in BM25 list | RRF score |
|---|---|---|---|
| d1 | 2 | 1 | 1/62 + 1/61 = **0.0325** |
| d3 | 1 | 3 | 1/61 + 1/63 = **0.0323** |
| d9 | - | 2 | 1/62 = 0.0161 |
| d7 | 3 | - | 1/63 = 0.0159 |

A document that appears in **both** lists is boosted, so d1 wins even though it was not first in the vector list.

```python
def rrf(result_lists, k=60):
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc.page_content
            docs[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]
```

**2. Weighted score fusion.** Normalize the scores to 0..1 (min-max), then `final = a * vector + (1 - a) * bm25`. It is tunable, but sensitive to normalization.

**3. LangChain `EnsembleRetriever`** (uses weighted RRF):

```python
from langchain.retrievers import EnsembleRetriever
hybrid = EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.4, 0.6])
```

### When hybrid helps most

- Queries containing names, codes, acronyms, or version numbers (`"Falcon 9 Block 5"`).
- Domain jargon that the embedding model has not seen.
- Mixed query styles (some keyword-like, some natural language).

---

## 12. Reranking

First-stage retrieval (vector or BM25) is **fast but coarse**. It has to scan millions of chunks, so it encodes the query and each chunk **separately**. A **reranker** takes only the top candidates (say 20 to 50) and scores each *(query, chunk)* pair **together**, which is much more accurate but too slow to run on the whole corpus.

```mermaid
flowchart LR
    Q[Query] --> R1[Stage 1: retrieve<br/>vector / hybrid<br/>fast, top 50]
    R1 --> R2[Stage 2: rerank<br/>cross-encoder scores<br/>query + chunk together]
    R2 --> TOP[Top 3 to 5]
    TOP --> LLM[LLM]
```

### Bi-encoder vs cross-encoder

```mermaid
flowchart TB
    subgraph BI["Bi-encoder (stage 1: embeddings)"]
        direction LR
        bq[Query] --> be1[Encoder] --> bv1[vector]
        bd[Chunk] --> be2[Encoder] --> bv2[vector]
        bv1 & bv2 --> cos[cosine]
    end
    subgraph CROSS["Cross-encoder (stage 2: reranker)"]
        direction LR
        cq["[Query] + [Chunk]"] --> ce[One encoder sees both] --> sc[relevance score]
    end
```

| | Bi-encoder | Cross-encoder (reranker) |
|---|---|---|
| Speed | Very fast, vectors precomputed | Slow, one forward pass per pair |
| Accuracy | Good | Better |
| Use for | Searching the full corpus | Re-ordering the top 20 to 100 |

### Reranker options

| Reranker | Type | Notes |
|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder | Small, CPU-friendly, a good start |
| `BAAI/bge-reranker-base / large / v2-m3` | Local | Strong, multilingual (v2-m3) |
| **Cohere Rerank** (`rerank-v3.5`) | API | Easy, high quality |
| Voyage `rerank-2` / Jina Reranker | API / local | Good quality |
| **ColBERT** (late interaction) | Local | Between a bi-encoder and a cross-encoder |
| **LLM-as-reranker** (RankGPT style) | LLM | Flexible but slow and costly |
| Flashrank | Local, tiny | Very fast ONNX rerankers |

### Code (local cross-encoder)

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

candidates = db.similarity_search(query, k=20)             # stage 1: get 20
scores = reranker.predict([(query, d.page_content) for d in candidates])
reranked = [d for _, d in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)][:5]
```

**Typical production recipe:** hybrid search (BM25 + vector, fused with RRF) for the top 30 to 50, then a cross-encoder rerank down to the top 3 to 5, then the LLM.

---

## 13. Generation

Implemented in `3_rag_with_llm.py`.

```mermaid
flowchart LR
    DOCS[Retrieved chunks] --> JOIN[Join into CONTEXT]
    QN[User question] --> PROMPT
    JOIN --> PROMPT["Prompt template<br/>Rules: use ONLY context<br/>QUESTION + CONTEXT"]
    SYS[System message] --> MSGS
    PROMPT --> MSGS[SystemMessage + HumanMessage]
    MSGS --> LLM[ChatOllama<br/>local model]
    LLM --> ANS[Answer]
```

Key prompt design points (as used in this project):
- Tell the model to use **only the provided context**.
- Give an explicit fallback: *"If the answer is missing, say 'I don't know from the documents'"*. This reduces hallucinations.
- Put the **question and context** clearly separated.

Improvements to consider:
- Ask the model to **cite sources** (include `metadata["source"]` next to each chunk in the context).
- Order chunks sensibly. Models attend best to the **start and end** of long contexts (the "lost in the middle" effect).
- Set `temperature=0` for factual answers.
- Use **streaming** for better UX.
- Use `SystemMessage` for the rules rather than placing everything in the `HumanMessage`.

Alternative generators: Ollama (local, current), OpenAI, Gemini (used in notebooks), Anthropic Claude, vLLM or llama.cpp servers, Groq.

---

## 14. Conversational RAG (history-aware)

Implemented in `4_history_aware_generation.py`. A follow-up like *"what about its price?"* cannot be searched on its own, because the retriever has no memory. The fix is to **rewrite** it into a standalone question first.

```mermaid
flowchart TD
    U[New user question] --> H{Chat history empty?}
    H -- yes --> SQ[Use question as is]
    H -- no --> RW["LLM rewrite<br/>history + new question to standalone question"]
    RW --> SQ
    SQ --> RET["Retrieve k=10 chunks"]
    RET --> GEN[LLM answers from context]
    GEN --> A[Answer]
    A --> UP["Append question and answer to chat_history"]
    UP --> U
```

Example:

```
User : Who founded SpaceX?                     -> searched as is
User : When was it founded?                    -> rewritten: "When was SpaceX founded?"
```

---

## 15. Evaluation

You cannot improve what you do not measure. Evaluate **retrieval** and **generation** separately.

| Layer | Metric | Meaning |
|---|---|---|
| Retrieval | **Recall@k** | Is the right chunk in the top k? |
| Retrieval | **Precision@k** | What share of the top k is relevant? |
| Retrieval | **MRR** | How high is the first correct chunk ranked? |
| Retrieval | **nDCG** | Ranking quality with graded relevance |
| Generation | **Faithfulness / groundedness** | Is the answer supported by the context? |
| Generation | **Answer relevance** | Does it answer the question? |
| Generation | **Context precision / recall** | Was the context useful and complete? |

Tools: **RAGAS**, **TruLens**, **DeepEval**, **LangSmith**, **Phoenix**. Start with a small "golden set" of 20 to 50 question/expected-source pairs and re-run it after every change (chunk size, model, k, reranker).

---

## 16. Common problems and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Answer is wrong but the context looks right | Weak LLM or prompt | Better prompt, `temperature=0`, bigger model |
| Right info exists but is not retrieved | Chunk too big or small, vocabulary mismatch | Tune chunking, multi-query, hybrid search, better embeddings |
| Retrieved chunks are near-duplicates | Plain top-k | MMR or de-duplication |
| Exact names, IDs, or codes are missed | Pure dense retrieval | Add BM25 (hybrid) |
| Right chunk is retrieved but ranked 8th | Coarse ranking | Reranker |
| Answer cut off mid-fact | Chunk boundaries, zero overlap | Add overlap, recursive or semantic splitting |
| Hallucinated facts | No guard rail | "Use ONLY context", threshold, citations, faithfulness eval |
| Empty retrieval | `score_threshold` too high | Lower it, or use plain similarity |
| Dimension mismatch error | Query model differs from the DB model | Re-ingest after changing the embedding model |
| Stale answers | DB not refreshed | Re-ingest, or use upserts with stable IDs |
| Slow queries | Large k, no ANN, big reranker | Reduce k, HNSW, smaller reranker, caching |
| Follow-up questions fail | No history handling | Question rewriting (file 4) |

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: retrieve text, then let an LLM answer using it |
| **Chunk** | A small piece of a document that is embedded and retrieved as a unit |
| **Embedding** | A numeric vector representing the meaning of text |
| **Dimension** | Length of the embedding vector (384 for MiniLM) |
| **Vector store / DB** | A database optimised for nearest-neighbour search over vectors |
| **ANN** | Approximate Nearest Neighbour search (fast, nearly exact) |
| **HNSW** | Hierarchical Navigable Small World, a popular graph ANN index |
| **Cosine similarity** | Angle-based closeness of two vectors |
| **k / top-k** | Number of chunks retrieved |
| **Score threshold** | Minimum similarity needed to keep a chunk |
| **MMR** | Maximal Marginal Relevance: relevance plus diversity |
| **BM25** | Keyword relevance ranking (term frequency, IDF, length normalized) |
| **Sparse vector** | A mostly-zero vector, one slot per vocabulary word (BM25, SPLADE) |
| **Dense vector** | A compact vector where every slot has a value (neural embeddings) |
| **Hybrid search** | Combining keyword and semantic search |
| **RRF** | Reciprocal Rank Fusion: merge ranked lists using ranks |
| **Reranker / cross-encoder** | A model that scores a (query, chunk) pair jointly to reorder candidates |
| **HyDE** | Embed a hypothetical LLM answer instead of the question |
| **Multi-query** | Generate several question variants and merge the results |
| **Context window** | Maximum tokens the LLM can read in one prompt |
| **Hallucination** | A confident but unsupported LLM answer |
| **Grounding** | Tying the answer to retrieved evidence |
| **MTEB** | Benchmark leaderboard for embedding models |
| **Metadata filter** | Restrict search to chunks matching fields (source, date) |

---

### Suggested learning and upgrade path for this project

1. Switch `CharacterTextSplitter` to `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`.
2. Add `chunk_overlap` and re-ingest.
3. Try `BAAI/bge-base-en-v1.5` or `nomic-embed-text` and compare retrieval on a few questions.
4. Add BM25 plus vector hybrid (`EnsembleRetriever`, or RRF from notebook 8).
5. Add a cross-encoder reranker over the top 20.
6. Build a small golden question set and measure Recall@k before and after each change.
7. Add source citations to the generated answers.
