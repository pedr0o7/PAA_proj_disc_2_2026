# Estrutura do projeto

O projeto está organizado em módulos com responsabilidades separadas. A camada de dados prepara o corpus; a camada de busca recupera passagens; o módulo RAG coordena recuperação, geração e validação; a infraestrutura seleciona os mecanismos de execução; e o frontend oferece acesso por terminal ou navegador.

## Organização dos diretórios

```text
PAA_proj_disc_2_2026/
├── dados/
│   ├── coletar_gutenberg.py
│   ├── README.md
│   ├── cache_gutenberg/
│   └── gutenberg_10gb/
├── busca/
│   ├── rag.py
│   ├── corpus.py
│   ├── indice_lexical.py
│   ├── consultar.py
│   ├── avaliar.py
│   ├── benchmark.py
│   ├── escala.py
│   └── cache_indice/
├── infraestrutura/
│   └── aceleracao.py
├── frontend/
│   ├── servidor.py
│   ├── static/
│   │   └── index.html
│   └── test_servidor.py
├── docs/
└── mkdocs.yml
```

> A listagem representa os principais arquivos e diretórios documentados. Arquivos auxiliares, resultados e caches podem variar conforme a versão e a execução local.

## Responsabilidade de cada módulo

| Módulo | Responsabilidade |
|---|---|
| `dados/` | Coletar, extrair e armazenar os livros do Project Gutenberg e seus metadados. |
| `busca/corpus.py` | Carregar o catálogo e selecionar passagens para o índice amostral. |
| `busca/indice_lexical.py` | Construir e consultar o índice lexical SQLite FTS5. |
| `busca/rag.py` | Coordenar embeddings, recuperação híbrida, montagem do contexto, geração e validação das citações. |
| `busca/consultar.py` | Disponibilizar a consulta interativa pelo terminal. |
| `busca/avaliar.py` | Executar avaliação ponta a ponta e, quando solicitado, avaliação RAGAS. |
| `busca/benchmark.py` e `busca/escala.py` | Comparar métodos de busca e medir comportamento em diferentes tamanhos de índice. |
| `infraestrutura/aceleracao.py` | Selecionar backends de execução e apoiar exportação/quantização de modelos. |
| `frontend/servidor.py` | Expor o sistema por meio de uma API local FastAPI. |
| `frontend/static/index.html` | Implementar a interface de chat no navegador. |

## Arquivos gerados e persistência

Os dados intermediários e índices são mantidos em disco para evitar repetir etapas custosas:

- `dados/cache_gutenberg/`: arquivos baixados durante a coleta.
- `dados/gutenberg_10gb/`: corpus textual extraído e metadados.
- `busca/cache_indice/`: passagens amostradas, embeddings, índice SQLite e caches de modelos.
- `busca/resultados.json`, `busca/escala.json` e arquivos de avaliação: resultados produzidos pelas execuções.

Os embeddings são armazenados em arquivos `.npz`; as passagens amostradas, em JSON; e o índice lexical completo, em SQLite com FTS5.

## Separação entre interface e núcleo

A CLI e a interface web não implementam pipelines RAG independentes. Ambas utilizam o núcleo compartilhado em `busca/rag.py`. Essa separação evita duplicação das regras de recuperação e geração e mantém o comportamento central consistente entre os dois modos de uso.
