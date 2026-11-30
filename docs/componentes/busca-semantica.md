# Busca semântica

A busca semântica representa a pergunta e as passagens como vetores numéricos (*embeddings*), permitindo recuperar conteúdos relacionados pelo significado, mesmo quando não há coincidência literal entre as palavras.

## Modelo de embeddings

O modelo documentado é `sentence-transformers/all-MiniLM-L6-v2`, que produz vetores de 384 dimensões. O texto é tokenizado com limite de sequência de 128 tokens; os vetores são normalizados em L2 e armazenados em formato `float32`.

## Índice vetorial HNSW

No modo amostral, o projeto utiliza USearch para construir um índice aproximado de vizinhos mais próximos baseado em HNSW. Os parâmetros documentados são:

- `connectivity (M) = 16`;
- `expansion_add (efConstruction) = 128`;
- `expansion_search = 64`.

A busca HNSW evita comparar a consulta com todos os vetores em uma varredura exaustiva, oferecendo uma alternativa escalável para recuperação por proximidade.

## Cálculo e interpretação

A similaridade é calculada a partir dos vetores normalizados. O valor retornado é uma medida geométrica de proximidade, não uma probabilidade de que a resposta esteja correta.

Os embeddings são persistidos em arquivos `.npz` no diretório `busca/cache_indice/`, permitindo reutilização entre execuções.

## Papel na busca híbrida

A busca semântica é combinada com a recuperação lexical. No modo completo, o FTS5 localiza um conjunto de candidatos no corpus e o reranking semântico contribui para ordenar os trechos. Essa composição procura reduzir as limitações de utilizar apenas palavras-chave ou apenas similaridade vetorial.
