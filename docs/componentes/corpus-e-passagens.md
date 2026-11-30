# Corpus e seleção de passagens

O corpus é composto por livros em inglês de domínio público obtidos do Project Gutenberg por meio do dataset `sedthh/gutenberg_english`, disponibilizado no Hugging Face.

## Corpus armazenado

A coleta documentada extrai aproximadamente 10 GB de texto e mantém metadados dos livros. Entre os arquivos produzidos estão `textos.txt`, `livros.jsonl` e `relatorio.json`, no diretório `dados/gutenberg_10gb/`.

O catálogo registra identificadores do Gutenberg, títulos, autores e informações necessárias para relacionar cada passagem à sua obra de origem.

## Amostragem

O módulo `busca/corpus.py` seleciona passagens para o índice amostral. O procedimento:

1. Lê os registros do catálogo e embaralha os livros com uma semente;
2. Seleciona um conjunto de livros candidatos;
3. Ordena os candidatos por deslocamento no arquivo para reduzir leituras aleatórias;
4. Lê os textos usando os offsets registrados;
5. Divide o conteúdo por parágrafos e filtra trechos com tamanho aproximado entre 300 e 1.000 caracteres;
6. Seleciona no máximo uma passagem por livro e elimina duplicatas;
7. Persiste as passagens e seus metadados em cache JSON.

O título e o autor são incorporados ao texto indexado, ajudando a recuperar obras por seus metadados.

## Modos de cobertura

No modo amostral, o sistema utiliza até 20.000 passagens por padrão. Esse modo reduz o custo inicial de geração de embeddings e é útil para experimentos.

No modo completo, o índice lexical FTS5 pode abranger 27.740 livros e aproximadamente 11,7 milhões de passagens. O corpus integral não é convertido em embeddings vetoriais de uma só vez; a recuperação lexical seleciona candidatos e o sistema aplica reranking semântico aos candidatos relevantes.

## Cache

Os caches evitam repetir a extração e a preparação das passagens. Os arquivos devem ser considerados artefatos derivados do corpus e da configuração utilizada; ao alterar a origem ou os parâmetros de preparação, pode ser necessário reconstruí-los.
