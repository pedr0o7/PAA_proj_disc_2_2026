# Índice lexical SQLite FTS5

O índice lexical completo permite consultar uma cobertura maior do corpus sem gerar embeddings para todos os trechos previamente.

## Construção

O módulo responsável é `busca/indice_lexical.py`. O conteúdo de `dados/gutenberg_10gb/textos.txt` é segmentado em janelas de aproximadamente 1.000 caracteres, com sobreposição de 150 caracteres. As passagens são inseridas em uma tabela virtual SQLite FTS5, com checkpoints transacionais por livro.

O arquivo principal documentado é:

```text
busca/cache_indice/gutenberg_lexical_v1.sqlite
```

A versão registrada do índice contém aproximadamente 11.741.620 passagens, correspondentes a 27.740 livros.

## Consulta

Quando a opção `--indice-completo` é utilizada, o mecanismo lexical consulta o FTS5 e recupera candidatos ranqueados por BM25. O conjunto de candidatos é então submetido ao reranking semântico, e os resultados são combinados no fluxo de recuperação.

O índice completo é especialmente importante para perguntas sobre livros que não aparecem na amostra inicial de passagens.

## Deduplicação

Edições diferentes de uma mesma obra podem conter trechos muito semelhantes. A implementação documentada utiliza comparação lexical por 4-gramas para reduzir duplicações entre os candidatos e evitar que versões quase idênticas ocupem todas as posições do contexto.

## Custo de armazenamento

O índice completo é um artefato de disco volumoso. A medição registrada no documento técnico é de aproximadamente 23,30 GiB. O espaço necessário deve ser considerado antes da construção.
