# Terminal e interface CLI

O projeto oferece uma interface de linha de comando para executar consultas sem iniciar o servidor web. O módulo principal é `busca/consultar.py`.

## Consulta pontual

A partir da raiz do repositório, com o ambiente virtual ativado:

```bash
cd busca
python consultar.py -p "Who is Captain Ahab?"
```

A opção `-p` recebe a pergunta a ser enviada ao sistema RAG. A resposta é produzida com base nas passagens recuperadas e pode apresentar referências numeradas.

## Modo interativo

O módulo também disponibiliza uma experiência de consulta pelo terminal. Execute:

```bash
cd busca
python consultar.py
```

Digite perguntas em inglês sobre as obras presentes no corpus. A interface apresenta a resposta e as fontes recuperadas. A disponibilidade de opções adicionais depende da versão do script; consulte `python consultar.py --help` para visualizar os argumentos implementados.

## Índice completo

Para consultar o índice lexical completo, utilize a opção documentada `--indice-completo`:

```bash
python consultar.py --indice-completo -p "Who is Captain Ahab?"
```

Esse modo utiliza o índice SQLite FTS5, desde que ele tenha sido previamente construído e esteja disponível no cache.

## Observações

- A primeira execução pode envolver preparação de passagens, geração de embeddings e download de modelos.
- Execuções seguintes reutilizam os caches existentes.
- O tempo total depende principalmente do backend e da geração da LLM.
- O score de similaridade exibido não representa uma probabilidade de acerto.
