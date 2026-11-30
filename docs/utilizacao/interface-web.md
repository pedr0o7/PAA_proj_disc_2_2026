# Interface web

A interface web permite consultar o sistema RAG pelo navegador. Ela é composta por um servidor FastAPI executado pelo Uvicorn e uma página estática em HTML, CSS e JavaScript.

## Componentes

- `frontend/servidor.py`: define a aplicação FastAPI e as rotas HTTP.
- `frontend/static/index.html`: implementa a interface de chat em um único arquivo, sem necessidade de Node.js ou etapa de build.
- `busca/rag.py`: executa o pipeline compartilhado de recuperação e geração.

## Inicialização

Com o ambiente virtual e as dependências instaladas, execute o servidor conforme o módulo:

```bash
cd frontend
python servidor.py
```

A aplicação é documentada como disponível localmente em `http://127.0.0.1:8000`. Caso a versão do script ofereça execução por Uvicorn, confira os parâmetros no próprio arquivo ou na ajuda do projeto.

Abra `http://localhost:8000` no navegador.

## Fluxo de uma consulta

1. O usuário envia uma pergunta pela página.
2. O navegador realiza uma requisição `POST /perguntar`.
3. O servidor valida a pergunta e encaminha a solicitação ao `SistemaRAG`.
4. O backend executa recuperação, geração e validação.
5. A interface recebe eventos de progresso e o resultado.

A API documentada também disponibiliza a rota `/info`, utilizada para apresentar informações sobre o modo de busca e a configuração ativa.

## Apresentação do resultado

A página exibe a resposta, os trechos recuperados, metadados como título e autor, links para as obras no Project Gutenberg e tempos de busca e geração. As referências `[n]` na resposta podem ser utilizadas para navegar até o cartão da fonte correspondente.

O topo da interface informa se a consulta está utilizando o modo de amostra ou o índice completo e apresenta o resumo do backend, dispositivo e quantização.

## Acesso local

O servidor é configurado para escutar em `127.0.0.1:8000`, portanto aceita conexões da própria máquina. Isso não equivale a publicar a aplicação na internet.
