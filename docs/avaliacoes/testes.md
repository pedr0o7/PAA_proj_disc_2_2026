# Testes automatizados

Os testes verificam componentes do projeto e ajudam a detectar regressões durante alterações no pipeline RAG e na interface web.

## Cobertura registrada

O README do projeto registra 118 testes automatizados. Entre os arquivos identificados na estrutura estão:

- `frontend/test_servidor.py`: testes da interface/servidor web;
- módulos de teste associados aos componentes de busca e processamento, conforme presentes no repositório.

A quantidade total é um registro da versão documentada e pode mudar com novas alterações.

## Executar os testes

A forma exata de execução depende da configuração de testes e dos arquivos presentes na versão clonada. Primeiro, consulte a configuração do projeto e localize os testes:

```bash
find . -maxdepth 3 -type f -iname '*test*.py'
```

Se o projeto estiver configurado para pytest, execute a partir da raiz:

```bash
python -m pytest
```

Para executar somente os testes do servidor:

```bash
python -m pytest frontend/test_servidor.py
```

Se `pytest` não estiver instalado no ambiente, instale-o conforme as dependências de desenvolvimento do projeto. Não considere um comando bem-sucedido como evidência de que todos os testes foram executados: confira o resumo final, a quantidade de testes coletados e eventuais testes ignorados.

## Testes da API

Os testes do servidor utilizam `httpx`/`TestClient` para verificar as rotas da aplicação FastAPI sem exigir necessariamente uma sessão manual no navegador. As rotas documentadas incluem `/`, `/info` e `/perguntar`.

## Boas práticas

- Execute os testes após alterações em `busca/rag.py`, `frontend/servidor.py` ou nos validadores.
- Registre a versão do código e o resultado da execução.
- Diferencie testes unitários, testes de integração e avaliações de qualidade RAG.
- Não confunda a avaliação RAGAS com a suíte de testes automatizados: elas medem aspectos diferentes.
