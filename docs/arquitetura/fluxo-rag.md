# Fluxo RAG

O sistema utiliza Retrieval-Augmented Generation (RAG) para responder perguntas sobre livros em inglês do Project Gutenberg. Em vez de solicitar que o modelo responda apenas com seu conhecimento paramétrico, o sistema recupera passagens do corpus e as fornece como contexto para a geração.

## Visão geral

```text
Pergunta do usuário
       |
       v
Preparação da consulta
       |
       +--------------------------+
       |                          |
       v                          v
Busca lexical BM25/FTS5      Busca semântica
       |                     (embeddings + HNSW
       |                      ou reranking)
       +------------+-------------+
                    |
                    v
          Combinação/reranking
                    |
                    v
       Seleção e deduplicação das fontes
                    |
                    v
          Montagem do contexto e prompt
                    |
                    v
             LLM executada localmente
                    |
                    v
       Extração e validação das citações
              |             |
          válido         inválido/sem suporte
              |             |
              v             v
       Resposta com       SEM_CONTEXTO
          fontes
```

## 1. Preparação da consulta

A pergunta é recebida pela CLI ou pela API web e encaminhada ao `SistemaRAG`. Na interface web, o servidor valida o conteúdo recebido antes de iniciar a consulta. A pergunta é então utilizada nas etapas lexical e semântica.

## 2. Recuperação híbrida

A recuperação combina sinais complementares:

- **Lexical:** identifica correspondências entre termos da pergunta e termos presentes nas passagens. No modo de índice completo, utiliza SQLite FTS5, que executa ranqueamento lexical BM25.
- **Semântica:** transforma a pergunta em embedding com `sentence-transformers/all-MiniLM-L6-v2` (384 dimensões) e compara sua representação com as passagens indexadas. O índice vetorial HNSW é fornecido por USearch no modo amostral; no fluxo do índice completo, os candidatos lexicais podem passar por reranking semântico.

A combinação busca equilibrar correspondência literal e proximidade de significado. O score de similaridade cosseno não deve ser interpretado como probabilidade ou percentual de confiança.

## 3. Seleção das fontes

Os candidatos são ordenados e reduzidos ao conjunto de contexto usado pela geração. O fluxo descrito na documentação técnica utiliza até três trechos. No índice completo, a deduplicação lexical por 4-gramas reduz a possibilidade de edições muito semelhantes ocuparem simultaneamente as posições disponíveis.

## 4. Geração local

O prompt reúne a pergunta, as passagens recuperadas e instruções para que a resposta utilize referências numeradas (`[1]`, `[2]`, `[3]`). O modelo padrão documentado é `HuggingFaceTB/SmolLM2-1.7B-Instruct`; outro modelo pode ser selecionado por `LLM_MODEL` ou pela opção `--llm`.

O projeto não realiza treinamento local da LLM. Os modelos utilizados são pré-treinados e executados localmente para inferência.

## 5. Validação das citações

Após a geração, o sistema verifica se as referências apresentadas correspondem às fontes disponíveis. A validação inclui normalização de formatos de citação e verificação semântica do suporte entre a afirmação e o trecho citado. A implementação documentada utiliza `_validar_suporte_semantico`, com limiar de similaridade cosseno de 0,30.

Quando não há fonte válida ou suporte suficiente, o sistema pode rejeitar a resposta e retornar `SEM_CONTEXTO`. Essa política privilegia a redução de respostas sem fundamentação, embora possa aumentar a taxa de abstenção.

## 6. Entrega da resposta

Na CLI, a resposta e as fontes são apresentadas no terminal. Na interface web, o servidor transmite eventos de progresso e o resultado final; a página apresenta resposta, fontes, links para os livros e tempos de execução. As duas interfaces utilizam o mesmo núcleo RAG.
