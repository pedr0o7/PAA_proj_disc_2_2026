# Geração de respostas e citações

A geração é realizada por uma LLM pré-treinada executada localmente. O sistema não treina o modelo; ele prepara um contexto com passagens recuperadas e solicita uma resposta fundamentada nessas fontes.

## Modelo

O modelo padrão documentado é `HuggingFaceTB/SmolLM2-1.7B-Instruct`. A configuração pode selecionar outro modelo por meio da variável `LLM_MODEL` ou do argumento `--llm`. Entre os modelos utilizados nos experimentos está `Qwen/Qwen2.5-1.5B-Instruct`.

## Montagem do prompt

O prompt inclui a pergunta do usuário, os trechos selecionados e instruções para:

- responder com base no contexto fornecido;
- associar as afirmações às fontes numeradas;
- utilizar marcadores de citação como `[1]`, `[2]` e `[3]`;
- abster-se quando o contexto não oferecer suporte suficiente.

A configuração registrada utiliza geração determinística (`do_sample=False`) e `max_tokens=200` como referência para respostas curtas com citações.

## Validação

A saída não é aceita apenas porque contém um marcador numérico. O sistema normaliza formatos de citação e verifica se o trecho indicado oferece suporte semântico à afirmação. A validação semântica é implementada em `_validar_suporte_semantico`; o limiar documentado é 0,30.

Se a resposta não apresentar citações válidas ou se o suporte for insuficiente, o sistema pode retornar `SEM_CONTEXTO`. Essa estratégia reduz respostas sem fonte, mas também pode rejeitar respostas plausíveis quando a evidência recuperada é parcial.

## Limitações

A qualidade depende da recuperação, do modelo escolhido, do prompt e da qualidade das passagens. Uma citação válida não garante, por si só, que todas as partes da resposta estejam implicadas pelo trecho. Por isso, a avaliação ponta a ponta e a leitura crítica dos resultados continuam necessárias.
