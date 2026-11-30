# Aceleração e backends de execução

O projeto permite selecionar mecanismos diferentes para executar embeddings e a LLM. A escolha é configurável e busca adaptar a execução ao hardware disponível.

## Backends suportados

| Componente | Backends documentados | Uso |
|---|---|---|
| Embeddings | PyTorch, ONNX Runtime e OpenVINO | Codificação da pergunta e das passagens. |
| LLM | PyTorch e OpenVINO GenAI | Geração local de respostas. |
| Dispositivo | CPU ou GPU compatível | Execução conforme runtime e hardware disponíveis. |

As bibliotecas de aceleração são opcionais. O caminho padrão pode recorrer a PyTorch quando um runtime opcional não está disponível.

## Variáveis de configuração

As variáveis documentadas no projeto incluem:

| Variável | Função |
|---|---|
| `EMB_BACKEND` | Define o backend utilizado para embeddings. |
| `LLM_BACKEND` | Define o backend da LLM. |
| `DISPOSITIVO_IA` | Seleciona o dispositivo de execução, como CPU ou GPU. |
| `LLM_QUANTIZACAO` | Define a precisão/quantização do modelo de linguagem, como `int4` ou `int8` quando suportado. |
| `LLM_MODEL` | Define o identificador do modelo de linguagem. |

O valor `auto` permite que o projeto selecione uma opção compatível e utilize fallback quando necessário. Os valores efetivamente aceitos devem ser conferidos no `.env.example` e no código da versão instalada.

## OpenVINO e modelos IR

O projeto documenta o uso de OpenVINO e OpenVINO GenAI para executar modelos em CPUs Intel e GPUs integradas Intel compatíveis, como Iris Xe e Intel UHD. Modelos convertidos para IR utilizam arquivos como `openvino_model.xml` e `openvino_model.bin`.

A conversão/quantização pode ser realizada em ambiente isolado com `uv run`, evitando alterações incompatíveis no ambiente principal de dependências. Os artefatos são armazenados em `busca/cache_indice/ov_*`.

Também foi documentada a possibilidade de utilizar um diretório IR previamente exportado, dispensando a conversão local. A disponibilidade e o caminho desse artefato devem ser verificados no README e nos materiais de distribuição do projeto.

## ONNX Runtime

O ONNX Runtime é uma alternativa para a execução de embeddings. A variante com DirectML pode ser utilizada em ambientes Windows compatíveis. A disponibilidade de aceleração por GPU depende do runtime instalado e do dispositivo.

## Compatibilidade e fallback

- OpenVINO pode acelerar CPU Intel e iGPU Intel compatível.
- Em CPUs AMD ou ARM, o OpenVINO pode ser utilizado em CPU quando configurado explicitamente, mas não implica aceleração por GPU.
- GPUs NVIDIA/CUDA e AMD/ROCm não são aceleradas pelo caminho OpenVINO descrito; nesses casos, utilize um backend compatível, como PyTorch ou ONNX Runtime, conforme a instalação.
- Se o runtime opcional não estiver instalado, o projeto pode recorrer ao backend PyTorch.

## Recomendações de reprodução

Ao registrar um experimento, informe modelo, backend, dispositivo, quantização, tamanho do índice e parâmetros de geração. Comparações de desempenho só são interpretáveis quando essas condições são registradas.
