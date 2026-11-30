# Benchmarks e desempenho

Os benchmarks medem custo de construção, latência de consulta, escalabilidade e qualidade da recuperação. Os resultados abaixo são medições registradas na documentação técnica do projeto; não devem ser interpretados como garantias para qualquer máquina.

## Benchmark de métodos de busca

Um experimento documentado comparou métodos sobre 20.000 passagens do Project Gutenberg, com 300 consultas, em um Intel Core i5-1135G7 com Intel Iris Xe.

| Método | Recall@1 | Recall@10 | MRR@10 | Construção | Latência por consulta |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0,987 | 0,997 | 0,989 | 1,22 s | 3,03 ms |
| Word2Vec médio | 0,267 | 0,463 | 0,323 | 9,10 s | 0,60 ms |
| Sentence + força bruta (`torch/CPU`) | 0,563 | 0,667 | 0,594 | 388,69 s | 17,94 ms |
| Sentence + força bruta (`openvino/GPU`) | 0,563 | 0,663 | 0,593 | 77,95 s | 19,63 ms |

Os valores representam o experimento específico e dependem do conjunto de consultas, da preparação dos dados e do hardware.

## Escalabilidade

O projeto também possui `busca/escala.py`, utilizado para observar o comportamento da busca em diferentes quantidades de vetores, incluindo experimentos de escala até um milhão de vetores. A documentação técnica registra, para um milhão de vetores, busca HNSW em aproximadamente 1,85 ms, frente a 86,45 ms na força bruta, no cenário medido.

## Comparação de inferência

Uma avaliação ponta a ponta com 20 perguntas, amostra de 15.251 passagens e `min_sim=0,4` registrou:

| Configuração | Recuperação média | Geração média | Geração P95 |
|---|---:|---:|---:|
| `torch/CPU (fp32)` | 0,161 s | 38,63 s | 83,40 s |
| `openvino/GPU (int4)` | 0,141 s | 5,36 s | 10,97 s |

A medição indica redução expressiva do tempo de geração com OpenVINO e quantização no hardware utilizado. O resultado não deve ser generalizado para GPUs ou CPUs diferentes.

## Avaliação RAGAS

A avaliação completa registrada utilizou 12 perguntas, índice lexical completo, `Qwen/Qwen2.5-1.5B-Instruct` como modelo gerador/juiz e OpenVINO GPU int8. Foram reportadas as seguintes métricas:

| Métrica | Resultado |
|---|---:|
| Hit@3 | 0,500 |
| MRR | 0,417 |
| Respostas com citação | 0,417 |
| Citação da fonte correta | 0,250 |
| Respostas abstidas | 0,583 |
| Faithfulness | 0,250 |
| Answer relevancy | 0,285 |
| Context precision | 0,681 |
| Context recall | 0,917 |
| Semantic similarity | 0,330 |

As 60 avaliações das cinco métricas RAGAS para as 12 perguntas foram concluídas sem valores `NaN`. O relatório técnico ressalta que a taxa de abstenção e o porte do juiz local influenciam a interpretação das médias.

## Como reproduzir e registrar

Os scripts relacionados são:

- `busca/benchmark.py`: comparação de métodos de recuperação;
- `busca/escala.py`: experimentos de escalabilidade;
- `busca/avaliar.py`: avaliação ponta a ponta e integração RAGAS.

Antes de comparar resultados, registre:

1. hardware, memória e sistema operacional;
2. quantidade de livros e passagens indexadas;
3. modo de busca (amostra ou `--indice-completo`);
4. modelo gerador e modelo juiz, quando houver;
5. backend, dispositivo e quantização;
6. número de perguntas e parâmetros de geração;
7. métricas, tempos médios e percentis.

A qualidade de recuperação, a qualidade da resposta e o tempo de inferência são dimensões distintas. Uma configuração mais rápida não é necessariamente mais precisa; da mesma forma, métricas altas de cobertura não garantem que a resposta final esteja corretamente fundamentada.
