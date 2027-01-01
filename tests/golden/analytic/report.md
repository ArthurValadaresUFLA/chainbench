# Comparativo de pipelines — assistive-en

Backend: `analytic` · 3 amostras × 2 repetições · orçamento 2 s

> **Execução analítica:** nenhum modelo foi executado. Não há tempo, CPU nem qualidade medidos. Use `--backend hf` para medir.

## Dispositivo que executou

| Item | Valor |
| --- | --- |
| sistema | Linux-golden |
| arquitetura | x86_64 |
| placa | não informado |
| processador | CPU de teste |
| nucleos_fisicos | 4 |
| nucleos_logicos | 8 |
| ram_gb | 16.0 |
| swap_gb | 0.0 |
| disco_livre_gb | 100.0 |
| gpus | nenhuma GPU detectada por nvidia-smi |
| python | 3.10.0 |
| pacotes | chainbench teste |

## Métricas independentes de hardware (por interação, mediana)

| Pipeline | GFLOPs | Pico mem. GB | Memória GB | Disco GB | Banda mem. GB/s* | Banda disco GB/s* |
| --- | --- | --- | --- | --- | --- | --- |
| chain-distilled | 431 | 0.597 | 2.1 | 0 | 1.05 | 0 |
| chain-llm-135m-seq | 193 | 0.281 | 1.53 | 0.487 | 0.766 | 0.243 |
| large-stream-14 | 527 | 2.13 | 4.42 | 1.31 | 2.21 | 0.655 |

\* banda mínima sustentada para cumprir o orçamento de latência.

## Decisão por placa Jetson

| Dispositivo | Especificação conferida? | Recomendação |
| --- | --- | --- |
| Jetson Nano 4GB (original) | sim | **chain-distilled** (1.83 s; critério: menor latência; qualidade não medida) |
| Jetson Orin Nano 4GB (Super) | sim | **chain-distilled** (0.41 s; critério: menor latência; qualidade não medida) |
| Jetson Orin Nano 8GB (Super) | sim | **chain-distilled** (0.21 s; critério: menor latência; qualidade não medida) |
| Jetson Orin NX 16GB | não (confirme) | **chain-distilled** (0.14 s; critério: menor latência; qualidade não medida) |
| Jetson AGX Orin 64GB | sim | **chain-distilled** (0.02 s; critério: menor latência; qualidade não medida) |

## Gráficos

![Bilhões de operações por interação](charts/boxplot_gflops.svg)

![Latência projetada no dispositivo de referência](charts/boxplot_latencia_projetada.svg)

![Operações por etapa](charts/gflops_por_etapa.svg)

![Dados movidos da memória por interação](charts/banda_memoria.svg)

![Dados lidos do disco por interação (regime permanente)](charts/banda_disco.svg)

![Pico de memória estimado e capacidade útil dos dispositivos](charts/pico_memoria.svg)

![Latência mediana projetada (s); × = não cabe na memória](charts/mapa_dispositivos.svg)

![Operações × memória (quanto mais perto da origem, melhor)](charts/custo_vs_memoria.svg)

![Tamanho dos modelos (azul escuro = destilado)](charts/tamanho_modelos.svg)

## Limitações

- GFLOPs, tráfego de memória, pico de memória e leitura de disco são **estimativas
  analíticas** de primeira ordem (arquitetura + tamanho da entrada). O custo do TTS é o
  mais grosseiro (igual em todos os pipelines, mas pesa no total).
- A latência por dispositivo é uma **projeção roofline**, não uma medição: ignora
  latência de kernel, aquecimento, limitação térmica e disputa de memória. Os fatores
  de eficiência estão em `devices.toml`; calibre-os com uma execução real na placa.
- Tempos e RSS medidos dependem do hospedeiro. A leitura de disco medida depende do
  cache de páginas. A banda de memória não é medida, apenas estimada.
- O áudio do dataset é sintetizado (salvo se `audio_path` for informado), o que
  tende a favorecer o STT. Valide com gravações reais, no ambiente do robô.
- No LLM, a intenção é lida em uma única passada (número da opção), sem geração.
- A carga inicial dos modelos residentes não entra nos tempos por interação.
- Os braços "large" mantêm STT e TTS pequenos e trocam apenas o modelo de
  interpretação por um maior.

