# Classificação Guiada por Segmentação vs. Imagem Completa na Classificação de Tumores Cerebrais em RM

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c.svg)](https://pytorch.org/)
[![Licença](https://img.shields.io/badge/Licença-MIT-green.svg)](LICENSE)

Pipeline experimental que investiga se recortes de caixa delimitadora (*bounding box*) guiados por segmentação semântica aumentam o **F1-macro** em comparação à imagem completa em cortes de ressonância magnética (RM) ponderada em T1 com contraste (T1-CE) no **Brain Tumor Dataset: Segmentation & Classification**.

> **Contexto:** Desenvolvido no âmbito do Projeto de Extensão *Onboarding LIPAI 2S/2026* na Faculdade de Ciência da Computação (**FACOM**), Universidade Federal de Uberlândia (**UFU**).

---

## Principal Conclusão

Recortar a região ao redor da máscara tumoral prevista **não** melhora o desempenho de classificação em relação à imagem completa:

* **Etapa 1 (Imagem Completa — MobileNetV2):** `93,17% ± 1,06%` de F1-macro (`93,72% ± 0,88%` de acurácia)
* **Etapa 3 (Recorte da Máscara Prevista + Expansão de 15% — MobileNetV2):** `73,46% ± 0,77%` de F1-macro (`75,28% ± 1,27%` de acurácia)
* **Diferença Pareada ($\Delta\text{F1}_{\text{macro}}$):** `-19,71 pp` (IC 95% via *bootstrap*: `[-23,97; -15,73]`; teste de McNemar com `p < 10⁻¹¹` em todas as sementes)
* **Experimento Controle (Máscara Real / *Ground Truth*):** `74,48% ± 2,01%` de F1-macro (`-18,69 pp`; IC 95%: `[-22,64; -14,64]`), confirmando que a queda decorre da supressão do contexto anatômico circundante e não apenas de falhas na segmentação

---

## Conjunto de Dados e Protocolo de Particionamento

* **Conjunto de Dados:** *Brain Tumor Dataset: Segmentation & Classification* (`2.192` cortes de RM T1-CE com máscaras binárias de segmentação anotadas nas três classes)
  * **Glioma:** `554` cortes
  * **Meningioma:** `708` cortes
  * **Pituitary (Tumor Hipofisário):** `930` cortes
* **Divisão Estratificada Fixa (`70% / 15% / 15%`):**
  * **Treino (`70%`):** `1.534` imagens (`388` glioma, `495` meningioma, `651` pituitary)
  * **Validação (`15%`):** `329` imagens (`83` glioma, `106` meningioma, `140` pituitary)
  * **Teste (`15%`):** `329` imagens (`83` glioma, `107` meningioma, `139` pituitary)
* **Reprodutibilidade:** As mesmas partições estratificadas são compartilhadas entre todas as etapas e replicadas sob três sementes aleatórias (`0`, `1` e `2`), evitando vazamento de dados (*data leakage*)

---

## Metodologia em Três Etapas

1. **Etapa 1 — Classificação Baseline (Imagem Completa):**
   * **Arquitetura:** `MobileNetV2` pré-treinada no ImageNet (`2.227.715` parâmetros) em resolução `224×224` pixels.
   * **Treinamento:** Otimizador Adam, parada antecipada (*early stopping*) monitorada na validação e aumento de dados (*flips* horizontais e rotações leves).
   * **Velocidade de Inferência:** ~`11–12 ms` por imagem.

2. **Etapa 2 — Segmentação Semântica:**
   * **Arquitetura:** `U-Net` com *encoder* `MobileNetV2` (`6.628.945` parâmetros) em resolução `256×256` pixels.
   * **Calibração de Limiares:** Limiares de binarização calibrados exclusivamente no conjunto de validação (`0,65`, `0,30` e `0,45` para as sementes `0`, `1` e `2`, respectivamente).
   * **Desempenho no Teste:** Coeficiente Dice global de `79,74% ± 0,34%` e IoU de `70,86% ± 0,33%` (`77,29% ± 1,37%` em glioma, `73,82% ± 0,78%` em meningioma e `85,75% ± 1,03%` em pituitary), com `6` a `12` máscaras previstas vazias por semente (`1,8%` a `3,6%` do conjunto de teste).

3. **Etapa 3 — Classificação com Recortes Guiados e Controle com Máscaras Reais:**
   * **Arquitetura:** Mesma `MobileNetV2` treinada e avaliada sobre recortes da caixa delimitadora (*bounding box*) extraída da máscara prevista na Etapa 2, expandida em `15%` em cada direção e redimensionada para `224×224` pixels (mantendo a imagem completa como *fallback* nos casos de máscara prevista vazia).
   * **Experimento Controle:** Recortes derivados das máscaras reais (*ground truth*) no conjunto de teste sob hiperparâmetros e aumento de dados idênticos aos da Etapa 1.

---

## Resumo dos Resultados (Conjunto de Teste, Média ± DP em 3 Sementes)

| Entrada / Configuração | Acurácia (%) | F1-macro (%) | $\Delta\text{F1}$ (pp) | IC 95% ($\Delta\text{F1}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Imagem inteira (Etapa 1)** | **93,72 ± 0,88** | **93,17 ± 1,06** | — | — |
| Recorte máscara prevista (Etapa 3) | 75,28 ± 1,27 | 73,46 ± 0,77 | -19,71 | [-23,97; -15,73] |
| Recorte máscara real (controle) | 76,29 ± 1,90 | 74,48 ± 2,01 | -18,69 | [-22,64; -14,64] |

* **Teste de McNemar:** `p < 10⁻¹¹` em todos os contrastes entre Etapa 3 e Etapa 1 (por exemplo, na semente `0` com máscara prevista: `b = 67` acertos exclusivos da Etapa 1 contra `c = 6` acertos exclusivos da Etapa 3).
* **Sensibilidade por Classe ao Recorte:** Glioma sofreu a maior perda de F1-score (~`27–28 pp`), seguido por meningioma (~`16–20 pp`) e pituitary (~`12 pp`), refletindo a perda do contexto anatômico macroscópico e das relações espaciais no corte encefálico.

---

## Ambiente e Hardware

* **Linguagem e Framework:** Python `3.13`, PyTorch `2.14`
* **Hardware:** GPU NVIDIA Tesla T4 - Google Colab
* **Avaliação Estatística:** Intervalos de confiança pareados (`95%`) via reamostragem *bootstrap* e teste não paramétrico de McNemar (exato e com correção de continuidade) sobre as predições no teste (`n = 329`)

---

## Autora

**Amanda Gomes**  
Faculdade de Ciência da Computação (FACOM), Universidade Federal de Uberlândia (UFU)  
Contato: `amanda.gomess@ufu.br`
