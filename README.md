<div align="center">

# 🔬 Classificação de Padrões em Células HEp-2 com DenseNet121

### Avaliação por classe

Classificador de padrões de imunofluorescência em células HEp-2, treinado por *transfer learning* e avaliado **classe a classe**, considerando o custo clínico de cada erro.

[![Artigo](https://img.shields.io/badge/📄_Artigo-PDF-0A66C2)](https://andregarcia.dev.br/pdfs/CLASSIFICACAO%20DE%20PADROES%20EM%20CELULAS%20HEP2%20COM%20DENSENET121.pdf)
[![Evento](https://img.shields.io/badge/XXXII_Encontro_de_Iniciação_à_Pesquisa-UNIFOR_2026-003B71)](https://andregarcia.dev.br/pdfs/CLASSIFICACAO%20DE%20PADROES%20EM%20CELULAS%20HEP2%20COM%20DENSENET121.pdf)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-Genius--Society%2FHEp2-FFD21E)](https://huggingface.co/datasets/Genius-Society/HEp2)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-DenseNet121-EE4C2C)](https://pytorch.org/vision/stable/models/densenet.html)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-métricas-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

</div>

---

> [!NOTE]
> Este repositório contém o código do artigo **"CLASSIFICAÇÃO DE PADRÕES EM CÉLULAS HEP-2 COM DENSENET121: AVALIAÇÃO POR CLASSE"**, publicado no **XXXII Encontro de Iniciação à Pesquisa** da Universidade de Fortaleza (UNIFOR), realizado de 19 a 23 de outubro de 2026 (ISSN 1808-8449).
>
> 📄 **[Leia o artigo completo (PDF)](https://andregarcia.dev.br/pdfs/CLASSIFICACAO%20DE%20PADROES%20EM%20CELULAS%20HEP2%20COM%20DENSENET121.pdf)**

## 👥 Autores

| Autor | Vínculo |
|---|---|
| **André Paiva Garcia** | Iniciação Científica Voluntária · Centro de Ciências Tecnológicas |
| **Ágatha Ferreira Sales de Castro** | Iniciação Científica Voluntária · Centro de Ciências da Comunicação e Gestão |
| **Felipe Cassiano Barbosa** | Iniciação Científica Voluntária · Vice-Reitoria de Pesquisa |
| **Belmondo Rodrigues Aragão Junior** | Professor orientador · Centro de Ciências Tecnológicas |

Todos os autores são da Universidade de Fortaleza (UNIFOR).

## 📌 Sumário

- [Sobre o projeto](#-sobre-o-projeto)
- [Resultados](#-resultados)
- [Leitura clínica dos erros](#-leitura-clínica-dos-erros)
- [Dataset](#-dataset)
- [Metodologia](#️-metodologia)
- [Estrutura do repositório](#-estrutura-do-repositório)
- [Como executar](#-como-executar)
- [Limitações](#️-limitações)
- [Como citar](#-como-citar)
- [Referências](#-referências)

---

## 🧫 Sobre o projeto

O teste de **FAN** (pesquisa de Fator Antinúcleo) por imunofluorescência indireta em células HEp-2 é o exame de triagem para autoanticorpos nas doenças autoimunes sistêmicas. Desde 2019, sua positividade faz parte dos critérios de classificação do lúpus eritematoso sistêmico (LES). O laudo informa um **padrão de fluorescência**, e esse padrão define quais exames confirmatórios vêm depois.

A leitura é manual e subjetiva, e a dificuldade varia de padrão para padrão: em uma avaliação com 64 laboratórios brasileiros, a classificação correta passou de 94% nos padrões centromérico e pontilhado nuclear, mas ficou em média em 69,7% nos padrões de nível *expert*. Isso torna o problema um alvo natural para redes neurais convolucionais.

Classificadores automáticos costumam ser avaliados por **métricas agregadas** (acurácia, F1 macro), que tratam todos os erros como clinicamente equivalentes. Eles não são: confundir dois padrões que levam à mesma conduta custa pouco, enquanto confundir padrões que apontam para doenças diferentes redireciona a investigação do paciente.

Este trabalho investiga **como o desempenho de uma CNN se distribui entre os padrões** e **quais implicações clínicas decorrem dos erros que ela comete**. A conclusão é que o relato por classe é um **requisito da avaliação**, e não um detalhe acessório.

---

## 📊 Resultados

Avaliação na partição de teste (**2.041 células**), com o melhor checkpoint (`outputs/20260814-125123-block/`):

<div align="center">

| Acurácia | F1 macro | Acurácia média por classe (MCA) |
|:---:|:---:|:---:|
| **94,37%** | **94,15%** | **94,21%** |

</div>

As três métricas agregadas ficam a 0,22 ponto uma da outra. Isso mostra que a ponderação das classes na função de perda neutralizou o desbalanceamento. **Por classe, porém, o quadro é bem menos uniforme:**

| Classe | Precisão | Revocação | F1 | Suporte |
|---|:---:|:---:|:---:|:---:|
| Centromérico | 95,57 | 99,76 | 97,62 | 411 |
| Golgi | 93,33 | 90,74 | 92,02 | 108 |
| Homogêneo | 91,38 | 98,93 | 95,01 | 375 |
| Membrana nuclear | 99,38 | 97,58 | **98,48** | 331 |
| Nucleolar | 89,04 | 97,95 | 93,28 | 390 |
| Pontilhado | 98,56 | **80,28** | **88,49** | 426 |
| **Macro** | **94,55** | **94,21** | **94,15** | **2.041** |

- O **pontilhado** tem a maior precisão e, de longe, a menor revocação: o modelo hesita em prevê-lo, acerta quase sempre quando prevê, mas deixa escapar uma em cada cinco células.
- O **nucleolar** é o oposto: é a classe que "absorve" o que o pontilhado e o Golgi perdem.

<div align="center">

<img src="outputs/20260814-125123-block/confusion_matrix_counts.png" alt="Matriz de confusão em contagens absolutas" width="520">

*Matriz de confusão em contagens absolutas (linhas = classe real, colunas = predita).*

</div>

**115 erros no total, 84 deles partindo do padrão pontilhado.** A mesma ordem de dificuldade já havia sido relatada por Hobson et al. (2015) para os sete melhores métodos da competição neste mesmo dataset: pontilhado (66,08%) e polar (61,27%) com as menores acurácias por classe, centromérico (93,83%) com a maior. Lá, as confusões do pontilhado também ocorriam principalmente com o homogêneo e o centromérico. O fato de essa ordem persistir após a troca de descritores manuais + SVM por uma CNN pré-treinada sugere uma origem **morfológica, e não algorítmica**.

### Confiança

| | Confiança média |
|---|:---:|
| Acertos | 0,847 |
| Erros | 0,624 |

Os erros se concentram em predições de menor confiança. Isso abre caminho para um **limiar de rejeição** que encaminhe células duvidosas para leitura humana, estratégia parecida com a de Mencattini et al. (2025), cujo índice de confiabilidade baseado na divergência de Jensen-Shannon elevou a acurácia média de 91,31% para 100% ao custo de rejeitar 60% das amostras. Vale a ressalva: a saída *softmax* não é uma probabilidade calibrada e deve ser lida como ordenação relativa.

### Grad-CAM

<div align="center">

<img src="outputs/20260814-125123-block/gradcam.png" alt="Mapas Grad-CAM por classe" width="640">

*Mapas Grad-CAM da classe predita (camada `features.norm5`), três amostras de teste por classe.*

</div>

Em todas as células, a ativação se concentra no corpo celular e cai no fundo da imagem. Isso indica que a decisão não se apoia em características do fundo, uma verificação importante num conjunto em que os recortes compartilham condições de captura. Por outro lado, o mapa de uma célula classificada incorretamente não se distingue dos mapas de células corretas da classe predita: o Grad-CAM mostra **onde** o modelo concentrou a resposta, mas **não sinaliza o erro**.

---

## 🩺 Leitura clínica dos erros

Os 84 erros do padrão **pontilhado nuclear** (AC-4/AC-31/BAC-2/AC-5/BAC-4) se dividem em duas famílias:

| Confusão | Células | Consequência |
|---|:---:|---|
| Pontilhado → Homogêneo (AC-1/BAC-3/AC-29) | 31 | **Conduta convergente**: ambos orientam a suspeita para LES e compartilham parte dos exames confirmatórios. |
| Pontilhado → Nucleolar (AC-8/9/10/BAC-1) | 34 | **Redirecionamento**: aponta para esclerose sistêmica, com exames confirmatórios diferentes. |
| Pontilhado → Centromérico (AC-3) | 16 | **Redirecionamento, o mais custoso**: AC-3 sustenta associação clínica sem exame confirmatório adicional. |

Já os **10 erros Golgi → Nucleolar** levam um achado de relevância clínica pouco estabelecida (AC-22) para uma categoria que desencadeia investigação adicional.

Todos esses 115 erros pesam igual na acurácia. Dois modelos com o mesmo 94,37% podem se comportar de forma muito diferente num laboratório. Daí a necessidade de publicar a matriz de confusão em **contagens absolutas** e lê-la à luz da árvore de classificação.

---

## 🗂 Dataset

Foi usada a versão de nível celular do conjunto público **I3A HEp-2**, introduzido na competição do *International Conference on Image Processing* (ICIP) 2013 e reutilizado no *International Conference on Pattern Recognition* (ICPR) 2014. As imagens foram obtidas do repositório [**Genius-Society/HEp2**](https://huggingface.co/datasets/Genius-Society/HEp2) no Hugging Face (licença MIT): **13.596 células** em interfase já segmentadas, recortes de 78 × 78 px, provenientes de 83 imagens de espécime.

Os seis rótulos do dataset foram **mapeados manualmente** para os padrões de nível **competente** do Consenso Brasileiro, com os respectivos códigos ICAP:

| Rótulo no dataset | Padrão reportado (nível competente) | Código(s) ICAP | Células |
|---|---|---|:---:|
| `Centromere` | Centromérico | AC-3 | 2.741 |
| `Golgi` | Pontilhado citoplasmático polar/tipo Golgi | AC-22 | 724 |
| `Homogeneous` | Quase homogêneo a homogêneo nuclear | AC-1 / BAC-3 / AC-29 | 2.494 |
| `NuMem` | Membrana nuclear | AC-11 / AC-12 | 2.208 |
| `Nucleolar` | Nucleolar | AC-8 / AC-9 / AC-10 / BAC-1 | 2.598 |
| `Speckled` | Pontilhado nuclear | AC-4 / AC-31 / BAC-2 / AC-5 / BAC-4 | 2.831 |

*BAC: códigos transitórios para padrões reconhecidos pelo consenso brasileiro e ainda não categorizados pelo ICAP.*

O nível competente é o que o consenso recomenda quando o analista não consegue diferenciar padrões agrupados sob a mesma categoria. Quatro dos seis agrupamentos reúnem, em nível *expert*, padrões morfologicamente distintos. É esse mapeamento que transforma uma métrica por classe em uma afirmação clínica.

---

## ⚙️ Metodologia

```
datasets/data/<Classe>/*.png      6 classes · 13.596 células · 78×78 px
        │
        ├─ datasets/splits.py         split por blocos: 20 blocos/classe → 14 treino / 3 val / 3 teste
        ├─ transforms/transforms.py   PadToSquare + rotação completa + afim + jitter + erasing
        ├─ models/densenet121.py      DenseNet121 (ImageNet) com cabeça nova de 6 classes
        ├─ training/train.py          train_step / test_step (com AMP)
        └─ training/evaluate.py       acurácia · F1 macro · MCA · matriz de confusão
```

### Divisão por blocos

As células vêm de apenas 83 lâminas. Um split aleatório espalharia células "irmãs" (mesma iluminação, coloração e captura) entre treino e teste, inflando o resultado. Como o dataset não traz o identificador do espécime, mas a numeração dos arquivos segue a ordem de aquisição, cada classe é ordenada pelo id numérico e dividida em **20 blocos contíguos**. Os blocos inteiros são distribuídos 14/3/3, o que resulta em **9.517 treino / 2.038 validação / 2.041 teste**.

### Pré-processamento e aumento de dados

- **`PadToSquare`**: deixa a imagem quadrada com *reflect padding*, sem criar bordas artificiais.
- **`RandomRotationReflect`**: rotação em 360° sobre uma margem refletida, sem cantos pretos (o padrão de fluorescência não tem orientação preferencial).
- Translação/escala afim leve, *color jitter* de brilho e contraste e *random erasing*.
- Redimensionamento para 224 × 224 e normalização ImageNet.

### Treinamento

| Parâmetro | Valor |
|---|---|
| Modelo | DenseNet121 pré-treinada no ImageNet, *fine-tuning* completo |
| Otimizador | AdamW, `weight_decay = 1e-4` |
| Taxas de aprendizado | cabeça `1e-3` · backbone `1e-4` (*discriminative LRs*) |
| Agendador | `CosineAnnealingLR` |
| Perda | Entropia cruzada com pesos inversos à frequência + *label smoothing* 0,1 |
| Batch / épocas | 32 / até 40 |
| Early stopping | paciência 10 sobre o **F1 macro de validação** |
| Precisão mista | AMP (`GradScaler` + `autocast`) quando há GPU |
| Semente | 42 |

---

## 📁 Estrutura do repositório

```
.
├── main.py                    # treino + avaliação no teste → outputs/<timestamp>-block/
├── per_class_eval.py          # métricas por classe, matriz em contagens e confiança
├── plot_confusion_counts.py   # plota a matriz de confusão em contagens absolutas
├── gradcam.py                 # gera a grade de mapas Grad-CAM
├── datasets/
│   ├── lupus_dataset.py       # Dataset PyTorch sobre (caminhos, rótulos)
│   └── splits.py              # block_split e random_split
├── transforms/transforms.py   # transforms customizados e pipelines de treino/teste
├── models/densenet121.py      # criação do modelo e grupos de parâmetros
├── training/
│   ├── train.py               # laços de treino e teste
│   └── evaluate.py            # métricas e gráficos
├── explain/gradcam.py         # utilitários de Grad-CAM
└── outputs/                   # execuções: checkpoints, métricas e figuras
```

---

## 🚀 Como executar

### 1. Ambiente

O projeto usa [uv](https://docs.astral.sh/uv/) e Python 3.13:

```bash
git clone https://github.com/andregarcia0412/HEp-2-cell-classification.git
cd HEp-2-cell-classification
uv sync
```

### 2. Dados

Baixe o dataset em [Genius-Society/HEp2](https://huggingface.co/datasets/Genius-Society/HEp2) e organize as imagens em uma pasta por classe, mantendo os nomes numéricos dos arquivos (a divisão por blocos depende deles):

```
datasets/data/
├── Centromere/
├── Golgi/
├── Homogeneous/
├── NuMem/
├── Nucleolar/
└── Speckled/
```

### 3. Treinar

```bash
uv run main.py
```

Cada execução cria `outputs/<timestamp>-block/` com `best.pth`, `results.json`, `confusion_matrix.png` e `history.png`. Os hiperparâmetros são constantes no topo de `main.py`.

### 4. Avaliar e interpretar

O checkpoint da melhor execução já está versionado em `outputs/20260814-125123-block/best.pth`. Com os dados no lugar, dá para reproduzir a análise do artigo sem treinar de novo:

```bash
uv run per_class_eval.py         # → per_class_metrics.json
uv run plot_confusion_counts.py  # → confusion_matrix_counts.png
uv run gradcam.py                # → gradcam.png
```

> [!TIP]
> Para analisar outra execução, altere a constante `RUN_DIR` no topo de cada script.

---

## ⚠️ Limitações

> [!WARNING]
> **Este não é um dispositivo clínico.** Trata-se de um classificador de pesquisa, em nível de célula.

- As 13.596 células vêm de 83 espécimes. A divisão por blocos **reduz, mas não elimina**, a contaminação entre partições. Os resultados descrevem a generalização **dentro de um mesmo lote de aquisição** e **não são comparáveis** aos 78–83% obtidos pelos melhores métodos do concurso I3A sobre 336 pacientes distintos.
- O laudo laboratorial é emitido **por espécime**, nível que este trabalho não avalia.
- O dataset não contém padrões **negativos, mitóticos ou mistos**: o modelo faz uma escolha forçada entre seis padrões positivos.
- A saída *softmax* não é uma probabilidade calibrada.
- A resolução efetiva continua sendo a do recorte 78 × 78, apesar da entrada em 224 × 224.

### Trabalhos futuros

Incluir padrões negativos, mitóticos e mistos; avaliar em nível de espécime e em outros equipamentos; e usar a confiança da predição como critério de encaminhamento para leitura humana.

---

## 📝 Como citar

Se este trabalho ou este código for útil para você, por favor cite o artigo:

**ABNT**

> GARCIA, A. P.; CASTRO, Á. F. S. de; BARBOSA, F. C.; ARAGÃO JUNIOR, B. R. Classificação de padrões em células HEp-2 com DenseNet121: avaliação por classe. In: ENCONTRO DE INICIAÇÃO À PESQUISA, 32., 2026, Fortaleza. **Anais** [...]. Fortaleza: Universidade de Fortaleza, 2026. ISSN 1808-8449. Disponível em: https://andregarcia.dev.br/pdfs/CLASSIFICACAO%20DE%20PADROES%20EM%20CELULAS%20HEP2%20COM%20DENSENET121.pdf.

**BibTeX**

```bibtex
@inproceedings{garcia2026hep2,
  author    = {Garcia, Andr{\'e} Paiva and Castro, {\'A}gatha Ferreira Sales de and Barbosa, Felipe Cassiano and Arag{\~a}o Junior, Belmondo Rodrigues},
  title     = {Classifica{\c{c}}{\~a}o de padr{\~o}es em c{\'e}lulas {HEp-2} com {DenseNet121}: avalia{\c{c}}{\~a}o por classe},
  booktitle = {XXXII Encontro de Inicia{\c{c}}{\~a}o {\`a} Pesquisa},
  publisher = {Universidade de Fortaleza},
  address   = {Fortaleza, CE},
  year      = {2026},
  issn      = {1808-8449},
  url       = {https://andregarcia.dev.br/pdfs/CLASSIFICACAO%20DE%20PADROES%20EM%20CELULAS%20HEP2%20COM%20DENSENET121.pdf}
}
```

---

## 📚 Referências

- Damoiseaux, J. *et al.* **Clinical relevance of HEp-2 indirect immunofluorescent patterns: the International Consensus on ANA patterns (ICAP) perspective.** *Annals of the Rheumatic Diseases*, 78(7):879–889, 2019. [doi:10.1136/annrheumdis-2018-214436](https://doi.org/10.1136/annrheumdis-2018-214436)
- Cruvinel, W. M. *et al.* **VII Brazilian Consensus guidelines for the detection and interpretation of anti-cell autoantibodies on HEp-2 cells.** *Advances in Rheumatology*, 65, 61, 2025. [doi:10.1186/s42358-025-00493-0](https://doi.org/10.1186/s42358-025-00493-0)
- Hobson, P. *et al.* **Benchmarking human epithelial type 2 interphase cells classification methods on a very large dataset.** *Artificial Intelligence in Medicine*, 65(3):239–250, 2015. [doi:10.1016/j.artmed.2015.08.001](https://doi.org/10.1016/j.artmed.2015.08.001)
- Huang, G. *et al.* **Densely connected convolutional networks.** *CVPR*, 2017. [doi:10.1109/CVPR.2017.243](https://doi.org/10.1109/CVPR.2017.243)
- Selvaraju, R. R. *et al.* **Grad-CAM: visual explanations from deep networks via gradient-based localization.** *ICCV*, 2017. [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
- Mencattini, A. *et al.* **Automatic classification of HEp-2 specimens by explainable deep learning and Jensen-Shannon reliability index.** *Artificial Intelligence in Medicine*, 160, 103030, 2025. [doi:10.1016/j.artmed.2024.103030](https://doi.org/10.1016/j.artmed.2024.103030)
- Schmidt, J. *et al.* **Comparison of manual with artificial intelligence-aided interpretation of ANA HEp-2 IIF assay patterns in a clinical diagnostics lab.** *Clinica Chimica Acta*, 584, 120881, 2026. [doi:10.1016/j.cca.2026.120881](https://doi.org/10.1016/j.cca.2026.120881)
- ICAP: [anapatterns.org](https://anapatterns.org)
- Dataset: [Genius-Society/HEp2](https://huggingface.co/datasets/Genius-Society/HEp2) (Hugging Face, licença MIT)

---

## 🙏 Agradecimentos

Ao **Laboratório Vortex** da Universidade de Fortaleza e ao **Treinamento de Escrita Científica**, pelo suporte à formação e ao desenvolvimento deste trabalho.

---

<div align="center">

Desenvolvido na **Universidade de Fortaleza (UNIFOR)** · Iniciação Científica Voluntária

</div>
