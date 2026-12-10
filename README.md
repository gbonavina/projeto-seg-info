# Basta re-salvar: como um JPEG engana detectores de adulteração de imagens treinados no CASIA v2.0

Projeto final de **Análise Forense Digital** (ICT/UNIFESP). Avaliação e comparação de múltiplos
detectores de adulteração de imagens (CNN própria, ResNet-18, ViT-B/16 e Random Forest, com entrada
RGB ou ELA) no conjunto **CASIA v2.0**, sob um protocolo de avaliação que controla atalhos do conjunto
de dados.

- **Artigo:** [`paper/main.pdf`](paper/main.pdf) (fonte LaTeX em `paper/main.tex`)
- **Slides:** [`presentation/apresentacao.pdf`](presentation/apresentacao.pdf)
- **Relatório técnico detalhado:** [`experiments/03_compression_and_leakage_controls.md`](experiments/03_compression_and_leakage_controls.md)

## Resumo

No CASIA v2.0, o formato e a qualidade JPEG do arquivo revelam a classe: as imagens adulteradas estão
em TIFF sem compressão ou JPEG de qualidade 93, e as autênticas em JPEG de qualidade 84 ou 90. Uma regra
que lê apenas esses metadados, sem olhar um pixel, acerta **97,5%** do teste. Além disso, 98,8% das
adulteradas de teste da divisão aleatória usual foram montadas com imagens presentes no treino.

Consequências mostradas no trabalho:

| | Protocolo usual | Protocolo controlado (proposto) |
|---|---|---|
| Melhor modelo | ResNet-18 ImageNet + ELA | ResNet-18 ImageNet + RGB |
| Acurácia / ROC-AUC no CASIA v2.0 | 0,922 / 0,982 | **0,771 / 0,851** |
| Adulteradas detectadas após re-salvar em JPEG | cai de 92% para 5–30% | 83–84% |
| ROC-AUC no conjunto Columbia (sem retreino) | 0,721 | 0,801 |

O protocolo controlado divide os dados por imagem de origem, recomprime as duas classes com uma
qualidade JPEG sorteada independentemente da classe e dá às autênticas o mesmo histórico de compressão
das adulteradas.

## Estrutura do repositório

```
src/
  preprocessing.py    carregamento do CASIA v2.0, divisão estratificada, amostrador de lotes
  casia2_meta.py      qualidade JPEG por arquivo, imagens de origem, divisão agrupada (Louvain)
  pipeline.py         protocolos de avaliação (recompressão, histórico de compressão, cache)
  cnn_model.py        CNN própria
  vit_model.py        ViT-B/16 (torchvision) com nova cabeça e ajuste parcial
  native.py           visões em resolução nativa (experimento não incluído no artigo)
utils/ela.py          Análise de Nível de Erro (ELA)
descriptors/          descritores clássicos para o Random Forest (Experimento 02)
scripts/
  compression_audit.py   auditoria: composição, regra só com metadados, vazamento de origem
  run_protocol.py        treina e avalia um modelo num protocolo (e prepara o cache)
  run_all.py             executa todas as combinações protocolo x modelo x entrada x semente
  rf_protocol.py         Random Forest em todos os protocolos
  eval_history.py        teste com histórico de compressão casado (modelos já treinados)
  cross_dataset_eval.py  teste no conjunto Columbia, sem retreino
  protocol_report.py     tabelas-resumo (results/protocols_summary.json)
  paper_assets.py        gera todos os números, tabelas e figuras do artigo e dos slides
  gradcam_eval.py        análise de localização por Grad-CAM (fora da versão final do artigo)
  train_vit.py, attention_maps.py, per_format_eval.py   Experimento 01 (ViT)
experiments/          relatórios dos Experimentos 01, 02 e 03 e referências (references.bib)
results/              resultados em JSON (probabilidades por imagem de cada modelo)
paper/                artigo (LaTeX, figuras e números gerados)
presentation/         slides (Beamer)
ipynb/                notebooks dos experimentos iniciais (CNN)
```

## Requisitos

- Python 3.14 e [uv](https://docs.astral.sh/uv/) (as dependências estão em `pyproject.toml` / `uv.lock`)
- GPU com CUDA para treinar as redes (os experimentos usaram 2× NVIDIA RTX A6000)
- ~45 GB livres em disco para o cache de imagens pré-processadas (`data/cache/protocols`)
- LaTeX (pdflatex, latexmk, IEEEtran e o tema metropolis do Beamer) para compilar artigo e slides

```bash
uv sync
```

Versões usadas: PyTorch 2.14, torchvision 0.29, scikit-learn 1.9, scikit-image 0.26, NetworkX 3.6
(instalado como dependência do scikit-image), Pillow 12.3, NumPy 2.5.

## Bases de dados

As bases não estão no repositório. Coloque-as em `data/` com a estrutura abaixo.

### CASIA v2.0

O site original do CASIA (Dong, Wang e Tan, 2013) não está mais disponível. O conjunto revisado
(imagens + máscaras, ~2,6 GB) é distribuído por Pham et al. no repositório
<https://github.com/namtpham/casia2groundtruth>, com download em <https://bit.ly/2QazgkG>
(versão revisada de 2022/04/14, com nomes de arquivo corrigidos).

```
data/CASIA2/
  Au/                      7.491 imagens autênticas
  Tp/                      5.123 imagens adulteradas
  CASIA 2 Groundtruth/     máscaras *_gt.png (usadas só por scripts/gradcam_eval.py)
```

### Columbia Uncompressed Image Splicing Detection

Hsu e Chang (ICME 2006). Download mediante formulário em
<https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/>. O arquivo contém
`4cam_auth.tar.bz2` e `4cam_splc.tar.bz2`; extraia-os em:

```
data/columbia/
  4cam_auth/     183 imagens autênticas (TIFF)
  4cam_splc/     180 imagens emendadas (TIFF)
```

## Como reproduzir

Todos os comandos são executados na raiz do repositório. Tempos aproximados com 2× RTX A6000.

```bash
# 1. Auditoria do CASIA v2.0 (minutos)  -> results/compression_audit.json
uv run python scripts/compression_audit.py

# 2. Pré-processa e guarda em cache todas as visões das imagens (~40 min, ~45 GB)
uv run python scripts/run_protocol.py --prepare

# 3. Redes: 4 modelos x 2 entradas x 3 sementes em cada protocolo (~2,5 h para os 4 primeiros)
uv run python scripts/run_all.py
uv run python scripts/run_all.py --protocols grouped_hist     # protocolo controlado (~45 min)

# 4. Random Forest em todos os protocolos (CPU, ~1-2 h)
uv run python scripts/rf_protocol.py
uv run python scripts/rf_protocol.py --protocols grouped_hist

# 5. Teste com histórico de compressão casado (modelos já treinados)
uv run python scripts/eval_history.py

# 6. Teste no conjunto Columbia
uv run python scripts/cross_dataset_eval.py --auth-dir data/columbia/4cam_auth --tamp-dir data/columbia/4cam_splc
uv run python scripts/cross_dataset_eval.py --auth-dir data/columbia/4cam_auth --tamp-dir data/columbia/4cam_splc \
    --protocols random_raw --view norm --name columbia_p0_norm

# 7. Tabelas, números e figuras do artigo e dos slides
uv run python scripts/protocol_report.py
uv run python scripts/paper_assets.py

# 8. Artigo e slides
(cd paper && latexmk -pdf main.tex)
(cd presentation && latexmk -pdf apresentacao.tex)
```

Nomes internos dos protocolos usados pelos scripts:

| Nome no código | Nome no artigo |
|---|---|
| `random_raw` | protocolo usual |
| `grouped_raw` | sem vazamento de origem |
| `random_norm` | sem atalho de compressão |
| `grouped_norm` | divisão agrupada + recompressão |
| `grouped_hist` | protocolo controlado |

Para treinar ou avaliar um único modelo:

```bash
uv run python scripts/run_protocol.py --protocol grouped_hist --model resnet18_pt --input rgb --seed 0
```

Modelos disponíveis: `cnn`, `resnet18` (do zero), `resnet18_pt` (ImageNet), `vit` (ViT-B/16 ImageNet).
Os checkpoints (`models/`, ~13 GB) não estão no repositório por causa do tamanho; são recriados pelos
comandos acima.

Os resultados de todas as execuções (probabilidade de cada imagem de teste, para cada modelo, protocolo
e semente, e os logs de treino) estão compactados em `results/raw_runs.tar.gz`. Para regerar as tabelas
e figuras do artigo **sem retreinar nada**:

```bash
tar -xzf results/raw_runs.tar.gz          # recria results/protocols/ e results/history_eval/
uv run python scripts/protocol_report.py
uv run python scripts/paper_assets.py
```

Os resumos já estão descompactados em `results/`: `compression_audit.json`, `protocols_summary.json`
e `cross_dataset/`.

## Código de terceiros e créditos

Todo o código deste repositório foi escrito para este projeto. Ele usa as seguintes bibliotecas e
recursos, citados no artigo:

- **PyTorch e torchvision** (Paszke et al., 2019): treinamento; arquiteturas ResNet-18 e ViT-B/16 e
  seus pesos pré-treinados no ImageNet (`IMAGENET1K_V1`).
- **scikit-learn** (Pedregosa et al., 2011): Random Forest, árvore de decisão, métricas,
  `StratifiedGroupKFold`.
- **scikit-image** (van der Walt et al., 2014): descritores LBP, GLCM e HOG.
- **NetworkX** (Hagberg et al., 2008): comunidades de Louvain (Blondel et al., 2008) para a divisão agrupada.
- **Pillow**: leitura de imagens e compressão JPEG.
- **ELA** segue a técnica descrita por Krawetz (2007).
- Bases de dados: CASIA v2.0 (Dong et al., 2013), máscaras de Pham et al., Columbia (Hsu e Chang, 2006).

A lista completa de referências está em [`experiments/references.bib`](experiments/references.bib).
