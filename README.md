# Auditoria de Dados e Diagnóstico de Falha na Classificação Multiclasse de Mamografias Completas com CNN

Repositório de código, scripts de auditoria e listas de partição do estudo de caso com espelhos públicos das bases **DMID**, **KAU-BCMD** e **MIAS** (1.330 arquivos PNG em três classes: `Benigno`, `Maligno` e `Sem_Tumor`).

## Estrutura do Repositório

- `criar_datasset.py` — download via `kagglehub`, conversão de rótulos, unificação (`dataset_bruto/`) e divisão estratificada 70/15/15 por arquivo (`datasseBalanceado/`, `seed=42`).
- `modelo.py` — definição e treinamento da CNN (74.467 parâmetros; 74.083 treináveis) com `ImageDataGenerator`, pesos de classe (`balanced`), `Adam(lr=3e-4)`, `EarlyStopping` e `ReduceLROnPlateau`, exportando resultados para `planilhas/`.
- `planilhas/` — metadados originais utilizados no mapeamento (`dadosDMID.xlsx`, `mias_info.csv`) e históricos de treinamento gerados em `03/03/2026` (`resultados_treinamento_2026-03-03_13-53-10.xlsx` corresponde ao modelo principal avaliado no artigo).
- `bloco_b/scripts/` — scripts somente-leitura de auditoria e diagnóstico pós-experimento:
  - `10_inventario_dados.py` — auditoria por hash MD5 e SHA-256 dos 1.330 arquivos, detecção de cópias idênticas entre classes/subconjuntos, cruzamento de identificadores de paciente (`ANO_BC...`, KAU-BCMD) e de exame (`IMG...`, DMID) e exportação das listas de partição.
  - `20_sanidade_metricas.py` — reavaliação do modelo salvo (`modelocnn/ModeloCnn.keras`, pesos restaurados da 1ª época) com `shuffle=False` nos conjuntos de validação e teste (corrigindo a ausência de `shuffle=False` em `gerador_val` de `modelo.py`).
  - `30_overfit_30imgs.py` — teste de sanidade (sobreajuste em 30 imagens, 10 por classe, sem aumento de dados nem pesos de classe, 100 épocas, `lr=3e-4` e `lr=1e-4`, avaliado também em modo de inferência).
  - `40_multiseed.py` — repetição instrumentada do protocolo de treinamento com semente fixada (`seed=42`), registrando a distribuição das classes previstas na validação ao final de cada época.
  - `60_avaliar_treino_inferencia.py` — avaliação direta do modelo salvo da 1ª época (`ModeloCnn.keras`) em modo de inferência (`training=False`, `rescale=1./255`, sem aumento de dados, `shuffle=False`) sobre as 929 imagens do conjunto de treinamento.
- `bloco_b/csv/` — listas completas dos arquivos de `treino` (929), `validacao` (198) e `teste` (203) com hashes MD5/SHA-256, tabelas cruzadas, duplicatas e predições exportadas.
- `bloco_b/saidas/` e `bloco_b/multiseed/` — logs textuais e arquivos JSON gerados pelos scripts diagnósticos.
- `teste.py` e `interface.py` — scripts auxiliares de fases preliminares do projeto (não utilizados nos resultados reportados no artigo).

## Requisitos de Ambiente

Experimento original executado em Windows 11 (CPU Intel Core i7-4700MQ, sem suporte CUDA nativo) com as seguintes versões principais:

- Python `3.10.5` (treino original) / `3.11.9` (auditoria em `venv_bb`, com as mesmas versões das bibliotecas abaixo)
- `tensorflow==2.20.0`
- `keras==3.12.0`
- `numpy==2.2.6`
- `pandas==2.3.3`
- `scikit-learn==1.7.2`
- `opencv-python==4.13.0.90`
- `kagglehub==1.0.0`
- `openpyxl` / `xlsxwriter` / `pillow`

## Como Reproduzir

1. **Preparação das bases** (requer credenciais/acesso público aos espelhos do Kaggle listados em `criar_datasset.py`):
   ```bash
   python criar_datasset.py
   ```
   *(Observação: para recriar as pastas a partir dos downloads em `Datassets/`, descomente `CriarPastaTreinoModelo()` ao final de `criar_datasset.py`. As listas exatas da partição analisada no artigo já estão registradas em `bloco_b/csv/lista_treino.csv`, `lista_validacao.csv` e `lista_teste.csv`.)*

2. **Treinamento original:**
   ```bash
   python modelo.py
   ```

3. **Auditoria completa da base unificada (MD5/SHA-256, rótulos conflitantes e sobreposição de pacientes/exames):**
   ```bash
   python bloco_b/scripts/10_inventario_dados.py
   ```

4. **Reavaliação determinística (`shuffle=False`) na validação e no teste:**
   ```bash
   python bloco_b/scripts/20_sanidade_metricas.py
   ```

5. **Teste de sanidade com 30 imagens (100 épocas):**
   ```bash
   python bloco_b/scripts/30_overfit_30imgs.py
   ```

6. **Segunda execução instrumentada (`seed=42`, distribuição por época):**
   ```bash
   python bloco_b/scripts/40_multiseed.py 42
   ```

7. **Avaliação do modelo da 1ª época sobre o conjunto de treino em modo de inferência:**
   ```bash
   python bloco_b/scripts/60_avaliar_treino_inferencia.py
   ```
