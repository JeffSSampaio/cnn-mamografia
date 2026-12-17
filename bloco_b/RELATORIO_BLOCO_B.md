# Relatório de Auditoria Técnica e Evidências Experimentais (Bloco B)

**Projeto:** Classificação multiclasse de mamografias com CNN (`Benigno`, `Maligno`, `Sem_Tumor`) usando as bases DMID, KAU-BCMD e MIAS  
**Repositório:** `https://github.com/JeffSSampaio/cnn-mamografia.git` (commit HEAD analisado: `1d04bee`)  
**Escopo e Integridade:** Nenhum arquivo original do projeto foi alterado ou apagado. Todos os scripts de auditoria, cópias de modelos, CSVs, logs e este relatório residem exclusivamente em `bloco_b/`.  
**Semente padrão dos testes:** `42`

---

## 1. Ambiente de Execução e Hardware

### 1.1 Sistema Operacional, Hardware e Python
- **Sistema Operacional** (`Get-CimInstance Win32_OperatingSystem` / `[System.Environment]::OSVersion`):
  - `Microsoft Windows 11 Home Single Language` (`Win32NT`, versão `10.0.22631.0`)
  - `platform.platform()`: `Windows-10-10.0.22631-SP0`
- **Processador (`Get-CimInstance Win32_Processor`):** `Intel(R) Core(TM) i7-4700MQ CPU @ 2.40GHz`
- **Adaptadores de vídeo (`Get-CimInstance Win32_VideoController`):**
  - `NVIDIA GeForce GT 740M` (driver `24.21.13.9836`)
  - `Intel(R) HD Graphics 4600` (driver `20.19.15.4531`)
- **Python original do projeto (`venv/pyvenv.cfg`):**
  - `version = 3.10.5` (`home = C:\Users\jeffe\AppData\Local\Programs\Python\Python310`, interpretador base atualmente ausente na máquina).
- **Python utilizado na auditoria (`bloco_b/venv_bb`):**
  - `3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]` (instalado com as **mesmas versões exatas** dos pacotes registrados em `venv/Lib/site-packages/*.dist-info`).

### 1.2 Versões de Bibliotecas (`venv/Lib/site-packages/*.dist-info` e `bloco_b/venv_bb`)
| Pacote | Versão em `venv/` original | Versão executada em `bloco_b/venv_bb` |
|---|---|---|
| `tensorflow` | `2.20.0` | `2.20.0` |
| `keras` | `3.12.0` | `3.12.0` |
| `keras-tuner` | `1.4.8` | — |
| `numpy` | `2.2.6` | `2.2.6` |
| `scikit-learn` | `1.7.2` | `1.7.2` |
| `pandas` | `2.3.3` | `2.3.3` |
| `opencv-python` | `4.13.0.90` | `4.13.0.90` |
| `h5py` | `3.15.1` | `3.15.1` |
| `ml-dtypes` | `0.5.4` | `0.5.4` |
| `kagglehub` | `1.0.0` | — |

### 1.3 Saída literal de TensorFlow / GPU / CUDA / cuDNN
Comando executado (`bloco_b\venv_bb\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"` e `bloco_b/saidas/20_sanidade_metricas.txt` L4–7):
```text
tf.__version__, GPUs: 2.20.0 []
keras: 3.12.0
tf build info: {'is_cuda_build': False, 'is_rocm_build': False, 'is_tensorrt_build': False, 'msvcp_dll_names': 'msvcp140.dll,msvcp140_1.dll'}
tf.test.is_built_with_cuda(): False
```
- **`nvidia-smi`:** **NÃO ENCONTRADO** (`nvidia-smi : O termo 'nvidia-smi' não é reconhecido como nome de cmdlet...`).
- **CUDA (`nvcc --version`, `C:\Program Files\NVIDIA GPU Computing Toolkit`, variáveis `CUDA*`, pacotes `nvidia-*` em `venv/Lib/site-packages`):** **NÃO ENCONTRADO**.
- **cuDNN (variáveis `CUDNN*`, pacotes `cudnn*` em `venv/Lib/site-packages`):** **NÃO ENCONTRADO**.

### 1.4 Evidência de que o treino original rodou em CPU
1. **Ambiente incompatível com GPU:** O `venv/` original usa `tensorflow==2.20.0` em Windows nativo (`is_cuda_build: False`). Desde o TensorFlow 2.11, compilações nativas do TensorFlow para Windows não possuem suporte a GPU CUDA; além disso, não há CUDA Toolkit, cuDNN nem `nvidia-smi` instalados, e a placa física presente (`NVIDIA GeForce GT 740M`, arquitetura Kepler, driver `398.36`) não é compatível com aceleração CUDA em builds recentes.
2. **Duração registrada nos carimbos das planilhas (`planilhas/` e `modelocnn/`):**
   - `planilhas/resultados_treinamento_2026-03-03_00-50-23.xlsx` (`1007 treino | 323 validação`, 16 épocas) foi gravada em `2026-03-03 00:50:23`.
   - `planilhas/resultados_treinamento_2026-03-03_01-37-31.xlsx` (`1007 treino | 323 validação`, 50 épocas) e `modelocnn/Modelo.keras` foram gravados em `2026-03-03 01:37:31–32` — **47 min 08 s** após o término do treino anterior (limite superior de ~56,6 s/época naquela arquitetura menor com 15.651 parâmetros).
   - O treinamento final (`resultados_treinamento_2026-03-03_13-53-10.xlsx` e `modelocnn/ModeloCnn.keras`) foi salvo em `2026-03-03 13:53:11`, na mesma máquina Windows.

---

## 2. Sanidade do Pipeline

### 2.a Normalização idêntica entre treino, validação e teste
**Sim.** Todos os três geradores aplicam exatamente `rescale=1./255` (`0.00392156862745098`), sem centralização ou padronização adicional (`featurewise_center=False`, `samplewise_center=False`, `preprocessing_function=None`). Apenas `datagenTreino` aplica data augmentation geométrica.

Trecho de `modelo.py` (linhas 20–43):
```python
datagenTeste = ImageDataGenerator(rescale=1./255)
...
datagenTreino = ImageDataGenerator(   
    rescale=1./255,  #Transforma Pixels de 0-255 para 0-1
    rotation_range=10, # Rotaciona a imagem em até 10% graus entre -10(esquerda) e +10(direita)
    width_shift_range=0.05,  # Desloca a imagem horizontalmente em até 5% da largura
    height_shift_range=0.05, # Desloca a imagem verticalmente em até 5% da altura
    shear_range=0.05,  # Aplica uma transformação de cisalhamento em até 5%
    zoom_range=0.15,  # Aproxima ou afasta a imagem em até 15%
    horizontal_flip=False,  # Inverte a imagem horizontalmente
    fill_mode='nearest' # Preenche os pixels vazios criados por transformações com o valor do pixel mais próximo
)

datagenVal = ImageDataGenerator(rescale=1./255)
```
Verificação em runtime (`bloco_b/saidas/20_sanidade_metricas.txt` L9–13):
```text
treino: rescale=0.00392156862745098 featurewise_center=False samplewise_center=False featurewise_std=False samplewise_std=False preprocessing_function=None
validacao: rescale=0.00392156862745098 featurewise_center=False samplewise_center=False featurewise_std=False samplewise_std=False preprocessing_function=None
teste: rescale=0.00392156862745098 featurewise_center=False samplewise_center=False featurewise_std=False samplewise_std=False preprocessing_function=None
lote de teste: dtype float32 min 0.0 max 1.0 shape (32, 224, 224, 1)
```

### 2.b `class_indices` dos geradores
Saída obtida em `bloco_b/saidas/20_sanidade_metricas.txt` (L15–19):
```text
train_gen.class_indices = {'Benigno': 0, 'Maligno': 1, 'Sem_Tumor': 2}
val_gen.class_indices   = {'Benigno': 0, 'Maligno': 1, 'Sem_Tumor': 2}
test_gen.class_indices  = {'Benigno': 0, 'Maligno': 1, 'Sem_Tumor': 2}
Idênticos: True
```

### 2.c Uso de `shuffle=False` na validação e no teste (**ACHADO CRÍTICO DE ERRO NO ORIGINAL**)
- **Gerador de teste (`modelo.py` L22–29):** usa **`shuffle=False`**.
- **Gerador de validação (`modelo.py` L63–69):** **NÃO define `shuffle=False`**, assumindo o valor padrão **`shuffle=True`** do `flow_from_directory`.

Trecho literal de `modelo.py`:
```python
# L22-29 (CORRETO)
gerador_teste = datagenTeste.flow_from_directory(
    teste_diretorio,
    target_size=(224, 224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)
...
# L63-69 (BUG: falta shuffle=False)
gerador_val = datagenVal.flow_from_directory(
    validacao_diretorio,
    target_size=(224, 224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
)
```
Na avaliação (`modelo.py` L177–183):
```python
gerador_val.reset()
predicoes = modelocnn.predict(gerador_val)
y_pred = np.argmax(predicoes, axis=1)
y_true = gerador_val.classes
```
**Impacto real demonstrado em cópia (`bloco_b/saidas/20_sanidade_metricas.txt` L79–91):**
- Durante `modelocnn.fit(...)`, o Keras calcula `val_accuracy` corretamente lote a lote sobre os pares `(x, y)` retornados pelo gerador; por isso, `val_accuracy` da Época 1 (`0.474747 = 94/198`) é fidedigna.
- Porém, após o treino, `modelocnn.predict(gerador_val)` gera predições em ordem **embaralhada** (`shuffle=True`), enquanto `gerador_val.classes` mantém os rótulos verdadeiros na **ordem alfabética fixa** dos arquivos. Isso embaralha os pares `(y_true, y_pred)` e corrompe a matriz de confusão de validação e todas as métricas por classe da validação.
- **Antes (procedimento original com `shuffle=True`):**
  - Planilha original (`planilhas/resultados_treinamento_2026-03-03_13-53-10.xlsx`): `[[88, 4, 0], [41, 4, 0], [58, 3, 0]]` (`acurácia = 92/198 = 0.4646`).
  - Reproduzindo o procedimento original com 5 sementes diferentes (`42..46`) sobre o **mesmo modelo salvo `ModeloCnn.keras`**, obtiveram-se 5 matrizes diferentes (`acc` entre `0.4394` e `0.4848`):
    - seed 42: `[[88, 4, 0], [44, 1, 0], [55, 6, 0]]` (`acc = 0.4495`)
    - seed 43: `[[86, 6, 0], [43, 2, 0], [58, 3, 0]]` (`acc = 0.4444`)
    - seed 44: `[[84, 8, 0], [42, 3, 0], [61, 0, 0]]` (`acc = 0.4394`)
    - seed 45: `[[90, 2, 0], [39, 6, 0], [58, 3, 0]]` (`acc = 0.4848`)
    - seed 46: `[[88, 4, 0], [39, 6, 0], [60, 1, 0]]` (`acc = 0.4747`)
- **Depois (avaliação corrigida com `shuffle=False` na cópia de `ModeloCnn.keras`):**
  - Matriz real de validação: **`[[91, 1, 0], [42, 3, 0], [54, 7, 0]]`** (`acurácia = 94/198 = 0.474747`, batendo exatamente com a `val_accuracy` da Época 1 no histórico do treino!).
  - Note que a soma das colunas (distribuição de classes previstas) é invariante à permutação: `[187, 11, 0]` em todos os casos.

*(Nota adicional sobre bug secundário em `teste.py`: o script `teste.py` L12 aponta para `./modelocnn/Modelo.keras` — não `ModeloCnn.keras` — e na linha 45 faz `pred = modelo.predict(img_array)[0][0]`, extraindo um escalar em vez do vetor softmax de 3 posições, caindo no ramo `else` de modelo `sigmoid` legado.)*

### 2.d Distribuição das classes previstas (validação por época e teste)
1. **Treino original (`resultados_treinamento_2026-03-03_13-53-10.xlsx` e `modelocnn/ModeloCnn.keras`):**
   - **Distribuição por época na validação:** **NÃO ENCONTRADA** nos arquivos salvos (a planilha grava apenas `accuracy`, `loss`, `val_accuracy`, `val_loss`, `learning_rate` e `epoch`; o arquivo `.keras` armazena somente os pesos finais restaurados).
   - **Observação factual nas planilhas de `03/03/2026`:**
     - Em `resultados_treinamento_2026-03-03_12-11-53.xlsx` (mesmo protocolo e dataset), `val_accuracy` foi exatamente `0.227273` (`45/198`, suporte exato da classe `Maligno` na validação) em todas as 16 épocas, e a matriz final foi `[[0, 92, 0], [0, 45, 0], [0, 61, 0]]` (**0 Benigno, 198 Maligno, 0 Sem_Tumor**).
     - Em `resultados_treinamento_2026-03-03_13-53-10.xlsx`, da Época 5 até a Época 16, `val_accuracy` permaneceu travada em exatamente `0.227273` (`45/198`), consistente com colapso para a classe `Maligno` (inferido pela coincidência exata com `45/198` e confirmado na replicação abaixo).
   - **Previsões finais do modelo salvo `ModeloCnn.keras` (pesos restaurados da Época 1):**
     - **Validação (`n=198`):** **`187` Benigno | `11` Maligno | `0` Sem_Tumor** (`20_sanidade_metricas.txt` L80).
     - **Teste (`n=203`):** **`192` Benigno | `11` Maligno | `0` Sem_Tumor** (`20_sanidade_metricas.txt` L81).
2. **Replicação instrumentada com semente `42` (`bloco_b/scripts/40_multiseed.py`, histórico em `bloco_b/multiseed/historico_seed42.csv`):**
   - Nesta execução, registrou-se a distribuição das previsões na validação (`shuffle=False`) ao final de **cada época** (e no teste após `EarlyStopping` restaurar a **Época 5**):

| Época | `accuracy` | `val_accuracy` | `val_loss` | `lr` | Prev. `Benigno` | Prev. `Maligno` | Prev. `Sem_Tumor` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4456 | 0.4646 | 1.0823 | 3.00e-4 | 198 | 0 | 0 |
| 2 | 0.5339 | 0.4646 | 1.1116 | 3.00e-4 | 198 | 0 | 0 |
| 3 | 0.5597 | 0.2273 | 1.2505 | 3.00e-4 | 0 | 198 | 0 |
| 4 | 0.5597 | 0.2273 | 1.4518 | 3.00e-4 | 0 | 198 | 0 |
| **5** *(restaurada)* | **0.5027** | **0.4697** | **1.7102** | **3.00e-4** | **155** | **43** | **0** |
| 6 | 0.5823 | 0.2273 | 2.0882 | 3.00e-4 | 0 | 198 | 0 |
| 7 | 0.5823 | 0.2273 | 2.3529 | 1.50e-4 | 0 | 198 | 0 |
| 8 | 0.5737 | 0.2273 | 2.4872 | 1.50e-4 | 0 | 198 | 0 |
| 9 | 0.5823 | 0.2273 | 2.5394 | 1.50e-4 | 0 | 198 | 0 |
| 10 | 0.5931 | 0.2273 | 2.4789 | 1.50e-4 | 0 | 198 | 0 |
| 11 | 0.5759 | 0.2273 | 2.5726 | 1.50e-4 | 0 | 198 | 0 |
| 12 | 0.5867 | 0.2273 | 2.4542 | 7.50e-5 | 0 | 198 | 0 |
| 13 | 0.5727 | 0.2273 | 2.3354 | 7.50e-5 | 0 | 198 | 0 |
| 14 | 0.5953 | 0.2273 | 2.2637 | 7.50e-5 | 0 | 198 | 0 |
| 15 | 0.5888 | 0.2273 | 1.9433 | 7.50e-5 | 0 | 198 | 0 |
| 16 | 0.5705 | 0.2323 | 1.7611 | 7.50e-5 | 1 | 197 | 0 |
| 17 | 0.5899 | 0.2879 | 1.5408 | 3.75e-5 | 21 | 177 | 0 |
| 18 | 0.5888 | 0.3737 | 1.3308 | 3.75e-5 | 70 | 128 | 0 |
| 19 | 0.5867 | 0.4091 | 1.1926 | 3.75e-5 | 89 | 109 | 0 |
| 20 | 0.5877 | 0.4192 | 1.1134 | 3.75e-5 | 106 | 92 | 0 |

- **Distribuição no teste (semente 42, pesos restaurados da época 5):** **`155` Benigno | `48` Maligno | `0` Sem_Tumor** (`bloco_b/multiseed/resultado_seed42.json`). A classe `Sem_Tumor` nunca foi prevista em nenhuma das 20 épocas nem no teste.

### 2.e Teste de sobreajuste em 30 imagens (semente 42, sem augmentation, sem pesos de classe)
Script: `bloco_b/scripts/30_overfit_30imgs.py` (10 imagens por classe sorteadas de `datasseBalanceado/treino`, listadas em `bloco_b/csv/overfit_30_imagens.csv`, `batch_size=32`, 100 épocas, mesma arquitetura de `modelo.py`). Evidência: `bloco_b/saidas/30_overfit_30imgs.txt` e `bloco_b/saidas/30_overfit_resumo.json`.

| Taxa de aprendizado (`Adam`) | Acurácia treino final (`fit`, época 100) | `loss` final (`fit`) | Acurácia máxima no `fit` (época) | Marcos de acurácia no `fit` (ep. 1 / 25 / 50 / 100) | Acurácia em `evaluate` (modo inferência) | Previsões em modo inferência (`B / M / S`) | Tempo (s) |
|---|---:|---:|---:|---|---:|---|---:|
| **`lr = 3e-4`** *(original)* | **`0.7667`** (76,67%) | `0.5332` | `0.9000` (época 96) | `0.4000` / `0.6667` / `0.7333` / `0.7667` | `0.3333` (`loss = 2.0121`) | `[30, 0, 0]` | `588.1` |
| **`lr = 1e-4`** | **`0.5333`** (53,33%) | `0.7667` | `0.8000` (época 78) | `0.4000` / `0.6667` / `0.6667` / `0.5333` | `0.3333` (`loss = 1.3774`) | `[30, 0, 0]` | `477.4` |

**Diagnóstico observado:** mesmo sem augmentation, sem pesos de classe e com apenas 30 imagens por 100 épocas, a arquitetura com `GlobalAveragePooling2D()` + `Dropout(0.25/0.35/0.4)` não atinge 100% de sobreajuste. Além disso, como `30 <= 32` resulta em apenas 1 passo por época (100 atualizações totais), as médias móveis (`momentum=0.99`) das camadas `BatchNormalization` permanecem defasadas em relação às estatísticas do lote, derrubando a acurácia em modo inferência (`evaluate`/`predict`) para `33,33%` (colapso para `Benigno`).

### 2.f Época restaurada pelo `EarlyStopping` e sua `val_accuracy`
Em `modelo.py` L75:
```python
EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max')
```
No histórico oficial (`planilhas/resultados_treinamento_2026-03-03_13-53-10.xlsx`, `bloco_b/csv/historico_treino_original_13-53-10.csv` e `bloco_b/saidas/20_sanidade_metricas.txt` L138–157):
- Foram executadas **16 épocas** (`epoch 1` a `epoch 16`).
- A **Época 1** obteve a maior **`val_accuracy = 0.474747`** (`0.4747474789619446` = `94/198`, e também o menor `val_loss = 1.092691`).
- Nas 15 épocas seguintes (Épocas 2–16), `val_accuracy` caiu (`0.464646` nas épocas 2–3, `0.323232` na época 4 e `0.227273` nas épocas 5–16) sem jamais superar a época 1.
- Portanto, o `EarlyStopping` encerrou o treinamento na Época 16 e **restaurou os pesos da Época 1 (`val_accuracy = 0.474747`)**.
- **Confirmação independente:** a avaliação direta do modelo salvo `modelocnn/ModeloCnn.keras` com `shuffle=False` resulta em `94/198 = 0.474747` (`20_sanidade_metricas.txt` L157), provando que os pesos salvos são os da Época 1 (enquanto o `learning_rate` do otimizador salvo no `.keras` avançou até `3.75e-05` após o `ReduceLROnPlateau` reduzir após a época 16, já que `EarlyStopping` restaura apenas os pesos do modelo).

### 2.g Repetição do protocolo original com semente(s) *(seção separada)*
- **Viabilidade computacional:** Na CPU local (`Intel Core i7-4700MQ`), uma única execução completa do protocolo original (`bloco_b/scripts/40_multiseed.py 42`, `seed=42`, com callback registrando previsões por época) consumiu **`3.232,6 s` (`53 min 53 s`)** para **20 épocas**, com **`154,5 s/época`** em média (variando de `147,15 s` a `171,53 s`, ~154 s de treino/validação + ~7 s de predição do callback). Executar 3 a 5 sementes demandaria ~2,7 a 4,5 horas, tornando múltiplas sementes inviáveis nesta máquina; portanto, realizou-se **1 execução completa com a semente 42**, conforme previsto na instrução da tarefa.
- **Resultado da execução com semente 42 (`bloco_b/multiseed/resultado_seed42.json`, sem sobrescrever nada do original):**
  - Melhor época restaurada pelo `EarlyStopping`: **Época 5** (`best_val_accuracy = 0.469697` = `93/198`).
  - **Validação (`shuffle=False`, n=198):** Acurácia = `0.4697` | Acurácia balanceada = `0.3786` | F1-macro = `0.3047` | Kappa de Cohen = `0.0964` | Matriz `[[82, 10, 0], [34, 11, 0], [39, 22, 0]]`.
  - **Teste (`shuffle=False`, n=203):** Acurácia = `0.4680` | Acurácia balanceada = `0.3830` | F1-macro = `0.3108` | Kappa de Cohen = `0.1008` | Matriz `[[82, 12, 0], [34, 13, 0], [39, 23, 0]]`.

---

## 3. Reprodutibilidade

- **Taxa de aprendizado inicial do Adam (`modelo.py` L160):** `learning_rate=0.0003` (`3e-4`), com `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)`.
- **Normalização usada (`modelo.py` L20, L33, L43):** `rescale=1./255` (imagens em escala de cinza `224x224x1` convertidas de `[0, 255]` para `[0.0, 1.0]`).
- **URL do repositório Git (`git remote -v`):**
  ```text
  origin	https://github.com/JeffSSampaio/cnn-mamografia.git (fetch)
  origin	https://github.com/JeffSSampaio/cnn-mamografia.git (push)
  ```
- **Tempo por época e tempo total de treino:**
  - *Treino original (`13-53-10.xlsx`):* duração não registrada internamente na planilha; em `01-37-31.xlsx` (50 épocas em `datassetModelo`, `1007` imgs), o intervalo entre planilhas indica ≤ `47 min 08 s` (`~56,6 s/época` para a arquitetura menor).
  - *Replicação exata do protocolo de `modelo.py` (semente 42, 20 épocas, `bloco_b/saidas/40_multiseed_seed42.log`):* **`154,5 s/época`** em média (`147,15 s`–`171,53 s`) e **`3.232,6 s` (`53 min 53 s`)** no total.
- **CSV exportados com a lista completa de arquivos (`subconjunto`, `classe`, `arquivo`, `caminho`, `base_regra_nome`, `base_md5`, `origem_md5`, `rotulo_original`, `paciente_ou_id`, `md5`, `sha256`, `bytes`):**
  - Completo (1.330 linhas): `bloco_b/csv/lista_arquivos_treino_validacao_teste.csv`
  - Separados por subconjunto: `bloco_b/csv/lista_treino.csv` (929), `bloco_b/csv/lista_validacao.csv` (198) e `bloco_b/csv/lista_teste.csv` (203).

### `model.summary()` completo de `modelocnn/ModeloCnn.keras`
Evidência: `bloco_b/saidas/21_summary_e_detalhes.txt` (L1–58) e `bloco_b/saidas/20_sanidade_metricas.txt` (L68–75).
```text
Model: "sequential"
┌─────────────────────────────────────────────────────┬────────────────────────────────────────┬───────────────────────┐
│ Layer (type)                                        │ Output Shape                           │               Param # │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ conv2d (Conv2D)                                     │ (None, 224, 224, 32)                   │                   320 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ batch_normalization (BatchNormalization)            │ (None, 224, 224, 32)                   │                   128 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ conv2d_1 (Conv2D)                                   │ (None, 224, 224, 32)                   │                 9,248 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ batch_normalization_1 (BatchNormalization)          │ (None, 224, 224, 32)                   │                   128 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ max_pooling2d (MaxPooling2D)                        │ (None, 112, 112, 32)                   │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ dropout (Dropout)                                   │ (None, 112, 112, 32)                   │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ conv2d_2 (Conv2D)                                   │ (None, 112, 112, 64)                   │                18,496 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ batch_normalization_2 (BatchNormalization)          │ (None, 112, 112, 64)                   │                   256 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ conv2d_3 (Conv2D)                                   │ (None, 112, 112, 64)                   │                36,928 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ batch_normalization_3 (BatchNormalization)          │ (None, 112, 112, 64)                   │                   256 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ max_pooling2d_1 (MaxPooling2D)                      │ (None, 56, 56, 64)                     │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ dropout_1 (Dropout)                                 │ (None, 56, 56, 64)                     │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ global_average_pooling2d (GlobalAveragePooling2D)   │ (None, 64)                             │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ dense (Dense)                                       │ (None, 128)                            │                 8,320 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ dropout_2 (Dropout)                                 │ (None, 128)                            │                     0 │
├─────────────────────────────────────────────────────┼────────────────────────────────────────┼───────────────────────┤
│ dense_1 (Dense)                                     │ (None, 3)                              │                   387 │
└─────────────────────────────────────────────────────┴────────────────────────────────────────┴───────────────────────┘
 Total params: 74,467 (290.89 KB)
 Trainable params: 74,083 (289.39 KB)
 Non-trainable params: 384 (1.50 KB)
```
*(Quando carregado com `compile=True`, o Keras contabiliza ainda `Optimizer params: 148,168` do Adam, totalizando `222,635` parâmetros; os `384` parâmetros não-treináveis correspondem às médias e variâncias móveis das 4 camadas `BatchNormalization`: `64 + 64 + 128 + 128 = 384`.)*

---

## 4. Dados e Classes (`datasseBalanceado/`)

Evidências: `bloco_b/saidas/10_inventario_dados.txt` (L91–145), `bloco_b/saidas/20_sanidade_metricas.txt` (L26–28) e `bloco_b/csv/tab_*.csv`.

### 4.1 Tabela Classe × Subconjunto (`bloco_b/csv/tab_classe_x_subconjunto.csv`)
| Classe | Treino | Validação | Teste | Total |
|---|---:|---:|---:|---:|
| **Benigno** | 431 | 92 | 94 | **617** |
| **Maligno** | 214 | 45 | 47 | **306** |
| **Sem_Tumor** | 284 | 61 | 62 | **407** |
| **Total** | **929** | **198** | **203** | **1.330** |

### 4.2 Tabela Classe × Base de Origem
Pela heurística de prefixos implementada em `ContarPorOrigemBalanceado` (`criar_datasset.py` L537–546) — e, entre parênteses, a atribuição real por hash MD5 contra `Datassets/`:

| Classe | DMID | KAU (regra código / *MD5 real*) | MIAS | DESCONHECIDO (regra código / *MD5 real*) | Total |
|---|---:|---:|---:|---:|---:|
| **Benigno** | 166 | 385 (*387*) | 64 | 2 (*0*) | **617** |
| **Maligno** | 130 | 124 (*124*) | 52 | 0 (*0*) | **306** |
| **Sem_Tumor** | 200 | 0 (*0*) | 207 | 0 (*0*) | **407** |
| **Total** | **496** | **509 (*511*)** | **323** | **2 (*0*)** | **1.330** |

### 4.3 Tabela Subconjunto × Base de Origem (Conferência da Tabela 1 do Artigo)
| Subconjunto | DMID | KAU (código / *MD5 real*) | MIAS | DESCONHECIDO (código / *MD5 real*) | Total |
|---|---:|---:|---:|---:|---:|
| **Treino** | **359** | **348** (*350*) | **220** | **2** (*0*) | **929** |
| **Validação** | **70** | **80** (*80*) | **48** | **0** (*0*) | **198** |
| **Teste** | **67** | **81** (*81*) | **55** | **0** (*0*) | **203** |
| **Total** | **496** | **509** (*511*) | **323** | **2** (*0*) | **1.330** |

**Conferência da Tabela 1 do artigo:** Os números `359/348/220/2` (Treino), `70/80/48/0` (Validação) e `67/81/55/0` (Teste) **batem 100%** com a função `ContarPorOrigemBalanceado` (`criar_datasset.py` L554–598) executada sobre `datasseBalanceado/`.

### 4.4 Pesos de Classe (`compute_class_weight('balanced')`)
Calculados em `modelo.py` L53–61 sobre `gerador_treino.classes` (contagens `[431, 214, 284]`, total `929`):
- Fórmula: $w_c = \frac{N}{K \cdot n_c} = \frac{929}{3 \cdot n_c}$
- **`0` (`Benigno`, $n=431$):** `0.7184841453982985`
- **`1` (`Maligno`, $n=214$):** `1.4470404984423677`
- **`2` (`Sem_Tumor`, $n=284$):** `1.09037558685446`

---

## 5. Mapeamento de Rótulos e Critérios de Seleção

Evidências: `criar_datasset.py` L183–243, L329–398, L442–518; `bloco_b/saidas/10_inventario_dados.txt` L19–88 e L257–301; `bloco_b/saidas/50_verificacoes_extras.txt` L6–25.

### 5.1 Mapeamento por base no código

| Base | Origem do rótulo | Regra no código (arquivo e linhas) | Rótulo original | Classe mapeada | Linhas / Pastas originais | Imagens únicas originais | Arquivos finais em `datasseBalanceado` |
|---|---|---|---|---|---:|---:|---:|
| **DMID** | `planilhas/dadosDMID.xlsx` (aba `Tabela`, col. `Class of abnormality`) | `criar_datasset.py` L344–352 (`CriarDatassetTreinoImagemFullDMIDKAU`) e L131–139 (`SepararPastasSobrepostasDMID`) | `NaN` (vazio, `Type = NORM`) | `Sem_Tumor` | 200 linhas | 200 | **200** |
| | | | `'B'` (Benign) | `Benigno` | 253 linhas | 166 *(145 só B + 20 B+M + 1 B+N)* | **166** |
| | | | `'M'` (Malignant) | `Maligno` | 158 linhas | 130 *(110 só M + 20 B+M)* | **130** |
| | | | `'N'` (NoDefined) | **Descartado (`else: continue`)** | 36 linhas | 35 *(34 só N + 1 B+N)* | **0** |
| **KAU-BCMD** | Subpastas de `Datassets/KAU/` (**BI-RADS**) | `criar_datasset.py` L370–376 (`CriarDatassetTreinoImagemFullDMIDKAU`) | `birads1` (BI-RADS 1) | **Omitido** no pipeline final *(usado só em `DistribuirDatassetKAU` L221)* | 1.865 arqs | 1.865 (481 pac.) | **0** |
| | | | `birads3/king_birads3` (BI-RADS 3) | `Benigno` | 387 arqs | 387 (99 pac.) | **387** *(385 `KAU` + 2 `DESCONHECIDO`)* |
| | | | `birads4` (BI-RADS 4) | `Maligno` | 102 arqs | 102 (33 pac.) | **102** |
| | | | `birads5` (BI-RADS 5) | `Maligno` | 24 arqs | 24 (9 pac.) | **22** *(2 colisões de nome c/ `birads4`)* |
| **MIAS** | `planilhas/mias_info.csv` (col. `SEVERITY`) | `criar_datasset.py` L188–198 (`SepararPastasMiasValidacao`) | `NaN` (vazio, `CLASS = NORM`) | `Sem_Tumor` | 207 linhas | 207 | **207** |
| | | | `'B'` (Benign) | `Benigno` | 69 linhas | 64 *(63 só B + 1 B+M)* | **64** |
| | | | `'M'` (Malignant) | `Maligno` | 54 linhas | 52 *(51 só M + 1 B+M)* | **52** |

*(Observação sobre o KAU-BCMD: confirma-se que a organização por pastas reflete categorias **BI-RADS** (`birads1`, `birads3/king_birads3`, `birads4`, `birads5`), o que também é corroborado pelo mapeamento `birads_map` em `criar_datasset.py` L221, L255–259, L370 e pela função `birads_to_class` em `teste.py` L19–27. No código final `CriarDatassetTreinoImagemFullDMIDKAU` [L370–376], adotou-se `birads3 -> Benigno` e `birads4 / birads5 -> Maligno`, omitindo `birads1`, ao contrário da função anterior não chamada `DistribuirDatassetKAU` [L220–221], que mapeava `birads1 -> Sem_Tumor`, `birads3 -> Benigno`, `birads5 -> Maligno` e não incluía `birads4`.)*

### 5.2 Critério exato pelo qual foram usadas 509 imagens do KAU (vs 5.662) e 496 do DMID (vs 510)
1. **KAU-BCMD (`509` rotuladas como KAU / `511` reais no conjunto final):**
   - **No disco (`Datassets/KAU/`):** existem **2.378** imagens (`1.865` em `birads1`, `387` em `birads3/king_birads3`, `102` em `birads4`, `24` em `birads5`). Os outros ~3.284 arquivos citados para o total público de 5.662 (como eventual `birads2` ou demais subconjuntos) **NÃO FORAM ENCONTRADOS** em `Datassets/KAU/`, nem em `../cnn-mamografia.zip`, nem em commits anteriores do Git.
   - **Seleção em `CriarDatassetTreinoImagemFullDMIDKAU` (`criar_datasset.py` L370–397):**
     - `birads1` (**1.865 imagens**) foi **totalmente excluída** porque a lista `birads_dirs` (L371–376) só lê `birads3`, `birads3/king_birads3`, `birads4` e `birads5`.
     - Restaram **`387 + 102 + 24 = 513`** imagens lidas.
     - **2 imagens de `birads5`** (`2018_BC0022482_ CC_R.png` e `2018_BC0022482_ MLO_R.png`) têm exatamente o **mesmo nome de arquivo** que 2 imagens distintas já copiadas de `birads4` para `Maligno/` (com MD5 diferentes: `da1140c5...` vs `447dde71...` e `2c162701...` vs `1b448f95...`). Por causa da checagem `if not os.path.exists(destino):` (`criar_datasset.py` L395), as 2 de `birads5` foram **puladas**, restando **`511`** arquivos reais do KAU.
     - Desses `511`, **2 arquivos** (`inverted_2017_BC0020742_ CC_L.png` e `inverted_2018_BC0022845_ CC_L.png`, de `birads3/king_birads3`) começam com `'i'` e falham na regra de prefixos (`nome.startswith('d') or nome.startswith('2') or nome.startswith('k')`) de `ContarPorOrigemBalanceado` (L543/L584), sendo contados como `DESCONHECIDO` e deixando exatamente **`509`** atribuídos a `KAU`.
2. **DMID (`496` arquivos vs `510` imagens da base):**
   - `planilhas/dadosDMID.xlsx` (`Tabela`) possui **647 linhas** referentes a **510 imagens únicas** (`IMG001` a `IMG510`). *(Na pasta `Datassets/DMID_PNG/1024/TIFF/` há 511 PNGs porque existe um arquivo extra `IMG279 - Copy.png` sem entrada na planilha, ignorado pelo loop por `dfDMID.iterrows()`.)*
   - Dessas 510 imagens únicas:
     - **34 imagens** possuem **apenas** linhas com `Class of abnormality = 'N'` (`NoDefined`: `IMG018`..`IMG447`, listadas em `10_inventario_dados.txt` L37) e são **excluídas** pelo `else: continue` (`criar_datasset.py` L351–352), restando **`510 - 34 = 476`** imagens únicas aproveitadas (1 delas, `B+N`, tem a linha `N` ignorada e a linha `B` aproveitada).
     - **20 imagens** possuem múltiplas lesões na planilha com rótulos **simultâneos `'B'` e `'M'`** em linhas diferentes (ex.: `IMG001`, `IMG024`, `IMG025`, `IMG061`, `IMG067`, etc.). Como o script itera por linha da planilha e grava `IMGxxx_full.png` dentro da pasta de cada rótulo (`criar_datasset.py` L340–367), essas 20 imagens geraram **2 arquivos cada** (um em `Benigno/` e outro em `Maligno/`).
     - Resultado exato: **`476 + 20 = 496`** arquivos (`166 Benigno + 130 Maligno + 200 Sem_Tumor`).

---

## 6. Duplicatas, Vazamento entre Subconjuntos e Imagens `DESCONHECIDO`

Evidências: `bloco_b/saidas/10_inventario_dados.txt` (L14–18 e L183–255) e `bloco_b/csv/duplicatas_md5_datasseBalanceado.csv`.

### 6.1 Por que o MIAS aparece com 323 imagens se a base original tem 322
- `Datassets/MIAS/` contém **322** arquivos PNG únicos (`mdb001.png` a `mdb322.png`).
- Porém, `planilhas/mias_info.csv` possui **330 linhas** (lesões múltiplas para o mesmo `REFNUM`). Enquanto `mdb005`, `mdb132`, `mdb223`, `mdb226` (todos `B`) e `mdb239`, `mdb249` (todos `M`) repetem o mesmo rótulo e sobrescrevem o mesmo arquivo de destino, o exame **`mdb144`** possui **duas linhas com severidades opostas** no CSV (linhas 147–148):
  - `mdb144,F,MISC,B,233.0,994.0,29.0` → copiado para `validacao/Benigno/MDB144.png`
  - `mdb144,F,MISC,M,313.0,540.0,27.0` → copiado para `validacao/Maligno/MDB144.png`
- Na junção para `dataset_bruto/` e divisão em `datasseBalanceado/`, ambos os arquivos foram mantidos e acabaram caindo no treino:
  - `datasseBalanceado/treino/Benigno/MDB144.png` — MD5 `e44337ca1fa3de34eb833686b7157afa` | SHA-256 `dc7dec8f38c368514f049b45f84c6bc37710f9aaee0f421d87954cfcb50318fc`
  - `datasseBalanceado/treino/Maligno/MDB144.png` — MD5 `e44337ca1fa3de34eb833686b7157afa` | SHA-256 `dc7dec8f38c368514f049b45f84c6bc37710f9aaee0f421d87954cfcb50318fc`

### 6.2 Duplicatas exatas (MD5) e vazamento entre treino, validação e teste
A auditoria de hash MD5 nos 1.330 arquivos de `datasseBalanceado/` encontrou **23 grupos de arquivos idênticos (46 arquivos)**:
- **10 grupos com vazamento direto entre subconjuntos distintos** (`6` entre `treino + validacao`, `3` entre `teste + treino`, `1` entre `teste + validacao`):
  - **8 grupos do DMID** (mesma imagem `_full.png` presente simultaneamente em dois splits com **rótulos conflitantes `Benigno` e `Maligno`**):
    1. `IMG025_full.png` (`md5=6cb1bf591cb50323162297a67def43fd`): `validacao/Benigno` vs `treino/Maligno`
    2. `IMG061_full.png` (`md5=1d8d86461c1825a993046ba98eed1917`): `teste/Benigno` vs `validacao/Maligno`
    3. `IMG068_full.png` (`md5=e407f4e44b07a297696cbd1c1662031f`): `validacao/Benigno` vs `treino/Maligno`
    4. `IMG159_full.png` (`md5=485448fd7ed659f72a85dab368fca249`): `validacao/Benigno` vs `treino/Maligno`
    5. `IMG161_full.png` (`md5=514a86e82b46fefd82f83e503fcce3c0`): `treino/Benigno` vs `validacao/Maligno`
    6. `IMG419_full.png` (`md5=c432a5a351dacc1df30cb55dc547ddaa`): `treino/Benigno` vs `teste/Maligno`
    7. `IMG421_full.png` (`md5=a70583831cba9b71f7f41a05b2992cc3`): `treino/Benigno` vs `teste/Maligno`
    8. `IMG469_full.png` (`md5=e6f954947cf9d0bb7ac0ff090c95b640`): `validacao/Benigno` vs `treino/Maligno`
  - **2 grupos do KAU** (cópias exatas já presentes em `Datassets/KAU/birads3/king_birads3/` com sufixo `_1`):
    9. `2017_BC011081_ CC_R.png` (`treino/Benigno`) e `2017_BC011081_ CC_R_1.png` (`validacao/Benigno`), `md5=270e837f3e2c370fc4e2068d0e8179a8`
    10. `2019_BC0025182_ MLO_R.png` (`treino/Benigno`) e `2019_BC0025182_ MLO_R_1.png` (`teste/Benigno`), `md5=6654bb69d25ff72a868aa9afd297f7d5`
- **13 grupos duplicados dentro do mesmo subconjunto com rótulos conflitantes (`Benigno` + `Maligno`):**
  - `11` no `treino` DMID (`IMG001_full`, `IMG024_full`, `IMG065_full`, `IMG067_full`, `IMG140_full`, `IMG142_full`, `IMG201_full`, `IMG274_full`, `IMG445_full`, `IMG446_full`, `IMG470_full`), `1` no `treino` MIAS (`MDB144.png`) e `1` em `validacao` DMID (`IMG475_full.png`). Total: **21 pares com rótulos conflitantes `Benigno+Maligno`**.
- **Vazamento em nível de paciente/exame (`bloco_b/csv/ids_em_multiplos_subconjuntos.csv`):** como a divisão estratificada em `dividir_dataset_estratificado` (`criar_datasset.py` L478–518) embaralha arquivos soltos em vez de agrupar por paciente, **103 dos 140 pacientes do KAU** (diferentes incidências `CC_L`, `CC_R`, `MLO_L`, `MLO_R` da mesma paciente) e **8 IDs do DMID** aparecem simultaneamente em mais de um subconjunto (treino/validação/teste).

### 6.3 Identificação das 2 imagens "sem origem" (`DESCONHECIDO`)
Ambas pertencem à base **KAU-BCMD** (`Datassets/KAU/birads3/king_birads3/`), com classe `Benigno` (`BI-RADS 3`), mas receberam o prefixo `inverted_` no nome do arquivo na base original:
1. `datasseBalanceado/treino/Benigno/inverted_2017_BC0020742_ CC_L.png`
   - Origem exata: `Datassets/KAU/birads3/king_birads3/inverted_2017_BC0020742_ CC_L.png`
   - `MD5`: `be4626a083e891d8a8a4a053fc7350c8` (`105.303` bytes)
2. `datasseBalanceado/treino/Benigno/inverted_2018_BC0022845_ CC_L.png`
   - Origem exata: `Datassets/KAU/birads3/king_birads3/inverted_2018_BC0022845_ CC_L.png`
   - `MD5`: `6e4df61cd9268e36811f5733a41b08c0` (`319.408` bytes)

Como a função `ContarPorOrigemBalanceado` (`criar_datasset.py` L543 e L584) verifica apenas `nome.startswith('d') or nome.startswith('2') or nome.startswith('k')` para classificar como `KAU`, qualquer nome iniciado por `inverted_` cai no `else: contagem['DESCONHECIDO'] += 1`.

---

## 7. Procedência (Versões do Kaggle) e Descartes

Evidências: `criar_datasset.py` L28–63, `bloco_b/saidas/50_verificacoes_extras.txt` (L1–4, L77–91) e `bloco_b/saidas/01_git_log_stat.txt`.

### 7.1 Slugs do Kaggle e versão do `kagglehub`
Slugs configurados em `criar_datasset.py` (L61–63):
- `orvile/kau-bcmd-mamography-dataset` → `Datassets/KAU` (timestamps em disco: `27/02/2026 10:01–10:05`)
- `orvile/dmid-breast-cancer-mammography-dataset-png` → `Datassets/DMID_PNG` (timestamps em disco: `27/02/2026 10:56`)
- `orvile/mias-dataset` → `Datassets/MIAS` (timestamps em disco: `26/02/2026 21:51`)

**Número da versão de cada espelho do Kaggle:** **NÃO ENCONTRADO** (procurado em `Datassets/` [incluindo arquivos ocultos e metadados], `C:\Users\jeffe\.cache\kagglehub` [pasta inexistente], `C:\Users\jeffe\.kaggle` [pasta inexistente], variáveis de ambiente, `ConsoleHost_history.txt`, histórico do Git e backup `../cnn-mamografia.zip`).  
**Causa técnica verificada no código (`criar_datasset.py` L34–58):** `kagglehub.dataset_download(nome_kaggle, output_dir=temp_dir, force_download=True)` grava o download diretamente em `TEMP_*` (sem passar pelo diretório versionado `~/.cache/kagglehub/datasets/.../versions/<N>`), move as subpastas para `Datassets/` e executa `shutil.rmtree(temp_dir)`, eliminando qualquer registro da versão baixada.

### 7.2 Descartes por arquivos corrompidos ou incompletos
- **Nos arquivos atualmente presentes no disco:** a verificação de todos os PNGs via `PIL.Image.verify()` (`bloco_b/saidas/50_verificacoes_extras.txt` L2–3) acusou **`0` arquivos corrompidos** entre os **4.798** PNGs de `Datassets/` e **`0` arquivos corrompidos** entre os **1.330** PNGs de `datasseBalanceado/`.
- **Nos scripts de pré-processamento (`criar_datasset.py`):**
  - No pipeline final de imagens inteiras (`CriarDatassetTreinoImagemFullDMIDKAU`), todas as 476 imagens DMID elegíveis e todas as 511 imagens KAU selecionadas existiam e foram copiadas sem falha (`NÃO ENCONTRADO` log de erro ou arquivo corrompido).
  - No experimento preliminar com máscaras (`SepararPastasSobrepostasDMID`), **7 linhas** da planilha `dadosDMID.xlsx` (`5 Maligno` e `2 Benigno`: `IMG022, IMG023, IMG081, IMG262, IMG405, IMG406, IMG435`) ficaram sem recorte porque não possuem arquivo correspondente em `Datassets/DMID_PNG/1024/Masks/` (`10_inventario_dados.txt` L305 e `50_verificacoes_extras.txt` L23), além de **36 linhas** (`34` imagens únicas) ignoradas por `Class of abnormality = 'N'`.

### 7.3 Descartes por falta de licença clara e por limite de armazenamento
- **Por falta de licença clara:** **NÃO ENCONTRADO** em scripts, `README.md`, planilhas, mensagens de commit (`01_git_log_stat.txt`) ou backup `../cnn-mamografia.zip`.
- **Por limite de armazenamento:** **NÃO ENCONTRADO** registro de descarte de imagens de treino por limite de disco nos scripts ou logs. *(Nota de histórico Git: o commit `761c596` em `06/02/2026 19:14:58`, com mensagem `"removenddo cache de itens"`, removeu `2.617` arquivos versionados do controle do Git — pasta `DMID_PNG/`, `venv` antigo etc. — sem registrar exclusão de imagens por cota de armazenamento.)*

---

## 8. Conferência das Métricas

Evidências: `bloco_b/saidas/20_sanidade_metricas.txt` (L77–136), `bloco_b/saidas/20_metricas.json`, `bloco_b/csv/metricas_tarefa8.csv` e `bloco_b/saidas/00_dump_planilhas.txt` (L276–341).

### 8.1 Conferência das Matrizes de Confusão
Ordem das classes (`class_indices`): `0 = Benigno`, `1 = Maligno`, `2 = Sem_Tumor`.

- **Conjunto de Teste (`n = 203`):**
  - Esperada (artigo / `13-53-10.xlsx`): `[[91, 3, 0], [43, 4, 0], [58, 4, 0]]`
  - Recalculada com `modelocnn/ModeloCnn.keras` (`shuffle=False`): **`[[91, 3, 0], [43, 4, 0], [58, 4, 0]]`** → **BATE 100%!**
- **Conjunto de Validação (`n = 198`):**
  - Publicada no artigo / `13-53-10.xlsx` (gerada com `gerador_val` em **`shuffle=True`**): `[[88, 4, 0], [41, 4, 0], [58, 3, 0]]`
  - Recalculada com `modelocnn/ModeloCnn.keras` corrigindo para **`shuffle=False`**: **`[[91, 1, 0], [42, 3, 0], [54, 7, 0]]`** → **NÃO BATE célula a célula** devido ao bug `shuffle=True` detalhado na Seção 2.c (as somas das colunas `[187, 11, 0]` e das linhas `[92, 45, 61]` são idênticas; na avaliação corrigida com `shuffle=False`, a diagonal soma `94/198 = 0.474747`, igual à `val_accuracy` registrada na Época 1 do treinamento).

### 8.2 Métricas Globais (Validação e Teste)
| Conjunto | Acurácia | Acurácia Balanceada | F1-macro | Kappa de Cohen | Distribuição Prevista (`B / M / S`) |
|---|---:|---:|---:|---:|---|
| **Validação — matriz publicada (`shuffle=True`)** | `0.4646` (92/198) | `0.3485` | `0.2579` | `0.0240` | `187 / 11 / 0` |
| **Validação — corrigida (`ModeloCnn.keras`, `shuffle=False`)** | **`0.4747`** (94/198) | **`0.3519`** | **`0.2532`** | **`0.0425`** | **`187 / 11 / 0`** |
| **Teste — recalculada e publicada (`shuffle=False`, idênticas)** | **`0.4680`** (95/203) | **`0.3511`** | **`0.2581`** | **`0.0318`** | **`192 / 11 / 0`** |

### 8.3 Precisão, Revocação e F1-score por Classe
| Conjunto | Classe | Suporte | Precisão | Revocação (*Recall*) | F1-score |
|---|---|---:|---:|---:|---:|
| **Validação (matriz publicada, `shuffle=True`)** | `Benigno` | 92 | `0.4706` | `0.9565` | `0.6308` |
| | `Maligno` | 45 | `0.3636` | `0.0889` | `0.1429` |
| | `Sem_Tumor` | 61 | `0.0000` | `0.0000` | `0.0000` |
| **Validação (corrigida, `shuffle=False`)** | `Benigno` | 92 | `0.4866` | `0.9891` | `0.6523` |
| | `Maligno` | 45 | `0.2727` | `0.0667` | `0.1071` |
| | `Sem_Tumor` | 61 | `0.0000` | `0.0000` | `0.0000` |
| **Teste (`shuffle=False`, bate 100%)** | `Benigno` | 94 | `0.4740` | `0.9681` | `0.6364` |
| | `Maligno` | 47 | `0.3636` | `0.0851` | `0.1379` |
| | `Sem_Tumor` | 62 | `0.0000` | `0.0000` | `0.0000` |

---

## 9. Experimento Preliminar e Linha do Tempo

Evidências: histórico do Git (`bloco_b/saidas/01_git_log_stat.txt`), arquivos extraídos do Git e do backup `../cnn-mamografia.zip` (`bloco_b/zip_extraidos/`), `bloco_b/saidas/03_planilha_preliminar_6a31185.txt`, `bloco_b/saidas/00_dump_planilhas.txt` e `bloco_b/saidas/50_verificacoes_extras.txt`.

1. **Fase 1 — Classificação binária e testes iniciais de ROI (jul/2025 – jan/2026, commits `81d8840` a `5e10ffb`):**
   - Scripts preservados no Git (`bloco_b/zip_extraidos/converter_03c2cac.py`, `codigo_ROI_03c2cac.py`, `separar_pastas_4b0f1b3.py`, `modelo_ea173b6.py`): conversão `.pgm -> .png`, recorte/desenho circular de ROI em MIAS, entrada `255x255x1`, `Flatten`, saída `Dense(1, activation='sigmoid')`, `SGD(lr=0.01, momentum=0.9)`.
2. **Fase 2 — Experimento com fragmentos/imagens sobrepostas (ROI mascarada) no DMID para treino e imagens inteiras do MIAS na validação (06/02/2026, commit `6a31185`):**
   - **Arquivos:** `criar_datasset_6a31185.py` (funções `criarBoundingBox`, `sobreporImagens`, `SepararPastas` e `SepararPastasMiasValidacao`), `modelo_6a31185.py`, `bloco_b/zip_extraidos/resultados_treinamentos_6a31185.xlsx` (executado em **`06-02-2026` às `23:35:19`**).
   - **O que foi feito:** No treino, lesões `B` e `M` do DMID passaram por `cv2.bitwise_and` com a máscara binária (`1024/Masks/`), recorte pelo bounding box com margem de 20% e redimensionamento para `224x224` (`164 Benigno + 125 Maligno`, pois 7 linhas não têm máscara), enquanto imagens normais foram usadas inteiras (`200 Sem_Tumor`) → **489 imagens de treino** (comprovado tanto pela simulação em `10_inventario_dados.txt` L304 quanto pela granulometria exata `1/489` das acurácias da planilha em `50_verificacoes_extras.txt` L60). Na validação, usaram-se as **323 imagens inteiras do MIAS** (`64 Benigno, 52 Maligno, 207 Sem_Tumor`, granulometria `1/323` confirmada em `50_verificacoes_extras.txt` L61). Arquitetura em `modelo_6a31185.py`: 4 `Conv2D` (`32/32/64/64`), `Flatten`, `Dense(256)`, `SGD(lr=0.001, momentum=0.9)`, `100 épocas`, `batch_size=32`, métricas `accuracy` e `AUC`.
   - **Resultados (`bloco_b/saidas/03_planilha_preliminar_6a31185.txt`):** forte sobreajuste ao domínio de recortes/DMID e incapacidade de generalizar para mamografias inteiras do MIAS — no treino, `accuracy` subiu de `0.3517` (época 1) até o pico de **`0.8078`** (`AUC = 0.9332`, época 92; `0.7812` na época 100); na validação (MIAS), `val_accuracy` ficou estagnada entre **`0.1796` e `0.2198`** ao longo das 100 épocas (`val_AUC` entre `0.2850` e `0.3058`, e `val_loss` subiu de `1.3553` para `4.3622`, chegando a `5.8381`).
3. **Fase 3 — Organização preliminar `datassetModelo/` (`DMID + KAU` imagens inteiras no treino vs `MIAS` na validação, 03/03/2026 madrugada):**
   - **Arquivos:** pasta `datassetModelo/` no projeto (`1.007` imagens no treino: `496` DMID `_full` + `511` KAU inteiras, sendo `553 Benigno, 254 Maligno, 200 Sem_Tumor`; e `323` imagens MIAS na validação: `64 Benigno, 52 Maligno, 207 Sem_Tumor`), gerada por `CriarPastaTreino()` (`criar_datasset.py` L601–606); planilhas `planilhas/resultados_treinamento_2026-03-03_00-50-23.xlsx` (`00:50:23`), `planilhas/resultados_treinamento_2026-03-03_01-37-31.xlsx` (`01:37:31`) e modelo `modelocnn/Modelo.keras` (`21_summary_e_detalhes.txt` L60–105: `Conv2D(16, 5x5)` + `Conv2D(32, 5x5)` + `GAP` + `Dense(64)`, `15.651` parâmetros treináveis).
   - **Resultados (`00_dump_planilhas.txt` L3–165):**
     - `00-50-23.xlsx` (16 épocas): `val_accuracy` iniciou em `0.6285` (época 1) e despencou para `0.1610–0.1981`, encerrando com matriz `[[1, 1, 62], [0, 0, 52], [6, 0, 201]]` (predição quase toda em `Sem_Tumor`: `7 B / 1 M / 315 S`; recall `Sem_Tumor=0.971`, `Maligno=0.0`, `Benigno=0.016`).
     - `01-37-31.xlsx` (50 épocas): treino atingiu `0.5690` (época 24), mas validação ficou entre `0.1950` e `0.2415`, com matriz `[[55, 2, 7], [45, 0, 7], [182, 2, 23]]` (`282 B / 4 M / 37 S`, acurácia `0.2415`).
4. **Fase 4 — Unificação e divisão estratificada 70/15/15 (`dataset_bruto/` → `datasseBalanceado/`, 03/03/2026 `12:45–13:53`):**
   - `CriarPastaTreinoModelo()` (`criar_datasset.py` L609–612) reuniu `datassetModelo` em `dataset_bruto` e dividiu estratificadamente em `datasseBalanceado` (`929 / 198 / 203`).
   - `resultados_treinamento_2026-03-03_12-11-53.xlsx` (16 épocas): colapso total para `Maligno` (`[[0, 92, 0], [0, 45, 0], [0, 61, 0]]`, `val_accuracy = 0.2273`).
   - `resultados_treinamento_2026-03-03_13-53-10.xlsx` e `modelocnn/ModeloCnn.keras` (`13:53:11`): execução final publicada no artigo (detalhada nas Seções 2, 3 e 8).

*(Observação: o script `criar_datasset.py` ainda contém `criarTestesKAU` [L245–315] para `Datassets/Testes_KAU` e `birads_kau.xlsx`, além de `CriarDatassetTreinoFullSobrepostasDMID` [L402–440] que mistura `_crop` e `_full` no treino; porém essas pastas auxiliares não existem no repositório nem no backup `.zip`.)*

---

## PENDÊNCIAS / NÃO ENCONTRADO

| Item | O que não foi encontrado | Locais pesquisados |
|---|---|---|
| `nvidia-smi`, CUDA Toolkit (`nvcc`) e cuDNN | Ferramentas/bibliotecas NVIDIA CUDA e cuDNN não instaladas no sistema | PATH do Windows (`nvidia-smi`, `nvcc --version`), `C:\Program Files\NVIDIA GPU Computing Toolkit`, variáveis de ambiente `CUDA*`/`CUDNN*`, `venv/Lib/site-packages/` |
| Distribuição das classes previstas **por época** no treino original (`13-53-10.xlsx`) | Não há registro por época das previsões em validação nas planilhas nem pesos intermediários salvos | `planilhas/resultados_treinamento_*.xlsx`, `modelocnn/ModeloCnn.keras`, logs e histórico Git (obtido apenas para a réplica instrumentada `seed=42`) |
| Execução com 3–5 sementes | Inviável no hardware atual (`154,5 s/época` → ~54 min por execução); realizada 1 execução completa (`seed=42`) | Hardware CPU local (`bloco_b/saidas/40_multiseed_seed42.log`) |
| Tempo exato (em segundos) dos treinos originais em `planilhas/` | Os scripts originais não logaram duração por época | `modelo.py`, `planilhas/*.xlsx`, `01_git_log_stat.txt` (inferido apenas limite superior via timestamps das planilhas `00-50-23` vs `01-37-31`) |
| Restante das imagens da base KAU-BCMD (para chegar a 5.662) | Em `Datassets/KAU/` existem apenas 2.378 PNGs (`birads1,3,4,5`); as demais ~3.284 imagens não existem localmente | `Datassets/KAU/`, `../cnn-mamografia.zip`, histórico completo do Git (`01_git_log_stat.txt`) |
| Número da versão de cada dataset no `kagglehub` | Metadado de versão não preservado porque `output_dir=temp_dir` foi apagado via `shutil.rmtree` | `Datassets/*`, `C:\Users\jeffe\.cache\kagglehub` (inexistente), `C:\Users\jeffe\.kaggle` (inexistente), `ConsoleHost_history.txt`, Git, `.zip` |
| Descartes por falta de licença clara e por limite de armazenamento | Nenhum registro, log ou filtro em código documentando descartes por licença ou cota de disco | `criar_datasset.py`, `modelo.py`, `README.md`, `planilhas/*`, `01_git_log_stat.txt`, `../cnn-mamografia.zip` |
| Arquivos físicos de `Datassets/Testes_KAU`, `birads_kau.xlsx` e fragmentos `_crop` em disco | Referenciados em `teste.py` e `criar_datasset.py`, mas inexistentes na pasta atual e no backup `.zip` | Pasta raiz, `Datassets/`, `datassetModelo/`, `../cnn-mamografia.zip` |

---

## Arquivos Gerados em `bloco_b/`

- **Relatório principal:** `bloco_b/RELATORIO_BLOCO_B.md`
- **Scripts de auditoria e experimentos (`bloco_b/scripts/`):**
  - `00_dump_planilhas.py`, `02_zip_listagem.py`, `10_inventario_dados.py`, `20_sanidade_metricas.py`, `30_overfit_30imgs.py`, `40_multiseed.py`, `50_verificacoes_extras.py`, `51_summary_e_detalhes.py`
- **CSVs (`bloco_b/csv/`):**
  - Listas completas de arquivos e metadados: `lista_arquivos_treino_validacao_teste.csv`, `lista_treino.csv`, `lista_validacao.csv`, `lista_teste.csv`, `originais_hash.csv`, `dataset_bruto_hash.csv`, `datassetModelo_hash.csv`
  - Tabelas cruzadas e duplicatas: `tab_classe_x_subconjunto.csv`, `tab_classe_x_base_regra_nome.csv`, `tab_classe_x_base_md5.csv`, `tab_subconjunto_x_base_regra_nome.csv`, `tab_subconjunto_x_base_md5.csv`, `tab_subconjunto_classe_base.csv`, `tab_rotulo_original_x_classe.csv`, `duplicatas_md5_datasseBalanceado.csv`, `ids_em_multiplos_subconjuntos.csv`
  - Métricas e históricos: `metricas_tarefa8.csv`, `predicoes_teste_modelo_salvo.csv`, `predicoes_validacao_modelo_salvo.csv`, `historico_treino_original_13-53-10.csv`, `overfit_30_imagens.csv`, `overfit_historico_lr0.0003.csv`, `overfit_historico_lr0.0001.csv`
- **Replicação semente 42 (`bloco_b/multiseed/`):** `historico_seed42.csv`, `resultado_seed42.json`
- **Saídas textuais e logs (`bloco_b/saidas/`):** `00_dump_planilhas.txt`, `01_git_log_stat.txt`, `02_zip_listagem.txt`, `03_planilha_preliminar_6a31185.txt`, `10_inventario_dados.txt`, `20_sanidade_metricas.txt`, `20_metricas.json`, `21_summary_e_detalhes.txt`, `30_overfit_30imgs.txt`, `30_overfit_resumo.json`, `40_multiseed_seed42.log`, `50_verificacoes_extras.txt`
- **Cópias isoladas de modelos e arquivos históricos (`bloco_b/modelos_copia/`, `bloco_b/zip_extraidos/`):** cópias de `ModeloCnn.keras`, `Modelo.keras` e scripts/planilha extraídos do histórico Git e do backup `.zip`.
- **Ambiente Python isolado:** `bloco_b/venv_bb/`
