# -*- coding: utf-8 -*-
"""
Bloco B - Tarefas 1, 2(a,b,c,d,f), 3 (summary/lr) e 8.
- Reconstrói os geradores EXATAMENTE como em modelo.py (lendo as pastas originais, somente leitura).
- Carrega uma CÓPIA de modelocnn/ModeloCnn.keras (bloco_b/modelos_copia/).
- Recalcula as matrizes de confusão com shuffle=False (correto) e reproduz o comportamento
  original do gerador de validação (shuffle=True, padrão do Keras) para mostrar o erro.
Executar: bloco_b/venv_bb/Scripts/python.exe bloco_b/scripts/20_sanidade_metricas.py
"""
import os, sys, json, shutil, platform, io, contextlib
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'bloco_b', 'saidas'); os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(BASE, 'bloco_b', 'csv'); os.makedirs(CSV, exist_ok=True)
LOG = open(os.path.join(OUT, '20_sanidade_metricas.txt'), 'w', encoding='utf-8')
def p(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()

import tensorflow as tf
import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, precision_recall_fscore_support, classification_report)

SEED = 42
tf.keras.utils.set_random_seed(SEED)

p('=== TAREFA 1: AMBIENTE (execução de verificação, venv bloco_b/venv_bb) ===')
p('platform:', platform.platform()); p('python:', sys.version)
p('tf.__version__, GPUs:', tf.__version__, tf.config.list_physical_devices('GPU'))
p('keras:', keras.__version__)
p('tf build info:', dict(tf.sysconfig.get_build_info()))
p('tf.test.is_built_with_cuda():', tf.test.is_built_with_cuda())

treino_dir = os.path.join(BASE, 'datasseBalanceado', 'treino')
val_dir = os.path.join(BASE, 'datasseBalanceado', 'validacao')
teste_dir = os.path.join(BASE, 'datasseBalanceado', 'teste')

# ---- cópia literal da configuração de modelo.py (L20-69)
datagenTeste = ImageDataGenerator(rescale=1./255)
gerador_teste = datagenTeste.flow_from_directory(teste_dir, target_size=(224, 224), color_mode='grayscale',
                                                 batch_size=32, class_mode='categorical', shuffle=False)
datagenTreino = ImageDataGenerator(rescale=1./255, rotation_range=10, width_shift_range=0.05, height_shift_range=0.05,
                                   shear_range=0.05, zoom_range=0.15, horizontal_flip=False, fill_mode='nearest')
datagenVal = ImageDataGenerator(rescale=1./255)
gerador_treino = datagenTreino.flow_from_directory(treino_dir, target_size=(224, 224), color_mode='grayscale',
                                                   class_mode='categorical', batch_size=32)
gerador_val = datagenVal.flow_from_directory(val_dir, target_size=(224, 224), color_mode='grayscale',
                                             batch_size=32, class_mode='categorical')  # SEM shuffle=False, como no original

p('\n=== TAREFA 2a: normalização ===')
for n, g in [('treino', datagenTreino), ('validacao', datagenVal), ('teste', datagenTeste)]:
    p(f'{n}: rescale={g.rescale} featurewise_center={g.featurewise_center} samplewise_center={g.samplewise_center} '
      f'featurewise_std={g.featurewise_std_normalization} samplewise_std={g.samplewise_std_normalization} preprocessing_function={g.preprocessing_function}')
xb, _ = gerador_teste[0]
p('lote de teste: dtype', xb.dtype, 'min', float(xb.min()), 'max', float(xb.max()), 'shape', xb.shape)

p('\n=== TAREFA 2b: class_indices ===')
p('train_gen.class_indices =', gerador_treino.class_indices)
p('val_gen.class_indices   =', gerador_val.class_indices)
p('test_gen.class_indices  =', gerador_teste.class_indices)
p('Idênticos:', gerador_treino.class_indices == gerador_val.class_indices == gerador_teste.class_indices)

p('\n=== TAREFA 2c: shuffle ===')
p('gerador_treino.shuffle =', gerador_treino.shuffle)
p('gerador_val.shuffle    =', gerador_val.shuffle, '(modelo.py L63-69 não passa shuffle -> padrão True)')
p('gerador_teste.shuffle  =', gerador_teste.shuffle)

p('\n=== TAREFA 4 (complemento): pesos de classe (compute_class_weight balanced) ===')
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(gerador_treino.classes)
pesos = compute_class_weight(class_weight='balanced', classes=classes, y=gerador_treino.classes)
p('contagem treino:', np.bincount(gerador_treino.classes).tolist(), '| val:', np.bincount(gerador_val.classes).tolist(),
  '| teste:', np.bincount(gerador_teste.classes).tolist())
p('class_weights =', {int(k): float(v) for k, v in zip(classes, pesos)})

# ---- modelo salvo (cópia)
cp_dir = os.path.join(BASE, 'bloco_b', 'modelos_copia'); os.makedirs(cp_dir, exist_ok=True)
for f in ['ModeloCnn.keras', 'Modelo.keras']:
    shutil.copy2(os.path.join(BASE, 'modelocnn', f), os.path.join(cp_dir, f))
modelo = keras.models.load_model(os.path.join(cp_dir, 'ModeloCnn.keras'))
p('\n=== TAREFA 3: model.summary() de modelocnn/ModeloCnn.keras (cópia) ===')
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    modelo.summary(line_length=110)
p(buf.getvalue())
tr = int(sum(np.prod(v.shape) for v in modelo.trainable_weights)); ntr = int(sum(np.prod(v.shape) for v in modelo.non_trainable_weights))
p('parâmetros treináveis:', tr, '| não treináveis:', ntr, '| total:', tr + ntr)
try:
    oc = modelo.optimizer.get_config()
    p('optimizer salvo:', {k: oc[k] for k in oc if k in ('name', 'learning_rate', 'beta_1', 'beta_2', 'epsilon', 'amsgrad')})
    p('optimizer.iterations salvas (nº de passos de treino):', int(modelo.optimizer.iterations.numpy()))
except Exception as e:
    p('optimizer: erro ao ler', e)

NOMES = ['Benigno', 'Maligno', 'Sem_Tumor']
def metricas(y_t, y_p, rotulo):
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
    pr, rc, f1, sup = precision_recall_fscore_support(y_t, y_p, labels=[0, 1, 2], zero_division=0)
    d = dict(conjunto=rotulo, n=int(len(y_t)), acuracia=accuracy_score(y_t, y_p),
             acuracia_balanceada=balanced_accuracy_score(y_t, y_p), f1_macro=f1_score(y_t, y_p, average='macro', zero_division=0),
             kappa=cohen_kappa_score(y_t, y_p), matriz=cm.tolist(),
             previsoes_por_classe=dict(zip(NOMES, np.bincount(y_p, minlength=3).tolist())))
    for i, n in enumerate(NOMES):
        d[f'precisao_{n}'], d[f'revocacao_{n}'], d[f'f1_{n}'], d[f'suporte_{n}'] = float(pr[i]), float(rc[i]), float(f1[i]), int(sup[i])
    return d

def cm_para_y(cm):
    yt, yp = [], []
    for i in range(3):
        for j in range(3):
            yt += [i] * cm[i][j]; yp += [j] * cm[i][j]
    return np.array(yt), np.array(yp)

ESP_VAL = [[88, 4, 0], [41, 4, 0], [58, 3, 0]]
ESP_TESTE = [[91, 3, 0], [43, 4, 0], [58, 4, 0]]

p('\n=== TAREFA 8: predições reais com o modelo salvo ===')
res = []
# teste (shuffle=False, como no original)
gerador_teste.reset(); pt = modelo.predict(gerador_teste, verbose=0); ypt = pt.argmax(1); ytt = gerador_teste.classes
m_teste = metricas(ytt, ypt, 'teste (modelo salvo, shuffle=False)'); res.append(m_teste)
p('Teste: matriz recalculada =', m_teste['matriz'], '| esperada =', ESP_TESTE, '| BATE:', m_teste['matriz'] == ESP_TESTE)
# validação correta
gv_ok = datagenVal.flow_from_directory(val_dir, target_size=(224, 224), color_mode='grayscale', batch_size=32,
                                       class_mode='categorical', shuffle=False)
pv = modelo.predict(gv_ok, verbose=0); ypv = pv.argmax(1); ytv = gv_ok.classes
m_val = metricas(ytv, ypv, 'validacao CORRIGIDA (modelo salvo, shuffle=False)'); res.append(m_val)
p('Validação (shuffle=False): matriz =', m_val['matriz'], '| esperada (artigo) =', ESP_VAL, '| BATE:', m_val['matriz'] == ESP_VAL)
p('  distribuição prevista na validação (correta):', m_val['previsoes_por_classe'])
p('  distribuição prevista no teste:', m_teste['previsoes_por_classe'])
p('  somas das colunas da matriz do artigo (=distribuição prevista, invariante à ordem):', np.array(ESP_VAL).sum(0).tolist())
p('  somas das linhas da matriz do artigo (=suporte real):', np.array(ESP_VAL).sum(1).tolist())

# reprodução do erro original: predict em gerador com shuffle=True comparado com .classes (ordem alfabética)
p('\n--- Reprodução do procedimento ORIGINAL (gerador_val com shuffle=True; y_true = gerador_val.classes) ---')
bug = []
for s in range(5):
    np.random.seed(SEED + s)
    gv_bug = datagenVal.flow_from_directory(val_dir, target_size=(224, 224), color_mode='grayscale', batch_size=32,
                                            class_mode='categorical', seed=SEED + s)
    gv_bug.reset(); pb = modelo.predict(gv_bug, verbose=0).argmax(1)
    cmb = confusion_matrix(gv_bug.classes, pb, labels=[0, 1, 2]).tolist()
    bug.append(cmb)
    p(f'  repetição {s} (seed {SEED + s}): matriz = {cmb} | acc = {np.trace(np.array(cmb)) / 198:.4f}')
p('  -> as linhas mudam a cada embaralhamento; as colunas somam sempre', np.array(bug[0]).sum(0).tolist())

# métricas a partir das matrizes publicadas (sem modelo)
yt, yp = cm_para_y(ESP_VAL); m = metricas(yt, yp, 'validacao (matriz publicada)'); res.append(m)
yt, yp = cm_para_y(ESP_TESTE); m = metricas(yt, yp, 'teste (matriz publicada)'); res.append(m)

df = pd.DataFrame(res)
df.to_csv(os.path.join(CSV, 'metricas_tarefa8.csv'), index=False, encoding='utf-8-sig')
p('\nTabela de métricas:'); p(df.drop(columns=['matriz']).T.to_string())
p('\nclassification_report validação corrigida:\n' + classification_report(ytv, ypv, target_names=NOMES, zero_division=0, digits=4))
p('classification_report teste:\n' + classification_report(ytt, ypt, target_names=NOMES, zero_division=0, digits=4))

pd.DataFrame({'arquivo': gerador_teste.filenames, 'y_true': ytt, 'y_pred': ypt,
              'p_Benigno': pt[:, 0], 'p_Maligno': pt[:, 1], 'p_Sem_Tumor': pt[:, 2]}).to_csv(
    os.path.join(CSV, 'predicoes_teste_modelo_salvo.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame({'arquivo': gv_ok.filenames, 'y_true': ytv, 'y_pred': ypv,
              'p_Benigno': pv[:, 0], 'p_Maligno': pv[:, 1], 'p_Sem_Tumor': pv[:, 2]}).to_csv(
    os.path.join(CSV, 'predicoes_validacao_modelo_salvo.csv'), index=False, encoding='utf-8-sig')

p('\n=== TAREFA 2f: EarlyStopping (do histórico em planilhas/resultados_treinamento_2026-03-03_13-53-10.xlsx) ===')
h = pd.read_excel(os.path.join(BASE, 'planilhas', 'resultados_treinamento_2026-03-03_13-53-10.xlsx'), header=None, skiprows=4)
h.columns = ['accuracy', 'loss', 'val_accuracy', 'val_loss', 'learning_rate', 'epoch']
h = h.dropna(subset=['epoch'])
h.to_csv(os.path.join(CSV, 'historico_treino_original_13-53-10.csv'), index=False)
best = int(h.loc[h['val_accuracy'].astype(float).idxmax(), 'epoch'])
p(h.to_string(index=False))
p(f'épocas executadas: {len(h)} | melhor val_accuracy (primeira ocorrência do máximo, mode=max): época {best} = {float(h.val_accuracy.max()):.6f}')
p(f'acurácia de validação recalculada com o modelo salvo e shuffle=False: {m_val["acuracia"]:.6f} (= {int(np.trace(np.array(m_val["matriz"])))}/198)')

# modelo preliminar (Modelo.keras) só para summary
mp = keras.models.load_model(os.path.join(cp_dir, 'Modelo.keras'))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mp.summary(line_length=110)
p('\n=== Modelo preliminar modelocnn/Modelo.keras (cópia) ===\n' + buf.getvalue())
try:
    oc = mp.optimizer.get_config(); p('optimizer:', {k: oc[k] for k in oc if k in ('name', 'learning_rate')}, '| iterations:', int(mp.optimizer.iterations.numpy()))
except Exception as e:
    p('optimizer: erro', e)
json.dump(res, open(os.path.join(OUT, '20_metricas.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
p('FIM'); LOG.close()
