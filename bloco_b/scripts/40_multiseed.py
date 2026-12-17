# -*- coding: utf-8 -*-
"""
Bloco B - Tarefa 2g / 2d / 3 (tempo): repete o protocolo de modelo.py (mesmos geradores, augmentation,
pesos de classe, arquitetura, Adam lr=3e-4, EarlyStopping(val_accuracy, patience=15, restore_best_weights),
ReduceLROnPlateau(val_loss, 0.5, 5, min_lr=1e-6), 50 épocas) para as sementes informadas.
DIFERENÇAS em relação ao original (todas apenas de instrumentação/avaliação):
  * semente fixada com tf.keras.utils.set_random_seed(seed) e seed= nos geradores;
  * avaliação final de validação/teste com shuffle=False (correção do erro do original);
  * callback que registra, por época, o tempo e a distribuição das classes previstas na validação.
Nada é gravado fora de bloco_b/.
Uso: bloco_b/venv_bb/Scripts/python.exe bloco_b/scripts/40_multiseed.py 42 43 44
"""
import os, sys, time, json
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'bloco_b', 'multiseed'); os.makedirs(OUT, exist_ok=True)
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score

NOMES = ['Benigno', 'Maligno', 'Sem_Tumor']
treino_dir = os.path.join(BASE, 'datasseBalanceado', 'treino')
val_dir = os.path.join(BASE, 'datasseBalanceado', 'validacao')
teste_dir = os.path.join(BASE, 'datasseBalanceado', 'teste')

def metricas(y_t, y_p):
    return dict(acuracia=accuracy_score(y_t, y_p), acuracia_balanceada=balanced_accuracy_score(y_t, y_p),
                f1_macro=f1_score(y_t, y_p, average='macro', zero_division=0), kappa=cohen_kappa_score(y_t, y_p),
                matriz=confusion_matrix(y_t, y_p, labels=[0, 1, 2]).tolist(),
                previsoes=np.bincount(y_p, minlength=3).tolist())

class Registro(Callback):
    def __init__(self, gen_val_fixo):
        super().__init__(); self.g = gen_val_fixo; self.linhas = []
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()
    def on_epoch_end(self, epoch, logs=None):
        dt = time.time() - self.t0
        yp = self.model.predict(self.g, verbose=0).argmax(1)
        d = dict(epoch=epoch + 1, tempo_epoca_s=round(dt, 2), **{k: float(v) for k, v in (logs or {}).items()})
        for i, n in enumerate(NOMES): d[f'val_prev_{n}'] = int((yp == i).sum())
        d['val_acc_recalc_shuffleFalse'] = float((yp == self.g.classes).mean())
        self.linhas.append(d); print(json.dumps(d), flush=True)

def rodar(seed):
    tf.keras.utils.set_random_seed(seed)
    datagenTreino = ImageDataGenerator(rescale=1./255, rotation_range=10, width_shift_range=0.05, height_shift_range=0.05,
                                       shear_range=0.05, zoom_range=0.15, horizontal_flip=False, fill_mode='nearest')
    datagenVal = ImageDataGenerator(rescale=1./255); datagenTeste = ImageDataGenerator(rescale=1./255)
    kw = dict(target_size=(224, 224), color_mode='grayscale', class_mode='categorical', batch_size=32)
    g_tr = datagenTreino.flow_from_directory(treino_dir, seed=seed, **kw)
    g_val = datagenVal.flow_from_directory(val_dir, seed=seed, **kw)              # como no original (shuffle=True) para o fit
    g_val_fixo = datagenVal.flow_from_directory(val_dir, shuffle=False, **kw)     # para avaliação correta
    g_te = datagenTeste.flow_from_directory(teste_dir, shuffle=False, **kw)
    cls = np.unique(g_tr.classes)
    cw = dict(zip(cls, compute_class_weight(class_weight='balanced', classes=cls, y=g_tr.classes)))
    m = Sequential([
        Input((224, 224, 1)),
        Conv2D(32, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        MaxPooling2D((2, 2)), Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        MaxPooling2D((2, 2)), Dropout(0.35),
        GlobalAveragePooling2D(), Dense(128, activation='relu'), Dropout(0.4), Dense(3, activation='softmax')])
    m.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.0003), metrics=['accuracy'])
    reg = Registro(g_val_fixo)
    es = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max')
    cbs = [es, ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1), reg]
    t0 = time.time()
    m.fit(g_tr, validation_data=g_val, epochs=50, class_weight=cw, callbacks=cbs, verbose=2)
    total = time.time() - t0
    hist = pd.DataFrame(reg.linhas); hist.to_csv(os.path.join(OUT, f'historico_seed{seed}.csv'), index=False)
    yv = m.predict(g_val_fixo, verbose=0).argmax(1); yt = m.predict(g_te, verbose=0).argmax(1)
    r = dict(seed=seed, epocas_executadas=len(hist), melhor_epoca_restaurada=int(es.best_epoch + 1) if hasattr(es, 'best_epoch') else None,
             best_val_accuracy=float(es.best) if es.best is not None else None,
             tempo_total_fit_s=round(total, 1), tempo_medio_epoca_s=round(float(hist.tempo_epoca_s.mean()), 1),
             validacao=metricas(g_val_fixo.classes, yv), teste=metricas(g_te.classes, yt))
    json.dump(r, open(os.path.join(OUT, f'resultado_seed{seed}.json'), 'w'), indent=2, default=float)
    print('RESULTADO', json.dumps(r, default=float), flush=True)
    return r

if __name__ == '__main__':
    print('TF', tf.__version__, tf.config.list_physical_devices('GPU'), flush=True)
    for s in [int(x) for x in sys.argv[1:]] or [42]:
        rodar(s)
