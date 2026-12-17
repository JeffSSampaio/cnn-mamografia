# -*- coding: utf-8 -*-
"""
Bloco B - Tarefa 2e: teste de sobreajuste em ~30 imagens (10 por classe, sorteadas com semente 42
do conjunto de treino), SEM augmentation e SEM pesos de classe. Mesma arquitetura de modelo.py.
Roda com lr=3e-4 (original) e lr=1e-4.
Executar: bloco_b/venv_bb/Scripts/python.exe bloco_b/scripts/30_overfit_30imgs.py
"""
import os, time, json, random
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'bloco_b', 'saidas'); CSV = os.path.join(BASE, 'bloco_b', 'csv')
LOG = open(os.path.join(OUT, '30_overfit_30imgs.txt'), 'w', encoding='utf-8')
def p(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array

SEED = 42; EPOCHS = 100; N_POR_CLASSE = 10
NOMES = ['Benigno', 'Maligno', 'Sem_Tumor']
treino_dir = os.path.join(BASE, 'datasseBalanceado', 'treino')
rng = random.Random(SEED)
X, Y, lista = [], [], []
for i, c in enumerate(NOMES):
    fs = sorted(f for f in os.listdir(os.path.join(treino_dir, c)) if f.lower().endswith('.png'))
    for f in rng.sample(fs, N_POR_CLASSE):
        img = load_img(os.path.join(treino_dir, c, f), target_size=(224, 224), color_mode='grayscale')
        X.append(img_to_array(img) / 255.0); Y.append(i); lista.append((c, f))
X = np.stack(X).astype('float32'); Yoh = tf.keras.utils.to_categorical(Y, 3)
pd.DataFrame(lista, columns=['classe', 'arquivo']).to_csv(os.path.join(CSV, 'overfit_30_imagens.csv'), index=False)
p('imagens:', X.shape, 'por classe:', np.bincount(Y).tolist(), '| min/max', float(X.min()), float(X.max()))

def construir():
    return Sequential([
        Input((224, 224, 1)),
        Conv2D(32, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        MaxPooling2D((2, 2)), Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
        MaxPooling2D((2, 2)), Dropout(0.35),
        GlobalAveragePooling2D(), Dense(128, activation='relu'), Dropout(0.4), Dense(3, activation='softmax')])

class Prog(tf.keras.callbacks.Callback):
    def __init__(self, lr, t0): super().__init__(); self.lr, self.t0 = lr, t0
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 20 == 0 or epoch == 0:
            p(f'  [lr={self.lr:g}] epoca {epoch+1}/{EPOCHS} t={time.time()-self.t0:.1f}s acc={logs["accuracy"]:.4f} loss={logs["loss"]:.4f}')

resumo = []
for lr in [3e-4, 1e-4]:
    tf.keras.utils.set_random_seed(SEED)
    m = construir()
    m.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=lr), metrics=['accuracy'])
    t0 = time.time()
    h = m.fit(X, Yoh, batch_size=32, epochs=EPOCHS, shuffle=True, verbose=0, callbacks=[Prog(lr, t0)])
    dt = time.time() - t0
    ev_loss, ev_acc = m.evaluate(X, Yoh, verbose=0)
    pred = m.predict(X, verbose=0).argmax(1)
    hist = pd.DataFrame(h.history); hist['epoch'] = range(1, len(hist) + 1)
    hist.to_csv(os.path.join(CSV, f'overfit_historico_lr{lr:g}.csv'), index=False)
    marcos = {e: round(float(hist.accuracy.iloc[e - 1]), 4) for e in [1, 10, 25, 50, 75, 100] if e <= len(hist)}
    r = dict(lr=lr, epocas=EPOCHS, acc_treino_final_fit=float(hist.accuracy.iloc[-1]), loss_final_fit=float(hist.loss.iloc[-1]),
             acc_treino_max_fit=float(hist.accuracy.max()), acc_treino_evaluate_modo_inferencia=float(ev_acc),
             loss_evaluate=float(ev_loss), previsoes_inferencia=np.bincount(pred, minlength=3).tolist(), tempo_s=round(dt, 1),
             acc_por_epoca=marcos)
    resumo.append(r); p(json.dumps(r, ensure_ascii=False))
json.dump(resumo, open(os.path.join(OUT, '30_overfit_resumo.json'), 'w'), indent=2)
p('FIM'); LOG.close()
