# -*- coding: utf-8 -*-
"""
Bloco B - Rodada 2 - Tarefa T1 (Comentário id=10, ALTA):
Avaliação direta do modelo salvo da 1ª época (modelocnn/ModeloCnn.keras) sobre o conjunto de treinamento
(datasseBalanceado/treino, 929 imagens), SEM aumento de dados (apenas rescale=1./255), shuffle=False,
target_size=(224, 224), color_mode='grayscale', batch_size=32, em modo de inferência (training=False).

Antes de avaliar o treino, valida o pipeline reproduzindo exatamente o resultado publicado na validação
(94/198 = 0,474747, matriz [[91, 1, 0], [42, 3, 0], [54, 7, 0]] - Tabelas 3, 5 e 6).

SOMENTE LEITURA sobre modelos e dados originais.
Executar: bloco_b\venv_bb\Scripts\python.exe bloco_b\scripts\60_avaliar_treino_inferencia.py
"""
import os
import sys
import json
import hashlib
import platform
from datetime import datetime
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(BASE, "bloco_b", "saidas")
CSV_DIR = os.path.join(BASE, "bloco_b", "csv")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

OUT_TXT = os.path.join(OUT_DIR, "60_avaliar_treino_inferencia.txt")
OUT_JSON = os.path.join(OUT_DIR, "60_avaliar_treino_inferencia.json")
OUT_CSV = os.path.join(CSV_DIR, "60_predicoes_treino_inferencia.csv")

LOG = open(OUT_TXT, "w", encoding="utf-8")


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


import tensorflow as tf
import keras
import sklearn
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
    classification_report,
)

p("=== T1: AVALIAÇÃO DO MODELO DA 1ª ÉPOCA EM MODO DE INFERÊNCIA SOBRE O TREINO ===")
p("Data/hora da execução:", datetime.now().isoformat())
p("Plataforma:", platform.platform())
p("Python:", sys.version.replace("\n", " "))
p("TensorFlow:", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
p("Keras:", keras.__version__)
p("NumPy:", np.__version__)
p("Pandas:", pd.__version__)
p("Scikit-learn:", sklearn.__version__)

modelo_path = os.path.join(BASE, "modelocnn", "ModeloCnn.keras")
sha_before = hashlib.sha256(open(modelo_path, "rb").read()).hexdigest()
p("\nArquivo de modelo:", modelo_path)
p("SHA-256 ModeloCnn.keras (antes):", sha_before)

modelo = keras.models.load_model(modelo_path, compile=True)

NOMES = ["Benigno", "Maligno", "Sem_Tumor"]
val_dir = os.path.join(BASE, "datasseBalanceado", "validacao")
teste_dir = os.path.join(BASE, "datasseBalanceado", "teste")
treino_dir = os.path.join(BASE, "datasseBalanceado", "treino")

# Gerador de inferência: apenas rescale=1./255, sem aumento de dados, shuffle=False, igual a modelo.py
datagen_inf = ImageDataGenerator(rescale=1.0 / 255.0)
gen_kwargs = dict(
    target_size=(224, 224),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical",
    shuffle=False,
)

gen_val = datagen_inf.flow_from_directory(val_dir, **gen_kwargs)
gen_teste = datagen_inf.flow_from_directory(teste_dir, **gen_kwargs)
gen_treino = datagen_inf.flow_from_directory(treino_dir, **gen_kwargs)

p("\nclass_indices validação:", gen_val.class_indices)
p("class_indices teste    :", gen_teste.class_indices)
p("class_indices treino   :", gen_treino.class_indices)
assert gen_val.class_indices == gen_teste.class_indices == gen_treino.class_indices == {
    "Benigno": 0,
    "Maligno": 1,
    "Sem_Tumor": 2,
}


def avaliar_conjunto(gen, nome_conjunto):
    gen.reset()
    eval_loss, eval_acc = modelo.evaluate(gen, verbose=0)
    gen.reset()
    probs_predict = modelo.predict(gen, verbose=0)

    # Conferência explícita lote a lote com training=False
    probs_tf_false = []
    for i in range(len(gen)):
        xb, _ = gen[i]
        out = modelo(xb, training=False).numpy()
        probs_tf_false.append(out)
    probs_tf_false = np.vstack(probs_tf_false)
    max_diff = float(np.max(np.abs(probs_predict - probs_tf_false)))

    y_true = gen.classes
    y_pred = np.argmax(probs_tf_false, axis=1)
    assert np.array_equal(y_pred, np.argmax(probs_predict, axis=1)), "Divergência entre predict e training=False!"

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    acc = float(accuracy_score(y_true, y_pred))
    assert abs(acc - float(eval_acc)) < 1e-6, f"Divergência evaluate ({eval_acc}) vs accuracy_score ({acc})"

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    pr, rc, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    dist_prev = dict(zip(NOMES, np.bincount(y_pred, minlength=3).astype(int).tolist()))
    dist_real = dict(zip(NOMES, np.bincount(y_true, minlength=3).astype(int).tolist()))
    acertos = int(np.trace(cm))
    maj_count = int(np.max(np.bincount(y_true)))
    maj_acc = maj_count / len(y_true)

    res = dict(
        conjunto=nome_conjunto,
        n=int(len(y_true)),
        acertos=acertos,
        loss_evaluate=float(eval_loss),
        acuracia=acc,
        acuracia_majoritario=float(maj_acc),
        contagem_majoritario=maj_count,
        acuracia_balanceada=bal_acc,
        f1_macro=f1_mac,
        kappa=kappa,
        max_abs_diff_predict_vs_trainingFalse=max_diff,
        distribuicao_real=dist_real,
        distribuicao_prevista=dist_prev,
        matriz_confusao=cm.tolist(),
        por_classe={
            NOMES[i]: dict(
                precisao=float(pr[i]),
                revocacao=float(rc[i]),
                f1=float(f1s[i]),
                suporte=int(sup[i]),
            )
            for i in range(3)
        },
    )
    return res, probs_tf_false, y_true, y_pred


# 1. Validação prévia obrigatória (T1.2)
p("\n--- PASSO T1.2: VALIDAÇÃO DO PIPELINE NO CONJUNTO DE VALIDAÇÃO (n=198) ---")
res_val, _, _, _ = avaliar_conjunto(gen_val, "validacao")
p(f"Acurácia validação: {res_val['acertos']}/{res_val['n']} = {res_val['acuracia']:.6f} | loss = {res_val['loss_evaluate']:.6f}")
p(f"Acurácia balanceada: {res_val['acuracia_balanceada']:.6f} | F1-macro: {res_val['f1_macro']:.6f} | Kappa: {res_val['kappa']:.6f}")
p("Distribuição prevista:", res_val["distribuicao_prevista"])
p("Matriz de confusão validação:", res_val["matriz_confusao"])
p("Por classe (Tabela 5):", json.dumps(res_val["por_classe"], indent=2))
p("Max |predict - modelo(x, training=False)|:", res_val["max_abs_diff_predict_vs_trainingFalse"])

ESP_CM_VAL = [[91, 1, 0], [42, 3, 0], [54, 7, 0]]
if res_val["matriz_confusao"] != ESP_CM_VAL or res_val["acertos"] != 94 or res_val["n"] != 198:
    p("ERRO CRÍTICO: pipeline NÃO reproduziu exatamente o resultado publicado na validação!")
    LOG.close()
    sys.exit(2)
p("VALIDAÇÃO DO PIPELINE: APROVADA (reproduziu exatamente 94/198 = 0,474747 e Tabelas 3, 5 e 6).")

# Conferência adicional no teste (n=203)
res_teste, _, _, _ = avaliar_conjunto(gen_teste, "teste")
ESP_CM_TESTE = [[91, 3, 0], [43, 4, 0], [58, 4, 0]]
assert res_teste["matriz_confusao"] == ESP_CM_TESTE and res_teste["acertos"] == 95
p(f"Conferência adicional no teste: {res_teste['acertos']}/{res_teste['n']} = {res_teste['acuracia']:.6f} (Tabela 4 reproduzida 100%).")

# 2. Avaliação principal sobre o conjunto de TREINO em modo de inferência (T1.1 / T1.3)
p("\n--- PASSO T1.1/T1.3: AVALIAÇÃO NO CONJUNTO DE TREINO EM MODO DE INFERÊNCIA (n=929, training=False, sem augmentation) ---")
res_treino, probs_tr, yt_tr, yp_tr = avaliar_conjunto(gen_treino, "treino_inferencia")
p(f"Acurácia treino (inferência): {res_treino['acertos']}/{res_treino['n']} = {res_treino['acuracia']:.6f} ({res_treino['acuracia']*100:.2f}%)")
p(f"Classificador majoritário no treino (sempre Benigno): {res_treino['contagem_majoritario']}/{res_treino['n']} = {res_treino['acuracia_majoritario']:.6f} ({res_treino['acuracia_majoritario']*100:.2f}%)")
p(f"Loss evaluate no treino (inferência): {res_treino['loss_evaluate']:.6f}")
p(f"Acurácia balanceada: {res_treino['acuracia_balanceada']:.6f} | F1-macro: {res_treino['f1_macro']:.6f} | Kappa de Cohen: {res_treino['kappa']:.6f}")
p("Distribuição real no treino    :", res_treino["distribuicao_real"])
p("Distribuição prevista no treino:", res_treino["distribuicao_prevista"])
p("Matriz de confusão no treino (linhas=real [Benigno, Maligno, Sem_Tumor], colunas=previsto):")
for nome, linha in zip(NOMES, res_treino["matriz_confusao"]):
    p(f"  {nome:10s}: {linha}")
p("\nRelatório de classificação no treino (modo de inferência):")
p(classification_report(yt_tr, yp_tr, target_names=NOMES, zero_division=0, digits=4))
p("Max |predict - modelo(x, training=False)| no treino:", res_treino["max_abs_diff_predict_vs_trainingFalse"])

pd.DataFrame(
    {
        "arquivo": gen_treino.filenames,
        "y_true": yt_tr,
        "y_pred": yp_tr,
        "p_Benigno": probs_tr[:, 0],
        "p_Maligno": probs_tr[:, 1],
        "p_Sem_Tumor": probs_tr[:, 2],
    }
).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

sha_after = hashlib.sha256(open(modelo_path, "rb").read()).hexdigest()
p("SHA-256 ModeloCnn.keras (depois):", sha_after)
assert sha_before == sha_after, "ModeloCnn.keras foi alterado!"

with open(OUT_JSON, "w", encoding="utf-8") as jf:
    json.dump(
        {"validacao": res_val, "teste": res_teste, "treino_inferencia": res_treino},
        jf,
        indent=2,
        ensure_ascii=False,
    )

p("\nArquivos gerados:")
p(" -", OUT_TXT)
p(" -", OUT_JSON)
p(" -", OUT_CSV)
p("FIM")
LOG.close()
