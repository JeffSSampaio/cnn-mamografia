from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


testes_kau_dir = './Datassets/Testes_KAU'
excel_path = './Datassets/birads_kau.xlsx'
modelo_path = './modelocnn/Modelo.keras'

modelo = load_model(modelo_path)


df = pd.read_excel(excel_path)

def birads_to_class(birads):
    if birads == 1:
        return 'Sem_Tumor'
    elif birads == 3:
        return 'Benigno'
    elif birads == 5:
        return 'Maligno'
    else:
        return 'Desconhecido'

# Resultados
resultados = []

for idx, row in df.iterrows():
    img_path = row['CAMINHO_IMAGEM']
    birads = row['BIRADS']
    true_class = birads_to_class(birads)
    nome_img = os.path.basename(img_path)
    img_full_path = os.path.join(testes_kau_dir, nome_img)
    if not os.path.exists(img_full_path):
        print(f'Imagem não encontrada: {img_full_path}')
        continue
    img = image.load_img(img_full_path, target_size=(224, 224), color_mode='grayscale')
    img_array = image.img_to_array(img)
    img_array = img_array/255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = modelo.predict(img_array)[0][0]
    # Ajuste para modelo com 3 classes (softmax)
    # pred é um vetor de 3 valores: [Benigno, Maligno, Sem_Tumor]
    if isinstance(pred, np.ndarray):
        # Caso pred seja um vetor (softmax)
        pred_idx = np.argmax(pred)
        pred_class = ['Benigno', 'Maligno', 'Sem_Tumor'][pred_idx]
        confianca = pred[pred_idx]
    else:
        # Caso pred seja escalar (sigmoid)
        if pred > 0.4:
            pred_class = 'Sem_Tumor'
            confianca = pred
        elif pred > 0.2:
            pred_class = 'Maligno'
            confianca = pred
        else:
            pred_class = 'Benigno'
            confianca = pred
    acerto = (pred_class == true_class)
    print(f'Imagem: {nome_img} | Classe Real: {true_class} | Classe Predita: {pred_class} | Confiança: {confianca:.4f} | Acerto: {acerto}')
    resultados.append({
        'Imagem': nome_img,
        'Classe Real': true_class,
        'Classe Predita': pred_class,
        'Confiança': confianca,
        'Acerto': acerto
    })

# Criar DataFrame de resultados
df_result = pd.DataFrame(resultados)

# ===== MÉTRICAS GERAIS =====
acertos = df_result['Acerto'].sum()
erros = len(df_result) - acertos
acuracia = acertos / len(df_result)

resumo_geral = pd.DataFrame({
    'Total de Imagens': [len(df_result)],
    'Acertos': [acertos],
    'Erros': [erros],
    'Acurácia': [acuracia]
})

# ===== MATRIZ DE CONFUSÃO =====
y_true = df_result['Classe Real']
y_pred = df_result['Classe Predita']

labels = ['Benigno', 'Maligno', 'Sem_Tumor']
cm = confusion_matrix(y_true, y_pred, labels=labels)
df_cm = pd.DataFrame(cm, index=labels, columns=labels)

# ===== RELATÓRIO POR CLASSE =====
relatorio = classification_report(y_true, y_pred, output_dict=True)
df_relatorio = pd.DataFrame(relatorio).transpose()

# ===== SALVAR EM EXCEL COM MÚLTIPLAS ABAS =====
output_path = './Datassets/resultado_testes_kau_completo.xlsx'

with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    df_result.to_excel(writer, sheet_name='Resultados_Detalhados', index=False)
    resumo_geral.to_excel(writer, sheet_name='Resumo_Geral', index=False)
    df_relatorio.to_excel(writer, sheet_name='Metricas_por_Classe')
    df_cm.to_excel(writer, sheet_name='Matriz_de_Confusao')

print(f'Arquivo Excel completo salvo em: {output_path}')