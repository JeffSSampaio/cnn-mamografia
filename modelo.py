import os
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import numpy as np
from datetime import datetime
from criar_datasset import ContarPorOrigemBalanceado


base_diretorio = os.path.dirname(os.path.abspath(__file__))
treino_diretorio = os.path.join(base_diretorio, 'datasseBalanceado', 'treino')
validacao_diretorio = os.path.join(base_diretorio, 'datasseBalanceado', 'validacao')
teste_diretorio = os.path.join(base_diretorio, 'datasseBalanceado', 'teste')

datagenTeste = ImageDataGenerator(rescale=1./255)

gerador_teste = datagenTeste.flow_from_directory(
    teste_diretorio,
    target_size=(224, 224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)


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

gerador_treino = datagenTreino.flow_from_directory(
    treino_diretorio,   
    target_size=(224, 224),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=32,
) 

classes = np.unique(gerador_treino.classes)

pesos = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=gerador_treino.classes
)

class_weights = dict(zip(classes, pesos))

gerador_val = datagenVal.flow_from_directory(
    validacao_diretorio,
    target_size=(224, 224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
)


print(gerador_treino.class_indices)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
]

"""   
Modelo CNN proposto para classificação de mamografias em Benigno, Maligno e Sem Tumor.
baseado no  Artigo de Pedro Wurzel e Mirkos Martins 

- Modelo possui 4 camadas convolucionais:
  2 camadas com 32 filtros 3x3 e 2 camadas com 64 filtros 3x3.
  As ativações utilizadas são "ReLU" (Rectified Linear Unit),
  que permitem apenas valores positivos, introduzindo não-linearidade
  e ajudando o modelo a aprender padrões mais complexos.

- Uso de padding='same':
  Mantém o tamanho espacial da imagem após a convolução,
  evitando redução excessiva das dimensões antes do MaxPooling.

- BatchNormalization após cada bloco convolucional:
  Normaliza as ativações da camada anterior,
  estabilizando o treinamento, acelerando convergência
  e reduzindo sensibilidade à inicialização dos pesos.

- 2 MaxPooling2D (2x2):
  Reduzem a dimensão espacial pela metade,
  mantendo apenas os valores mais relevantes (maior ativação),
  diminuindo custo computacional e focando nas características mais importantes.

- 3 Dropouts (0.25, 0.35 e 0.4):
  Desligam aleatoriamente parte dos neurônios durante o treino,
  reduzindo overfitting.
  A taxa aumenta progressivamente nas camadas mais profundas,
  onde o risco de memorização é maior.

- GlobalAveragePooling2D:
  Substitui o Flatten.
  Em vez de transformar tudo em um grande vetor,
  calcula a média de cada mapa de ativação.
  Isso reduz drasticamente o número de parâmetros,
  melhora generalização e diminui risco de overfitting.

- Camada Dense com 128 neurônios:
  Atua como camada totalmente conectada responsável
  por combinar as características extraídas anteriormente
  e aprender representações mais abstratas.

- Camada final Dense com 3 neurônios (Softmax):
  Responsável pela classificação multiclasse
  (Benigno, Maligno e Sem_Tumor).
  A função Softmax gera probabilidades para cada classe.
"""
modelocnn = Sequential([

    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(224,224,1)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.25),

   
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.35),

   
    GlobalAveragePooling2D(),

    Dense(128, activation='relu'),
    Dropout(0.4),

    Dense(3, activation='softmax')
])


print("=== DIAGNÓSTICO ===")
print("Treino classes:", np.bincount(gerador_treino.classes))
print("Validação classes:", np.bincount(gerador_val.classes))
print("Class weights:", pesos)
print("Class indices:", gerador_treino.class_indices)

"""" Configuração do otimizador """
optimizador = Adam(learning_rate=0.0003)

modelocnn.compile(
    loss='categorical_crossentropy', 
    optimizer=optimizador, 
    metrics=['accuracy'])


historico = modelocnn.fit(
    gerador_treino,
    validation_data=gerador_val,
    epochs=50,
    class_weight=class_weights,
    callbacks=callbacks
)


gerador_val.reset()

predicoes = modelocnn.predict(gerador_val)

y_pred = np.argmax(predicoes, axis=1)

y_true = gerador_val.classes

nomes_classes = list(gerador_val.class_indices.keys())



def salvar_resultados_modelo(historico, writer, y_true, y_pred, y_true_teste, y_pred_teste, nomes_classes, modelo=modelocnn):
    workbook = writer.book
    
    # ===== CORREÇÃO CRÍTICA:
    print(" Classes detectadas:", gerador_treino.class_indices)
    
    # ===== HISTÓRICO =====
    df = pd.DataFrame(historico.history)
    df['epoch'] = range(1, len(df) + 1)
    # Linha ~145 (exata):
    agora = datetime.now()
    data_str = agora.strftime('%d-%m-%Y')
    hora_str = agora.strftime('%H-%M')  

    nome_sheet1 = f"Treinamento_{data_str}_{hora_str}"
    nome_sheet2 = f"Resultados_{data_str}_{hora_str}"
    nome_sheet3 = f"Teste_{data_str}_{hora_str}"
  
    sheet_name1 = nome_sheet1.replace(':', '-').replace('/', '-')[:31] 
    sheet_name2 = nome_sheet2.replace(':', '-').replace('/', '-')[:31] 
    sheet_name3 = nome_sheet3.replace(':', '-').replace('/', '-')[:31]

    
    # ESTILOS PROFISSIONAIS
    titulo_format = workbook.add_format({
        'bold': True, 'font_size': 16, 'font_color': '#2F5597', 
        'align': 'center', 'valign': 'vcenter', 'bg_color': '#DDEBF7'
    })
    header_format = workbook.add_format({
        'bold': True, 'bg_color': '#B8CCE4', 'border': 1, 
        'align': 'center', 'font_size': 11
    })
    cell_format = workbook.add_format({'border': 1, 'align': 'center', 'num_format': '0.00'})
    table_format = workbook.add_format({'border': 1, 'align': 'left', 'font_size': 10})
    
    # 📊 SHEET 1: HISTÓRICO DO TREINAMENTO
    df.to_excel(writer, sheet_name=sheet_name1, index=False, startrow=3)
    worksheet1 = writer.sheets[sheet_name1]
    
    # TÍTULOS BONITOS
    worksheet1.merge_range('A1:H1', " HISTÓRICO DE TREINAMENTO CNN MAMOGRAFIA", titulo_format)
    worksheet1.merge_range('A2:H2', f"Dataset: {gerador_treino.samples} treino | {gerador_val.samples} validação", 
                          workbook.add_format({'align': 'center', 'bg_color': '#F4F4F4'}))
    
    # Cabeçalhos
    for col in range(len(df.columns)):
        worksheet1.write(2, col, df.columns[col], header_format)
        worksheet1.set_column(col, col, 12)
    
    # 📊 SHEET 2: RESULTADOS COMPLETOS  
    worksheet2 = writer.book.add_worksheet(sheet_name2)
    
    # 1️⃣ MATRIZ DE CONFUSÃO (GRANDE e BONITA)
    matriz = confusion_matrix(y_true, y_pred)
    df_matriz = pd.DataFrame(matriz, index=nomes_classes, columns=nomes_classes)
    
    worksheet2.merge_range('A1:D1', "MATRIZ DE CONFUSÃO - CLASSIFICAÇÃO MAMOGRAFIA", titulo_format)
    df_matriz.to_excel(writer, sheet_name=sheet_name2, startrow=2, startcol=0)
    
    # Cores para matriz (VERDE=acertos, VERMELHO=erros)
    for i in range(len(nomes_classes)):
        for j in range(len(nomes_classes)):
            cell_range = f"{chr(65+j)}{i+3}"
            valor = matriz[i,j]
            cor = '#C6EFCE' if i == j else '#FFC7CE'  # Verde diagonal, vermelho fora
            worksheet2.conditional_format(cell_range, {
                'type': 'cell', 'criteria': '>=', 'value': 0, 'format': workbook.add_format({'bg_color': cor})
            })
    
    #  RELATÓRIO DE CLASSIFICAÇÃO
    relatorio = classification_report(y_true, y_pred, target_names=nomes_classes, 
                                    output_dict=True, zero_division=0)
    df_relatorio = pd.DataFrame(relatorio).T.round(3)
    
    startrow_rel = 10
    worksheet2.merge_range(startrow_rel, 0, startrow_rel, 5, 
                          "  PRECISÃO/RECALL/F1-SCORE", titulo_format)
    df_relatorio.to_excel(writer, sheet_name=sheet_name2, startrow=startrow_rel+2, startcol=0)
    
    # 3 GRÁFICO EVOLUÇÃO 
    chart1 = workbook.add_chart({'type': 'line'})
    chart1.set_size({'width': 700, 'height': 400})
    
    # Cores
    cores = ['#00B050', '#C00000', '#7030A0', '#FF6F00']  # Verde, Vermelho, Roxo, Laranja
    
    # 4 séries: Acc Treino/Val, Loss Treino/Val
    chart1.add_series({
        'name': 'Accuracy Treino', 'categories': [sheet_name1, 4, 0, len(df)+3, 0],
        'values': [sheet_name1, 4, df.columns.get_loc('accuracy'), len(df)+3, df.columns.get_loc('accuracy')],
        'line': {'color': cores[0], 'width': 3},
        'marker': {'type': 'circle', 'size': 5}
    })
    chart1.add_series({
        'name': 'Accuracy Validação', 'categories': [sheet_name1, 4, 0, len(df)+3, 0],
        'values': [sheet_name1, 4, df.columns.get_loc('val_accuracy'), len(df)+3, df.columns.get_loc('val_accuracy')],
        'line': {'color': cores[1], 'width': 3},
        'marker': {'type': 'diamond', 'size': 5}
    })
    chart1.add_series({
        'name': 'Loss Treino', 'categories': [sheet_name1, 4, 0, len(df)+3, 0],
        'values': [sheet_name1, 4, df.columns.get_loc('loss'), len(df)+3, df.columns.get_loc('loss')],
        'line': {'color': cores[2], 'width': 2, 'dash_type': 'dash'},
        'y2_axis': True
    })

    chart1.add_series({
        'name': 'Loss Validação', 'categories': [sheet_name1, 4, 0, len(df)+3, 0],
        'values': [sheet_name1, 4, df.columns.get_loc('val_loss'), len(df)+3, df.columns.get_loc('val_loss')],
        'line': {'color': cores[3], 'width': 2, 'dash_type': 'dash'},
        'y2_axis': True
    })
    
    chart1.set_title({'name': ' EVOLUÇÃO DO TREINAMENTO (100 Épocas)', 'name_font': {'size': 14, 'bold': True}})
    chart1.set_x_axis({'name': 'Épocas', 'name_font': {'size': 12, 'bold': True}})
    chart1.set_y_axis({'name': 'Accuracy (0-1)', 'name_font': {'size': 12}})
    chart1.set_y2_axis({'name': 'Loss (0-5)', 'name_font': {'size': 12}})
    chart1.set_legend({'position': 'bottom'})
    worksheet2.insert_chart('A18', chart1)

    def gerar_aba_resultado(nome_aba, y_t, y_p, titulo_aba):
        ws = workbook.add_worksheet(nome_aba)
        ws.merge_range('A1:D1', titulo_aba, titulo_format)
        
        # Matriz de Confusão
        matriz = confusion_matrix(y_t, y_p)
        df_mtx = pd.DataFrame(matriz, index=nomes_classes, columns=nomes_classes)
        df_mtx.to_excel(writer, sheet_name=nome_aba, startrow=2, startcol=0)
        
        # Cores (Verde/Vermelho)
        for i in range(len(nomes_classes)):
            for j in range(len(nomes_classes)):
                cor = '#C6EFCE' if i == j else '#FFC7CE'
                ws.conditional_format(i+3, j+1, i+3, j+1, {'type': 'cell', 'criteria': '>=', 'value': 0, 'format': workbook.add_format({'bg_color': cor, 'border': 1})})
    gerar_aba_resultado(sheet_name3, y_true_teste, y_pred_teste, "AVALIAÇÃO FINAL - CONJUNTO TESTE")
    # 4 GRÁFICO BARRAS MÉTRICAS POR CLASSE
    chart2 = workbook.add_chart({'type': 'column', 'subtype': 'stacked'})
    chart2.set_size({'width': 500, 'height': 350})
    
    startrow_metrics = 35
    df_metrics = df_relatorio.loc[nomes_classes, ['precision', 'recall', 'f1-score']]
    df_metrics.to_excel(writer, sheet_name=sheet_name2, startrow=startrow_metrics+2, startcol=0)
    
    # Barras coloridas por métrica
    metricas = ['precision', 'recall', 'f1-score']
    cores_barras = ['#4472C4', '#ED7D31', '#70AD47']
    
    for i, metrica in enumerate(metricas):
        chart2.add_series({
            'name': metrica.capitalize(),
            'categories': [sheet_name2, startrow_metrics+3, 0, startrow_metrics+3+len(nomes_classes), 0],
            'values': [sheet_name2, startrow_metrics+3, i+1, startrow_metrics+3+len(nomes_classes), i+1],
            'fill': {'color': cores_barras[i]}
        })
    
    chart2.set_title({'name': ' MÉTRICAS POR CLASSE (Mamografia)', 'name_font': {'size': 14, 'bold': True}})
    chart2.set_x_axis({'name': 'Classes', 'name_font': {'size': 12}})
    chart2.set_y_axis({'name': 'Valor (0-1)', 'name_font': {'size': 12}})
    worksheet2.insert_chart('G18', chart2)
    
    # RESUMO EXECUTIVO
    worksheet2.merge_range(startrow_metrics+15, 0, startrow_metrics+15, 6, 
                          " RESUMO ", titulo_format)
    worksheet2.write(startrow_metrics+17, 0, "Total Imagens Treino:", header_format)
    worksheet2.write(startrow_metrics+17, 1, gerador_treino.samples, cell_format)
    worksheet2.write(startrow_metrics+18, 0, "Total Imagens Validação:", header_format)
    worksheet2.write(startrow_metrics+18, 1, gerador_val.samples, cell_format)
    worksheet2.write(startrow_metrics+19, 0, "Melhor Época (Val Loss):", header_format)
    worksheet2.write(startrow_metrics+19, 1, f"Época {np.argmin(historico.history['val_loss'])+1}", cell_format)


# 2. Predições Teste (O que faltava)
print("\n=== AVALIANDO CONJUNTO DE TESTE FINAL ===")
gerador_teste.reset()
pred_teste = modelocnn.predict(gerador_teste)
y_pred_teste = np.argmax(pred_teste, axis=1)
y_true_teste = gerador_teste.classes


timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
nome_arquivo = f"resultados_treinamento_{timestamp}.xlsx"

with pd.ExcelWriter(os.path.join('planilhas', nome_arquivo), engine='xlsxwriter') as writer:
    salvar_resultados_modelo(historico, writer, y_true, y_pred, y_true_teste, y_pred_teste, nomes_classes)

print("\n Matrix de Confusão:")
print(confusion_matrix(y_true, y_pred))

print("\nrelatório de classificação:")
print(classification_report(y_true, y_pred, target_names=nomes_classes))


print(" VERIFICAÇÃO FINAL:")
print(f"Classes: {gerador_treino.class_indices}")
print(f"Treino: {gerador_treino.samples} imgs")
print(f"Validação: {gerador_val.samples} imgs") 
print(f"Class weights: {class_weights}")


os.makedirs(os.path.join(base_diretorio), exist_ok=True)
caminho_modelo = os.path.join("modelocnn", "ModeloCnn.keras")
modelocnn.save(caminho_modelo)



