import os
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.models import Sequential
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
from datetime import datetime


base_diretorio = os.path.dirname(os.path.abspath(__file__))
treino_diretorio = os.path.join(base_diretorio, 'datassetModelo', 'treino')
validacao_diretorio = os.path.join(base_diretorio, 'datassetModelo', 'validacao')

datagenTreino = ImageDataGenerator(   
    rescale=1./255,  #Transforma Pixels de 0-255 para 0-1
    rotation_range=12, # Rotaciona a imagem em até 12 graus entre -12(esquerda) e +12(direita)
    width_shift_range=0.2, # Imagem se move horizontalmente 20% para os lado esquerdo ou direito
    height_shift_range=0.2,# Imagem se move verticalmente 20% para cima ou para baixo
    shear_range=0.2, # Corta a imagem em um ângulo de 20%
    zoom_range=0.2,  # Aproxima ou afasta a imagem em até 20%
    horizontal_flip=True, # Inverte a imagem horizontalmente
    brightness_range=[0.8,1.2], # Altera o brilho da imagem entre 80% (mais escuro) e 120% (mais claro)
)

datagenVal = ImageDataGenerator(rescale=1./255)

gerador_treino = datagenTreino.flow_from_directory(
    treino_diretorio,   
    target_size=(224, 224),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=32,
) 

classes = np.array([0, 1, 2])  

pesos = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=gerador_treino.classes
)

classes_peso = {
    0: pesos[0],  # Peso para a classe 0 (Benigno)
    1: pesos[1],   # Peso para a classe 1 (Maligno)
    2: pesos[2]    # Peso para a classe 2 (Sem_Tumor)
}

pesos = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=gerador_treino.classes
)

gerador_val = datagenVal.flow_from_directory(
    validacao_diretorio,
    target_size=(224, 224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
)


print(gerador_treino.class_indices)

"""   
Modelo CNN de acordo com o Artigo de Pedro Wurzel e Mirkos Martins
- Modelo tem 4 camadas convolucionais: 2 de 32 filtros de 3 x 3 e 2 de 64 filtros de 3x3 
com Ativação: "Relu" que permitem apenas valores positivos na hora do treino
- 2 MaxPoolings que pegam blocos de 2x2 da imagem reduz o tamnaho da imagem pela metade e pega o maior valor
- 2 Dropouts: um de 25% e outro de 50%, de maneira aleatoria ira desligar inicialmente 25% dos neurônios 
e depois 50% para evitar overfiting     
- Flatten : transforma todas as matrizes de resultado em um vetor de uma dimensão
- 2 Denses : Camadas de neurônios, uma com 256 neurônios e outra apenas com 1
fazem os calculos de pesos viáveis de acordo com o que foi passado dos calculos anteriores
 """

modelocnn = Sequential([
 Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 1)),
 # BatchNormalization(),
 Conv2D(32, (3, 3), activation='relu'),

 MaxPooling2D(pool_size=(2, 2)),

 Dropout(0.25),
 
 Conv2D(64, (3, 3), activation='relu'),
 Conv2D(64, (3, 3), activation='relu'),
 MaxPooling2D(pool_size=(2, 2)),

 Dropout(0.4),
 
 Flatten(),

 Dense(256, activation='relu'),
 Dropout(0.25),

 Dense(3, activation = 'softmax')   
])
"""" Configuração do otimizador """
sgd = SGD(learning_rate=0.001, momentum=0.9)

modelocnn.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy', 'AUC'])


historico = modelocnn.fit(
    gerador_treino,
    validation_data=gerador_val,
    epochs=100,
    class_weight=classes_peso
)

def salvar_resultados_modelo(historico, writer):
    df = pd.DataFrame(historico.history)
    df['epoch'] = range(1, len(df) + 1)

    agora = datetime.now()
    data_str = agora.strftime('%d-%m-%Y')
    hora_str = agora.strftime('%H:%M:%S')

    df['data_treinamento'] = data_str
    df['hora_treinamento'] = hora_str

    nome_sheet = f"treinamento {data_str}"

    df.to_excel(writer, sheet_name=nome_sheet[:31], index=False)


with pd.ExcelWriter('planilhas/resultados_treinamentos.xlsx', engine='openpyxl') as writer:
    salvar_resultados_modelo(historico, writer)




os.makedirs(os.path.join(base_diretorio), exist_ok=True)
caminho_modelo = os.path.join("modelocnn", "Modelo.keras")
modelocnn.save(caminho_modelo)

