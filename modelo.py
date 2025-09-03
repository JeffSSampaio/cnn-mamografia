import os

from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from scikit_learn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optmizers import SGD
from tensorflow.keras.models import Sequential

base_diretorio = os.path.dirname(os.path.abspath(__file__))
treino_diretorio = os.path.join(base_diretorio, 'datassetDMID', 'treino')


datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
)

gerador_treino = datagen.flow_from_directory(
    treino_diretorio,   
    target_size=(255, 255),
    color_mode='grayscale',
    class_mode='binary',
    batch_size=32,
    subset='training',
) 

gerador_val = datagen.flow_from_directory(
    treino_diretorio,
    target_size=(255, 255),
    color_mode='grayscale',
    batch_size=32,
    class_mode='binary',
    subset='validation'
)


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
 Conv2D(32, (3, 3), activation='relu', input_shape=(255, 255, 1)),
 Conv2D(32, (3, 3), activation='relu'),

 MaxPooling2D(pool_size=(2, 2)),

 Dropout(0.25),
 
 Conv2D(64, (3, 3), activation='relu'),
 Conv2D(64, (3, 3), activation='relu'),
 MaxPooling2D(pool_size=(2, 2)),

 Dropout(0.45),
 
 Flatten(),

 Dense(256, activation='relu'),
 Dropout(0.5),

 Dense(1, activation = 'sigmoid')   
])
# [0.24]]
"""" Configuração do otimizador """
sgd = SGD(learning_rate=0.01, momentum=0.9)

modelocnn.compile(loss='binary_crossentropy', optimizer=sgd, metrics=['accuracy'])

modelocnn.fit(
    gerador_treino,
    validation_data=gerador_val,
    epochs=100
)


os.makedirs(os.path.join(base_diretorio), exist_ok=True)
caminho_modelo = os.path.join("modelocnn", "ModeloCnn_roi.keras")
modelocnn.save(caminho_modelo)

