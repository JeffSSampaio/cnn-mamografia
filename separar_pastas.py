import os
import shutil
import pandas as pd

os.makedirs('datassetDMID/teste', exist_ok=True)
os.makedirs('datassetDMID/treino/benigno', exist_ok=True)
os.makedirs('datassetDMID/treino/maligno', exist_ok=True)
arquivo = 'Metadata.xlsx'

df = pd.read_excel(arquivo, sheet_name='Tabela')

def SepararPastas(caminho_imgs):
    for i,linha in df.iterrows():
        nome_arquivo = str(linha['Image']).strip() 
        nome_arquivo_png = nome_arquivo + '.png'
        caminho_completo = os.path.join(caminho_imgs, nome_arquivo_png)

        if not os.path.exists(caminho_completo):
            print(f"Arquivo não encontrado: {caminho_completo}")
            continue

        classe = str(linha['Class of abnormality']).strip().upper()

        if classe == 'M':
            shutil.copy(caminho_completo, 'datassetDMID/treino/maligno')
            print(f"Arquivo {nome_arquivo_png} copiado para a pasta maligno.")
        elif classe == 'B':
            shutil.copy(caminho_completo, 'datassetDMID/treino/benigno')
            print(f"Arquivo {nome_arquivo_png} copiado para a pasta benigno.")
        else:
            print(f"Classe desconhecida: {linha['Class of abnormality']} para o arquivo {nome_arquivo_png}")

def deslocarImgs (caminho_imgs, caminho_destino):
    for arquivo in os.listdir(caminho_imgs):
        if arquivo.endswith('.png'):
            caminho_completo = os.path.join(caminho_imgs, arquivo)
            shutil.move(caminho_completo, caminho_destino)
            print(f"Arquivo {arquivo} movido para {caminho_destino}")

#SepararPastas(r'C:\Users\jeffe_cjks0ez\Desktop\fapemaProjeto\cnn-mamografia\DMID_PNG\512\PLA_PNG')

deslocarImgs(r'C:\Users\jeffe_cjks0ez\Desktop\fapemaProjeto\cnn-mamografia\DMID_PNG\1024\TIFF', 'datassetDMID/teste')