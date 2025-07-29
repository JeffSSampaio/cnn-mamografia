import os
from PIL import Image


pasta_raiz ='/all_mias/'

pasta_raiz = os.path.join(os.getcwd(), 'all_mias')


for diretorios, arquivos in os.walk(pasta_raiz):
    for arquivo in arquivos:
        if arquivo.lower().endswith('.pgm'):
            caminho_pgm = os.path.join(diretorios, arquivo)
            caminho_png = os.path.splitext(caminho_pgm)[0] + '.png'
            try:
                with Image.open(caminho_pgm) as img:
                    img.save(caminho_png)
                print(f'Convertido: {caminho_pgm} -> {caminho_png}')
                os.remove(caminho_pgm)
                print(f'Apagado: {caminho_pgm}')
            except Exception as e:
                print(f'Erro ao converter {caminho_pgm}: {e}') 


def apagar_pgm(pasta_raiz):
    for root, dirs, files in os.walk(pasta_raiz):
        for file in files:
            if file.lower().endswith('.pgm'):
                caminho_pgm = os.path.join(root, file)
                try:
                    os.remove(caminho_pgm)
                    print(f'Apagado: {caminho_pgm}')
                except Exception as e:
                    print(f'Erro ao apagar {caminho_pgm}: {e}')

apagar_pgm(pasta_raiz)

