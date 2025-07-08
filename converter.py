import os
import subprocess

pasta = 'pastacomimagens'

for caminhoAtual,subpastas,arquivos in os.walk(pasta):
    for arquivo in arquivos:
        if arquivo.endswith('.dcm'):
            caminhoCompleto = os.path.join(caminhoAtual, arquivo)
            print(f'Convertendo {caminhoCompleto} para PNG.')
            novoCaminho = caminhoCompleto.replace('.dcm', '.png')
            subprocess.run(['convert', caminhoCompleto, novoCaminho])
            print(f'Arquivo convertido: {novoCaminho}') 


