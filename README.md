# Projeto CNN Mamografia

Olá! Este projeto foi desenvolvido por mim para classificação de imagens de mamografia utilizando redes neurais convolucionais (CNN). O objetivo é identificar e categorizar imagens em três classes: Benigno, Maligno e Sem_Tumor, auxiliando no diagnóstico de câncer de mama.

## Estrutura do Projeto

- **criar_datasset.py**: Script responsável por organizar, separar e preparar os datasets para treino, validação e testes. Também gera arquivos de referência e relatórios.
- **modelo.py**: Implementa e treina o modelo CNN, utilizando as imagens preparadas. Salva o modelo treinado e os resultados do treinamento.
- **teste.py**: Realiza a avaliação do modelo sobre o conjunto de testes (Testes_KAU), compara com as classes reais (referenciadas no Excel), gera relatório de acertos/erros e gráficos.
- **requirements.txt**: Lista de dependências necessárias para rodar o projeto.
- **README.md**: Este arquivo de documentação.
- **datassetModelo/**: Pasta com imagens separadas para treino e validação, organizadas por classe.
- **Datassets/**: Pasta com os datasets originais e arquivos de referência.
- **modelocnn/**: Pasta onde o modelo treinado é salvo.
- **planilhas/**: Planilhas de referência e resultados.

## Como funciona

1. **Preparação dos Dados**
	- Utilizo o script `criar_datasset.py` para baixar, organizar e separar as imagens dos datasets (DMID, MIAS, KAU).
	- As imagens são divididas em pastas de treino e validação, conforme suas classes.
	- Para o KAU, crio um conjunto de testes e um Excel de referência.

2. **Treinamento do Modelo**
	- O script `modelo.py` define a arquitetura da CNN, realiza o treinamento com as imagens separadas e salva o modelo.
	- Utilizo técnicas de data augmentation e balanceamento de classes.
	- Os resultados do treinamento são salvos em uma planilha.

3. **Avaliação do Modelo**
	- Com o script `teste.py`, classifico as imagens do conjunto de testes.
	- Comparo as predições com as classes reais do Excel.
	- Gero um relatório de acertos e erros, além de gráficos de desempenho por classe.

## Classes Utilizadas

- **Benigno**: Imagens de tumores benignos.
- **Maligno**: Imagens de tumores malignos.
- **Sem_Tumor**: Imagens sem tumor (negativas).

## Datasets

- **DMID**: Breast Cancer Mammography Dataset.
- **MIAS**: Mammographic Image Analysis Society Dataset.
- **KAU**: BCMD Mamography Dataset.

Os datasets são baixados automaticamente pelo script, caso não estejam presentes.

## Resultados

- O modelo salva os resultados do treinamento e da avaliação em planilhas.
- Os gráficos mostram a quantidade de acertos e erros por classe.
- O script de teste exibe a performance do modelo de forma clara.

## Como executar

1. Instale as dependências:
	```bash
	pip install -r requirements.txt
	```
2. Execute a preparação dos dados:
	```bash
	python criar_datasset.py
	```
3. Treine o modelo:
	```bash
	python modelo.py
	```
4. Avalie o modelo:
	```bash
	python teste.py
	```

## Observações

- O projeto foi desenvolvido para facilitar o fluxo de pesquisa e experimentação com CNNs em mamografia.
- Todos os scripts são comentados e organizados para fácil manutenção.
- Os resultados são salvos automaticamente para análise posterior.

## Contato

Caso tenha dúvidas ou sugestões, fique à vontade para entrar em contato comigo.

---

Este projeto representa minha experiência prática com deep learning aplicado à saúde, buscando contribuir para o diagnóstico precoce do câncer de mama.
# cnn-mamografia