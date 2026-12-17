# Lista (sem extrair) o conteÃºdo do zip de backup ../cnn-mamografia.zip, procurando
# notebooks, logs, caches do kagglehub, planilhas e scripts que nÃ£o existam na pasta atual.
import zipfile, os, collections, sys
base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
zp = os.path.join(os.path.dirname(base), 'cnn-mamografia.zip')
out = os.path.join(base, 'bloco_b', 'saidas', '02_zip_listagem.txt')
z = zipfile.ZipFile(zp)
infos = z.infolist()
cont = collections.Counter()
interessantes = []
for i in infos:
    n = i.filename
    d = os.path.dirname(n)
    parts = d.split('/')
    cont['/'.join(parts[:4])] += 1
    low = n.lower()
    if not low.endswith(('.png', '.jpg', '.tif', '.pgm', '.txt')) or 'version' in low or 'log' in low:
        if '/venv/' not in low and 'site-packages' not in low and '/.git/' not in low:
            interessantes.append((n, i.file_size, i.date_time))
with open(out, 'w', encoding='utf-8') as f:
    f.write(f'ZIP: {zp}\nTotal entradas: {len(infos)}\n\n== Contagem por diretÃ³rio (atÃ© 4 nÃ­veis) ==\n')
    for k, v in sorted(cont.items()):
        if '/venv' in k or '/.git' in k: continue
        f.write(f'{v:6d}  {k}\n')
    f.write('\n== Arquivos nÃ£o-imagem (exceto venv) ==\n')
    for n, s, dt in interessantes:
        f.write(f'{s:12d}  {dt}  {n}\n')
print(open(out, encoding='utf-8').read()[:20000])

