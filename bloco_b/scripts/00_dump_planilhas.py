# Despeja (somente leitura) o conteúdo de todas as planilhas de resultados em texto.
import glob, os, pandas as pd
base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = os.path.join(base, 'bloco_b', 'saidas', '00_dump_planilhas.txt')
os.makedirs(os.path.dirname(out), exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
with open(out, 'w', encoding='utf-8') as f:
    for p in sorted(glob.glob(os.path.join(base, 'planilhas', 'resultados_*.xlsx'))) + [os.path.join(base, 'Datassets', 'DMID_PNG', x) for x in os.listdir(os.path.join(base, 'Datassets', 'DMID_PNG')) if x.endswith('.xlsx')]:
        f.write(f'\n\n######## {p}\n')
        xl = pd.read_excel(p, sheet_name=None, header=None)
        for nome, df in xl.items():
            f.write(f'\n=== SHEET: {nome} shape={df.shape}\n')
            f.write(df.head(80).to_string() + '\n')
print(open(out, encoding='utf-8').read())
