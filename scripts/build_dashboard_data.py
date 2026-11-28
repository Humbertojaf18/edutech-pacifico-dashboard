"""Genera docs/data.js, los datos que muestra el dashboard.

Lee el dataset UCI (data/data.csv), las planillas de inventario y de riesgos y el
anexo del mapa de partes interesadas (carpeta entregables/). Repite los cálculos
del notebook, así que las cifras del dashboard y las del informe salen de la misma
fuente.

Uso, desde la raíz del repositorio:
    python scripts/build_dashboard_data.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import openpyxl
import docx
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / 'data' / 'data.csv'
ENTREGABLES = RAIZ / 'entregables'
SALIDA = RAIZ / 'docs' / 'data.js'
SEMILLA = 42


def r1(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 1)


def r3(x):
    return round(float(x), 3)


# ------------------------------------------------------------------ dataset
df = pd.read_csv(DATOS, sep=';')
df.columns = [c.strip() for c in df.columns]
n_atributos = df.shape[1]
df['desercion'] = (df['Target'] == 'Dropout').astype(int)

resumen = {
    'registros': int(len(df)),
    'atributos': int(n_atributos),
    'faltantes': int(df.isna().sum().sum()),
    'duplicados': int(df.duplicated().sum()),
    'target': [{'clase': k, 'n': int(v), 'pct': r1(v / len(df) * 100)}
               for k, v in df['Target'].value_counts().reindex(['Graduate', 'Dropout', 'Enrolled']).items()],
}

# ---------------------------------------------- qué hay dentro de «Dropout» (R01)
e1, a1 = 'Curricular units 1st sem (enrolled)', 'Curricular units 1st sem (approved)'
e2, a2 = 'Curricular units 2nd sem (enrolled)', 'Curricular units 2nd sem (approved)'
des = df[df['desercion'] == 1]
t1 = des[a1] / des[e1].replace(0, np.nan)
t2 = des[a2] / des[e2].replace(0, np.nan)
alto = (t1 >= 0.8) & (t2 >= 0.8)
perfiles = [
    ('Aprobó 0 unidades en ambos semestres', int(((des[a1] == 0) & (des[a2] == 0)).sum())),
    ('Aprobó ≥ 80 % de lo inscrito en ambos semestres', int(alto.sum())),
    ('… y además tenía los aranceles al día', int((alto & (des['Tuition fees up to date'] == 1)).sum())),
    ('Sin unidades inscritas en ambos semestres', int(((des[e1] == 0) & (des[e2] == 0)).sum())),
]
etiqueta = {
    'total_dropout': int(len(des)),
    'perfiles': [{'perfil': p, 'n': n, 'pct': r1(n / len(des) * 100)} for p, n in perfiles],
}
vias = {1: 'Ingreso regular', 17: 'Ingreso regular', 18: 'Ingreso regular',
        42: 'Traslado o cambio de carrera', 43: 'Traslado o cambio de carrera',
        51: 'Traslado o cambio de carrera', 57: 'Traslado o cambio de carrera',
        39: 'Mayores de 23 años', 7: 'Titulados de otra carrera'}
df['via_ingreso'] = df['Application mode'].map(vias).fillna('Otras vías')
via = df.groupby('via_ingreso')['desercion'].agg(['size', 'mean']).sort_values('mean')
etiqueta['via_ingreso'] = [{'via': k, 'n': int(r['size']), 'tasa': r1(r['mean'] * 100)} for k, r in via.iterrows()]
etiqueta['tasa_global'] = r1(df['desercion'].mean() * 100)

# ------------------------------------------------- tasas históricas por grupo
df['tramo_edad'] = pd.cut(df['Age at enrollment'], [0, 20, 24, 100], labels=['≤ 20 años', '21–24 años', '≥ 25 años'])
etiquetas = {
    'Gender': {0: 'Mujer', 1: 'Hombre'},
    'Debtor': {0: 'No deudor', 1: 'Deudor'},
    'Tuition fees up to date': {0: 'Aranceles atrasados', 1: 'Aranceles al día'},
    'Scholarship holder': {0: 'Sin beca', 1: 'Con beca'},
    'Daytime/evening attendance': {0: 'Vespertina', 1: 'Diurna'},
    'International': {0: 'Nacional', 1: 'Internacional'},
    'Educational special needs': {0: 'Sin NEE', 1: 'Con NEE'},
}
nombre_var = {'Gender': 'Género', 'tramo_edad': 'Edad al matricularse', 'Debtor': 'Deuda',
              'Tuition fees up to date': 'Aranceles', 'Scholarship holder': 'Beca',
              'Daytime/evening attendance': 'Jornada', 'International': 'Condición internacional',
              'Educational special needs': 'NEE'}
pares = [('Gender', 'Mujer', 'Hombre'), ('tramo_edad', '≤ 20 años', '≥ 25 años'), ('Debtor', 'No deudor', 'Deudor'),
         ('Tuition fees up to date', 'Aranceles al día', 'Aranceles atrasados'),
         ('Scholarship holder', 'Con beca', 'Sin beca'), ('Daytime/evening attendance', 'Diurna', 'Vespertina'),
         ('International', 'Nacional', 'Internacional'), ('Educational special needs', 'Sin NEE', 'Con NEE')]


def grupo(frame, col):
    return frame[col].map(etiquetas[col]) if col in etiquetas else frame[col].astype(str)


historico = []
for col, ref, comp in pares:
    g = grupo(df, col)
    fila = {'variable': nombre_var[col], 'ref': ref, 'comp': comp}
    for lado, nombre in (('ref', ref), ('comp', comp)):
        m = g == nombre
        fila[f'n_{lado}'] = int(m.sum())
        fila[f'tasa_{lado}'] = r1(df.loc[m, 'desercion'].mean() * 100)
    fila['razon'] = round((100 - fila['tasa_comp']) / (100 - fila['tasa_ref']), 2)
    historico.append(fila)

# ----------------------------------------------------------- prueba de proxy
sensibles = ['Gender', 'Nacionality', 'International', "Mother's qualification", "Father's qualification",
             "Mother's occupation", "Father's occupation"]
categoricas = ['Marital status', 'Application mode', 'Course', 'Previous qualification', 'Nacionality',
               "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
excluir = ['Target', 'desercion', 'via_ingreso', 'tramo_edad']


def pipeline(cols):
    cat = [c for c in categoricas if c in cols]
    num = [c for c in cols if c not in cat]
    pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=10), cat),
                             ('num', StandardScaler(), num)])
    return Pipeline([('pre', pre), ('lr', LogisticRegression(max_iter=3000))])


cols_sin = [c for c in df.columns if c not in sensibles + excluir]
auc_genero_todo = cross_val_score(pipeline(cols_sin), df[cols_sin], df['Gender'], cv=5, scoring='roc_auc').mean()
auc_genero_curso = cross_val_score(pipeline(['Course']), df[['Course']], df['Gender'], cv=5, scoring='roc_auc').mean()
nombres_carrera = {33: 'Tec. Biocombustibles', 171: 'Animación y Multimedia', 8014: 'Servicio Social (vesp.)',
                   9003: 'Agronomía', 9070: 'Diseño de Comunicación', 9085: 'Enfermería Veterinaria',
                   9119: 'Ing. Informática', 9130: 'Equinocultura', 9147: 'Gestión', 9238: 'Servicio Social',
                   9254: 'Turismo', 9500: 'Enfermería', 9556: 'Higiene Oral', 9670: 'Publicidad y Marketing',
                   9773: 'Periodismo', 9853: 'Educación Básica', 9991: 'Gestión (vesp.)'}
carreras = df.groupby('Course').agg(n=('Gender', 'size'), hombres=('Gender', 'mean'), tasa=('desercion', 'mean'))
proxy = {
    'auc_genero_resto': round(float(auc_genero_todo), 2),
    'auc_genero_carrera': round(float(auc_genero_curso), 2),
    'carreras': [{'carrera': nombres_carrera.get(int(k), str(k)), 'n': int(r['n']),
                  'pct_hombres': r1(r['hombres'] * 100), 'tasa': r1(r['tasa'] * 100)} for k, r in carreras.iterrows()],
}

# -------------------------------------------------------- modelos base A y B
y = df['desercion']
cols_A = [c for c in df.columns if c not in excluir]
cols_B = [c for c in cols_A if c not in sensibles]
X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.3, stratify=y, random_state=SEMILLA)
te = X_te.copy()
te['y'] = y_te.values
modelos = {}
for nombre, cols in (('A', cols_A), ('B', cols_B)):
    m = pipeline(cols).fit(X_tr[cols], y_tr)
    p = m.predict_proba(X_te[cols])[:, 1]
    alerta = (p >= 0.5).astype(int)
    te[f'alerta_{nombre}'] = alerta
    modelos[nombre] = {'variables': len(cols), 'auc': r3(roc_auc_score(y_te, p)),
                       'recall': r3(recall_score(y_te, alerta)), 'precision': r3(precision_score(y_te, alerta)),
                       'pct_alertados': r1(alerta.mean() * 100)}

equidad = []
for col, ref, comp in pares[:6]:
    g = grupo(te, col)
    fila = {'variable': nombre_var[col], 'ref': ref, 'comp': comp}
    for lado, nombre in (('ref', ref), ('comp', comp)):
        s = te[g == nombre]
        neg = s[s['y'] == 0]
        fila[f'n_{lado}'] = int(len(s))
        fila[f'neg_{lado}'] = int(len(neg))
        for mdl in ('A', 'B'):
            fila[f'alerta_{mdl}_{lado}'] = r1(s[f'alerta_{mdl}'].mean() * 100)
            fila[f'fpr_{mdl}_{lado}'] = r1(neg[f'alerta_{mdl}'].mean() * 100)
    for mdl in ('A', 'B'):
        fila[f'razon_{mdl}'] = round((100 - fila[f'alerta_{mdl}_comp']) / (100 - fila[f'alerta_{mdl}_ref']), 2)
        fila[f'fpr_veces_{mdl}'] = round(fila[f'fpr_{mdl}_comp'] / fila[f'fpr_{mdl}_ref'], 1) if fila[f'fpr_{mdl}_ref'] else None
    equidad.append(fila)

superior = {2, 3, 4, 5, 6, 39, 40, 41, 42, 43, 44}
con_sup = df["Mother's qualification"].isin(superior) | df["Father's qualification"].isin(superior)
padres = {'tasa_con_superior': r1(df.loc[con_sup, 'desercion'].mean() * 100), 'n_con': int(con_sup.sum()),
          'tasa_sin_superior': r1(df.loc[~con_sup, 'desercion'].mean() * 100), 'n_sin': int((~con_sup).sum())}

# ------------------------------------------------------------- inventario
wb = openpyxl.load_workbook(ENTREGABLES / 'A1_Grupo3_Inventario.xlsx', data_only=True)
ws = wb['Inventario de datos']
cab = ['id', 'dato', 'clasificacion', 'base', 'uso', 'proxy', 'grupo', 'descripcion', 'fuente', 'titular', 'owner', 'retencion']
inventario = []
for fila in ws.iter_rows(min_row=2, values_only=True):
    if not fila[1]:
        continue
    inventario.append({k: (str(v) if v is not None else '') for k, v in zip(cab, fila)})
ficha = {str(r[0]): str(r[1]) for r in wb['Sistema de IA'].iter_rows(min_row=2, values_only=True) if r[0] and r[1]}

# ---------------------------------------------------------------- riesgos
TIPO_RIESGO = {  # clasificación usada en el informe, sección 4
    'R01': 'Sesgo', 'R02': 'Sesgo', 'R06': 'Sesgo', 'R12': 'Sesgo', 'R13': 'Sesgo',
    'R03': 'Privacidad', 'R04': 'Privacidad', 'R09': 'Privacidad',
    'R07': 'Transparencia', 'R08': 'Transparencia',
    'R05': 'Seguridad y robustez', 'R10': 'Seguridad y robustez',
    'R11': 'Responsabilidad', 'R14': 'Responsabilidad',
}
COMPLEMENTO = {  # controles detectivos de los riesgos críticos (informe, sección 5)
    'R01': 'Revisión semestral de 50 «desertores»: si más del 10 % son traslados, se corrige la etiqueta.',
    'R02': 'Medición semestral de razón y falsos positivos en alertas reales; si un grupo falla, se revisan sus alertas.',
    'R04': 'Revisión mensual del registro de accesos para detectar consultas no autorizadas.',
}
wr = openpyxl.load_workbook(ENTREGABLES / 'A1_Grupo3_Riesgos.xlsx', data_only=True)['Matriz de riesgos']
riesgos = []
for fila in wr.iter_rows(min_row=2, max_row=16, values_only=True):
    if not fila[1]:
        continue
    rid, evento, causa, afectados, norma, p, i, nivel, categoria, control, tipo, resp = fila[:12]
    riesgos.append({'id': rid, 'evento': evento, 'causa': causa, 'afectados': afectados, 'norma': norma,
                    'p': int(p), 'i': int(i), 'nivel': int(p) * int(i),
                    'categoria': categoria or ('Crítico' if p * i >= 15 else 'Alto' if p * i >= 8 else 'Medio' if p * i >= 4 else 'Bajo'),
                    'control': control, 'tipo_control': tipo, 'responsable': resp,
                    'tipo_riesgo': TIPO_RIESGO.get(rid, ''), 'complemento': COMPLEMENTO.get(rid, '')})

# --------------------------------------------------- partes interesadas y dilemas
anexo = docx.Document(ENTREGABLES / 'A1_Grupo3_Anexo_Mapa_partes_interesadas.docx')


def tabla(t):
    filas = []
    for r in t.rows:
        celdas, previa = [], None
        for c in r.cells:
            if c._tc is previa:
                continue
            previa = c._tc
            celdas.append(' '.join(c.text.split()))
        filas.append(celdas)
    return filas


t1, t2, t3, t4 = (tabla(anexo.tables[k]) for k in (1, 2, 3, 4))
partes = []
for f1, f2 in zip(t1[1:], t2[1:]):
    partes.append({'categoria': f1[0], 'parte': f1[1], 'relacion': f1[2], 'importa': f1[3], 'datos': f1[4],
                   'corto': f2[0], 'influencia': f2[1], 'interes': f2[2], 'cuadrante': f2[3], 'estrategia': f2[4]})
principios = {'encabezado': t3[0], 'filas': t3[1:]}
dilemas = {'campos': [f[0] for f in t4[1:]], 'dilemas': [[f[k] for f in t4[1:]] for k in (1, 2, 3)]}

datos = {
    'generado': pd.Timestamp.now(tz='America/Santiago').strftime('%Y-%m-%d %H:%M'),
    'resumen': resumen, 'etiqueta': etiqueta, 'historico': historico, 'proxy': proxy,
    'modelos': modelos, 'equidad': equidad, 'padres': padres,
    'inventario': inventario, 'ficha_sistema': ficha, 'riesgos': riesgos,
    'partes': partes, 'principios': principios, 'dilemas': dilemas,
}
SALIDA.write_text('// Generado por scripts/build_dashboard_data.py. No editar a mano.\nwindow.DASH = '
                  + json.dumps(datos, ensure_ascii=False, indent=1) + ';\n', encoding='utf-8')
print(f'Escrito {SALIDA.relative_to(RAIZ)}: {len(inventario)} datos, {len(riesgos)} riesgos, {len(partes)} partes interesadas')
