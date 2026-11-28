# Caso EduTech Pacífico · Dashboard de gobernanza

Avance 1 del curso **CDD9018 – Gobierno de datos y ética de la IA** (Magíster en Data Science, UDLA). Grupo 3: Jeniffer Godoy, Luis Munizaga y Humberto Arrieta.

**Dashboard:** https://humbertojaf18.github.io/edutech-pacifico-dashboard/

El dashboard reúne en una sola página lo que el informe presenta en seis: qué cuenta como «deserción» en los datos (riesgo R01), las pruebas de sesgo de los modelos A y B, el inventario de 43 datos, la matriz de 14 riesgos con su mapa de calor y el mapa de partes interesadas con los tres dilemas.

> El caso es ficticio. EduTech Pacífico, el Instituto Profesional IPMA y la Alerta Temprana de Permanencia son un escenario hipotético que planteó el grupo. Los datos sí son reales: el conjunto público *Predict Students' Dropout and Academic Success* de la UCI (4.424 estudiantes de un politécnico portugués).

## Qué hay en el repositorio

| Carpeta | Contenido |
|---|---|
| `docs/` | El dashboard (`index.html`) y los datos que usa (`data.js`). GitHub Pages publica esta carpeta. |
| `entregables/` | Informe (PDF y Word), planilla de inventario, matriz de riesgos y anexo con el mapa de partes interesadas. |
| `notebooks/` | Notebook con el procesamiento: auditoría de la etiqueta, sesgo histórico, modelos A y B y pruebas de equidad. |
| `data/` | `data.csv` del dataset UCI (separador `;`). |
| `scripts/` | `build_dashboard_data.py`, que recalcula todas las cifras del dashboard. |

## Cómo regenerar el dashboard

Si cambia el dataset, la planilla de inventario, la matriz de riesgos o el anexo, basta con volver a generar `docs/data.js`:

```bash
pip install -r requirements.txt
python scripts/build_dashboard_data.py
```

El script lee `data/data.csv`, las dos planillas de `entregables/` y las tablas del anexo, vuelve a entrenar los modelos A y B (regresión logística, partición 70/30 estratificada, `random_state=42`) y escribe `docs/data.js`. No hay nada que compilar: `docs/index.html` se abre directo en el navegador, también sin conexión.

Para ejecutar el notebook:

```bash
jupyter notebook notebooks/A1_Grupo3_Procesamiento_datos.ipynb
```

El notebook busca el CSV en `data/` y, si no lo encuentra, en `../data/`. Los resultados intermedios quedan en `resultados/`, que no se sube al repositorio.

## Advertencias de lectura

- Una razón bajo 0,80 en la regla del 80 % no prueba discriminación. Indica que hay que investigar si el modelo reproduce o amplifica una diferencia que ya existe en los datos.
- Las comparaciones de falsos positivos con pocos casos en la partición de prueba (aranceles atrasados, sin beca, jornada vespertina) se marcan con asterisco y no se usan para concluir.
- La etiqueta `Dropout` mezcla abandono con traslados y cambios de carrera. Mientras no se corrija (control del riesgo R01), todas las métricas de equidad se miden sobre esa etiqueta.

## Datos y licencia

Realinho, V., Vieira Martins, M., Machado, J., y Baptista, L. (2021). *Predict students' dropout and academic success* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Realinho, V., Machado, J., Baptista, L., y Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146. https://doi.org/10.3390/data7110146
