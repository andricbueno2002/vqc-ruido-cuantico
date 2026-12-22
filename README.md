# Impacto del ruido cuántico en un clasificador cuántico variacional (VQC)

**Integrantes:** Dayana Angela Castilla Vargas, Jhon Kevin Halanocca Surco, Andric Jeremy Bueno Lescano
Ingeniería Informática y de Sistemas, Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)

## Descripción del proyecto

Un VQC es un circuito cuántico con giros ajustables que aprende a clasificar. En este proyecto, un VQC de 4 qubits aprende a reconocer 3 especies de flores (dataset Iris). Medimos cuánto empeora cuando el equipo cuántico tiene ruido, es decir, errores.

Todo se simula en una computadora normal con Qiskit. No se usa un equipo cuántico real.

**Escenarios comparados**

| Escenario | Entrena con ruido | Se prueba con ruido |
|---|---|---|
| E0: ideal exacto | No | No |
| E1: ideal con 4096 mediciones | No | No |
| E2: ruido al probar | No | Sí |
| E3: ruido en todo | Sí | Sí |

**Ruidos probados:** M1 despolarización, M2 inversión de bit, M3 relajación térmica, M4 error de lectura y M5 todos juntos, con los valores del equipo simulado FakeManilaV2.

**Evaluación:** validación cruzada de 5 partes, repetida 10 veces (50 particiones).

## Contenido

| Archivo o carpeta | Qué es |
|---|---|
| `experimento.py` | Entrena y prueba el modelo con cada ruido |
| `analisis.py` | Calcula las tablas y las pruebas estadísticas |
| `figuras.py` | Dibuja los gráficos |
| `requirements.txt` | Librerías necesarias |
| `dataset/iris.csv` | Dataset usado |
| `resultados/` | Resultados ya calculados |
| `figuras/` | Gráficos |

## Dataset

Iris: 150 flores, 50 de cada especie (setosa, versicolor y virginica), con 4 medidas en centímetros: largo y ancho del sépalo, y largo y ancho del pétalo.

`experimento.py` carga estos datos desde scikit-learn (`load_iris`). `dataset/iris.csv` es una copia de los mismos valores, para poder verlos sin ejecutar nada.

## Instrucciones de instalación

Se necesita Python 3.13 de 64 bits. Descargue el repositorio con **Code > Download ZIP**, descomprímalo y abra una terminal en la carpeta.

Windows (cmd):

```
python -m venv entorno
entorno\Scripts\activate.bat
pip install -r requirements.txt
```

Linux:

```
python3 -m venv entorno
source entorno/bin/activate
pip install -r requirements.txt
```

## Ejemplo de ejecución

**1. Comprobar el cálculo contra el simulador Qiskit Aer** (menos de 1 minuto):

```
python experimento.py --validar
```

Salida (primeras líneas):

```
Validación contra Qiskit Aer:
  L=2 0    diferencia máxima con AerSimulator (200000 shots): 0.0028
  L=4 0    diferencia máxima con AerSimulator (200000 shots): 0.0027
  L=2 N1   diferencia máxima con AerSimulator (200000 shots): 0.0024
```

Una diferencia cercana a 0 indica que ambos cálculos coinciden.

**2. Prueba corta** (unos 2 minutos). Guarda en la carpeta `prueba` y no toca los resultados finales:

```
python experimento.py --repeticiones 1 --out prueba
```

**3. Tablas y gráficos a partir de los resultados incluidos** (unos segundos):

```
python analisis.py
python figuras.py
```

**4. Experimento completo** (unos 15 minutos con 2 procesadores). Reemplaza los datos de `resultados/`:

```
python experimento.py
python analisis.py
python figuras.py
```

Los tiempos cambian según el equipo. También puede haber diferencias numéricas pequeñas.

## Resultados principales

Exactitud: porcentaje de flores acertadas. Confianza: votos que recibe la especie elegida.

| Caso | Exactitud | Confianza |
|---|---|---|
| Sin ruido (E1) | 92,0 % | 69,3 % |
| Ruido fuerte al probar (E2, M1, ε = 0,30) | 88,3 % | 40,6 % |
| Ruido fuerte también al entrenar (E3, M1, ε = 0,30) | 77,0 % | 38,8 % |
| Equipo simulado (E2, M5) | 91,7 % | 54,0 % |
| SVM clásica, como referencia | 95,9 % | no se midió |

ε (épsilon) indica cuánto cambia el ruido la votación: 0,30 equivale a unos 30 de cada 100 votos. M1 se aplicó aquí a las compuertas de 1 y de 2 qubits.

![Exactitud según el ruido](figuras/fig_res_exactitud.png)

![Entrenar con ruido (E3)](figuras/fig_res_e3.png)

![Efecto del número de capas](figuras/fig_res_profundidad.png)

![Matrices de confusión](figuras/fig_res_confusion.png)

| Hipótesis | Resultado |
|---|---|
| H1: más ruido, menos exactitud | Apoyada, pero solo cuando el ruido es fuerte |
| H2: el ruido de 2 qubits daña más que el de 1 qubit | No apoyada |
| H3: más capas, más daño | Apoyo parcial: empeoran las votaciones, casi no la exactitud |
| H4: entrenar con ruido ayuda | No apoyada: la exactitud fue menor en las 25 condiciones |
