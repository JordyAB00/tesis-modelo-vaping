# Un modelo matemático del vapeo en jóvenes de Costa Rica

*A mathematical model of youth vaping in Costa Rica. English summary below.*

El uso de vapeadores entre jóvenes costarricenses de 15 a 19 años pasó de 4 % en 2021 a 13 % en 2025. Este repositorio contiene el código del trabajo final de la maestría en métodos matemáticos y aplicaciones, énfasis en ciencia de datos (Universidad de Costa Rica, 2026), realizado en coautoría. La pregunta: **qué medida conviene aplicar primero.**

## La idea

El vapeo se transmite por influencia social, así que se modela como una epidemia. La población se divide en cinco grupos: susceptibles (S), predispuestos (P), quienes vapean (V), quienes lo dejaron por un tiempo (Qt) y quienes lo dejaron para siempre (Qp).

$$
\begin{aligned}
S' &= q\mu - \phi\beta SV - \mu S \\
P' &= (1-q)\mu - \phi_p\beta_p PV - \mu P \\
V' &= \phi\beta SV + \phi_p\beta_p PV + \rho Q_t V - (\mu+\gamma_t+\gamma_p)V \\
Q_t' &= \gamma_t V - \rho Q_t V - \mu Q_t \\
Q_p' &= \gamma_p V - \mu Q_p
\end{aligned}
$$

## Resultados

Años para bajar de 13 % a menos de 1 % en el escenario base (R₀ = 0,69):

| Medida | Años |
|---|---|
| Sin intervención | 18,5 |
| Testimonios de exvapeadores | 15,2 |
| Apoyo para dejarlo | 13,9 |
| Campañas de concientización | 9,9 |
| Las tres juntas | 7,6 |

![Comparación de intervenciones según R0](comparacion_intervenciones_R0.png)

Al ajustar la transmisión al crecimiento observado entre 2021 y 2025, R₀ sube a 2,26. Además, el modelo presenta una bifurcación hacia atrás: con ciertos parámetros, el vapeo puede persistir aunque R₀ sea menor que 1.

![Bifurcación hacia atrás](bifurcacion_hacia_atras.png)

## Qué incluye el código

- Puntos de equilibrio, estabilidad y R₀.
- Simulación de escenarios e intervenciones.
- Análisis de sensibilidad, univariado y por pares de parámetros.
- Calibración inversa con los datos de Costa Rica.
- Bifurcación hacia atrás y simulación Monte Carlo.

## Cómo ejecutarlo

```bash
pip install numpy scipy matplotlib
python Vaping_code.py
```

Imprime el análisis completo y guarda las figuras en la carpeta actual.

## Límites

La mayoría de los parámetros viene de la literatura internacional y la calibración usa dos puntos de prevalencia. Sirve para comparar medidas, no para pronosticar cuántas personas vapearán en un año determinado.

## English summary

Vaping among Costa Ricans aged 15 to 19 rose from 4% (2021) to 13% (2025). This co-authored master's project models it as a social epidemic with five differential equations and compares interventions. In the base scenario, awareness campaigns cut the time to fall below 1% from 18.5 to 9.9 years; all three measures together, to 7.6. Calibrated to the observed growth, R₀ = 2.26. The model also shows a backward bifurcation: vaping can persist even when R₀ < 1.
