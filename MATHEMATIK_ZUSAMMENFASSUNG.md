# Mathematische Zusammenfassung der Zeitparametrisierung

## Prozedurale Umsetzung und Speicher

Alle mathematischen Datenstrukturen und Funktionen liegen in `path_optimizer.py`.
`Optimizer()` reserviert beim Programmstart die Eingabebahn, die extrahierte
Schweissbahn, das Ergebnis und einen wiederverwendbaren `Workspace`.

`Polynomial` ist ein Datensatz mit festem Koeffizientenarray und belegtem Grad.
Auswertung, Ableitung, Kombination und Multiplikation erfolgen durch normale
Funktionen. Operationen schreiben in explizit uebergebene Ausgabedatensaetze.
Ausser Kopieren und Skalieren erfordern sie getrennte Eingabe- und Ausgabebereiche.
`scale_argument(source, k, result)` beschreibt `p(k*u)`;
`scale_polynomial(source, k, result)` beschreibt `k*p(u)`.

Kapazitaeten sind zentral definiert: `MAX_SEGMENTS = 4096` je Bahn und
`MAX_POLYNOMIAL_DEGREE = 10`. Die Excel-Bahn bleibt kubisch; die groessere
Polynomkapazitaet deckt ihre Winkel-Hilfspolynome ab (Zwischenprodukte bis Grad 9).
Nullstellen- und Winkelzweigarrays besitzen ebenfalls feste Kapazitaeten.
Ueberschreitungen werden explizit gemeldet. Andere Eingangspolynomgrade erfordern
eine erneute Dimensionierung der Zwischenprodukte.

Die Nullstellensuche bleibt rekursiv. Jede Rekursionstiefe besitzt einen eigenen,
beim Initialisieren reservierten Frame. Dessen Ergebnis gilt bis zum naechsten
Aufruf auf derselben Tiefe. Es werden keine Listen angehaengt oder vergroessert.
`PathData.count`, Polynomgrad und die jeweiligen Ergebniszaehler bestimmen,
welcher Teil eines Arrays belegt ist.

Intervalle besitzen `lower`, `upper`, `valid` und `unbounded`. Bei `unbounded`
ist `upper` kein gueltiger Grenzwert. `TangentAngle` speichert Ableitungspolynome
und Winkelzweige; `prepare_angle` und `angle_value` verarbeiten diesen Datensatz.

Dies bildet feste Speicherbereiche fuer die Portierung ab. Python selbst bleibt
wegen seiner Zahlenobjekte und Laufzeit keine allokationsfreie SPS-Implementierung.
Excel-Import und -Export liegen in `main.py`, die Qt-Diagramme in
`path_diagrams.py`. Der Rechenkern importiert ausschliesslich `math`. Fehler werden weiterhin
als `ValueError` an den Programmstart gemeldet; auf SIMOTION kann diese Schnittstelle
auf Fehlercodes abgebildet werden.

Der Excel-Export uebernimmt gespeicherte Ergebniswerte. Pro Segment stehen der
Startwinkel und die lokale Geschwindigkeitsobergrenze; die letzte Zeile enthaelt
Gesamtzeit und globale Geschwindigkeit. Eine unbegrenzte lokale Geschwindigkeit
wird mit `unbounded` gekennzeichnet.

## Problemstellung

Gegeben ist eine bereits geometrisch optimierte zweidimensionale Schweissbahn.
Die Bahngeometrie selbst wird nicht mehr veraendert. Gesucht ist nur eine
Zeitparametrisierung, also eine Abbildung von der Bogenlaenge beziehungsweise
Segmentkoordinate auf die Zeit.

Die Bahn besteht aus stueckweisen kubischen Polynomen fuer die Koordinaten
`x` und `y`. Fuer jedes Segment ist eine kumulierte Startbogenlaenge `sb_i`
gegeben. Lokal wird innerhalb eines Segments

```text
u = s - sb_i
```

verwendet. Damit gilt fuer ein Segment:

```text
x_i(u) = ax_i + bx_i*u + cx_i*u^2 + dx_i*u^3
y_i(u) = ay_i + by_i*u + cy_i*u^2 + dy_i*u^3
```

Ziel ist die maximal zulaessige konstante Bahngeschwindigkeit `V`, mit der die
gesamte Bahn abgefahren werden kann, ohne Grenzwerte fuer Achsgeschwindigkeit,
Achsbeschleunigung, Winkelgeschwindigkeit und Winkelbeschleunigung zu verletzen.

## Zeitparametrisierung

Es wird kein variables Geschwindigkeitsprofil gesucht. Die Optimierungsvariable
ist ein einzelner Skalar:

```text
V = ds/dt = konstant
```

Daraus folgt:

```text
s(t) = V*t
d^2s/dt^2 = 0
```

Aus den urspruenglichen Segmentgrenzen `sb_i` werden dadurch Zeitgrenzen:

```text
tb_i = sb_i / V
T    = L / V
```

Ein geometrisches Polynom wird mit der lokalen Zeit

```text
tau = t - tb_i
```

zu einem zeitabhaengigen Polynom:

```text
p_i(t) = A + B*tau + C*tau^2 + D*tau^3
```

mit:

```text
A = a
B = b*V
C = c*V^2
D = d*V^3
```

## Ableitungen von x und y

Fuer ein kubisches Polynom

```text
p(u) = a + b*u + c*u^2 + d*u^3
```

gelten:

```text
p'(u)  = b + 2*c*u + 3*d*u^2
p''(u) = 2*c + 6*d*u
```

Da `V` konstant ist, ergeben sich die zeitlichen Groessen durch die
Kettenregel:

```text
dx/dt   = x'(s)*V
dy/dt   = y'(s)*V
d2x/dt2 = x''(s)*V^2
d2y/dt2 = y''(s)*V^2
```

Die Geschwindigkeitsfunktionen `x'(s)` und `y'(s)` sind quadratisch. Ihre
Extrema liegen deshalb an den Segmentgrenzen oder an der analytischen inneren
Extremstelle. Die Beschleunigungsfunktionen `x''(s)` und `y''(s)` sind linear;
ihre Extrema liegen an den Segmentgrenzen.

## Behandlung des Tangentenwinkels alpha

Der theoretische Aufgabentext beschreibt zunaechst die vereinfachte
Bogenlaengenvariante:

```text
alpha(s) = atan2(y'(s), x'(s))
```

Falls exakt gilt

```text
x'(s)^2 + y'(s)^2 = 1
```

kann die Winkelaenderung als Polynom geschrieben werden:

```text
alpha'(s) = x'(s)*y''(s) - y'(s)*x''(s)
```

Der Code verwendet hier bewusst die allgemeinere Berechnung. Das ist die grosse
Abweichung gegenueber der vereinfachten Herleitung und ist so korrekt. Alpha
wird nicht als integriertes kubisches Polynom aus der idealen
Bogenlaengenannahme berechnet, sondern direkt aus der tatsaechlichen Tangente:

```text
alpha = atan2(y', x')
```

Fuer die Ableitungen wird entsprechend die allgemeine Form beruecksichtigt:

```text
alpha'(s) = (x'(s)*y''(s) - y'(s)*x''(s))
            / (x'(s)^2 + y'(s)^2)
```

Damit bleibt die Berechnung auch dann gueltig, wenn die Eingangspolynome nur
naeherungsweise bogenlaengenparametrisiert sind. Im Code wird die Tangente pro
Segment skaliert und ueber eine normierte Variable `z in [0, 1]` betrachtet.
Die Extremstellen der Winkelgeschwindigkeit und Winkelbeschleunigung werden
ueber Polynome fuer Zaehler, Nenner und deren Ableitungen bestimmt, ohne die
Bahn einfach punktweise zu samplen.

Fuer den ausgegebenen Winkelverlauf nutzt die Klasse `TangentAngle` eine exakte
`atan2`-Darstellung mit kontinuierlicher Zweigwahl. Dadurch entstehen keine
kuenstlichen Spruenge bei `+pi` beziehungsweise `-pi`.

## Nebenbedingungen

Fuer alle Punkte der Bahn muessen die Grenzwerte eingehalten werden:

```text
VX_MIN <= x'(s)*V       <= VX_MAX
VY_MIN <= y'(s)*V       <= VY_MAX
AX_MIN <= x''(s)*V^2    <= AX_MAX
AY_MIN <= y''(s)*V^2    <= AY_MAX

ALPHA_V_MIN <= alpha'(s)*V    <= ALPHA_V_MAX
ALPHA_A_MIN <= alpha''(s)*V^2 <= ALPHA_A_MAX
```

Die Grenzen werden nicht als symmetrisch angenommen. Deshalb liefert jede
Bedingung allgemein ein zulaessiges Intervall fuer `V`, nicht nur eine obere
Schranke. Beim Teilen durch negative Ableitungswerte muss sich die Richtung der
Ungleichung umkehren.

Fuer Beschleunigungsgrenzen wird sinngemaess zuerst mit

```text
q = V^2
```

gerechnet. Das zulaessige Intervall fuer `q` wird danach mit der Wurzel wieder
in ein Intervall fuer `V` ueberfuehrt.

## Loesungsweg im Code

Der Algorithmus arbeitet segmentweise:

1. Die Eingabedaten werden aus Excel gelesen.
2. Der eigentliche Schweissbereich wird durch den Offset am Anfang und Ende
   extrahiert.
3. Fuer jedes Segment werden die relevanten Minimal- und Maximalwerte von
   `x'`, `y'`, `x''`, `y''`, `alpha'` und `alpha''` bestimmt.
4. Jede Grenzwertbedingung wird in ein zulaessiges Geschwindigkeitsintervall
   umgerechnet.
5. Alle Intervalle eines Segments werden geschnitten.
6. Die Segmentintervalle werden zu einem globalen Intervall geschnitten.
7. Die maximale konstante Bahngeschwindigkeit ist die obere Grenze dieses
   globalen Intervalls.
8. Mit dieser Geschwindigkeit werden die `x(t)`- und `y(t)`-Polynome erzeugt.
9. Alpha wird als kontinuierliche `atan2`-Funktion der zeitlichen Tangente
   dargestellt und fuer Excel/Diagramme ausgewertet.

Falls die globale Schnittmenge leer ist oder keine positive endliche obere
Grenze besitzt, existiert keine zulaessige konstante Bahngeschwindigkeit.

## Ergebnis

Das Programm erzeugt aus der geometrischen Beschreibung der Bahn:

```text
{ sb_i, x_i(s), y_i(s) }
```

eine zeitparametrisierte Beschreibung:

```text
{ tb_i, x_i(t), y_i(t), alpha_i(t) }
```

und liefert zusaetzlich:

```text
V_opt = maximal zulaessige konstante Bahngeschwindigkeit
T     = Gesamtzeit
```

Die Bahngeometrie bleibt unveraendert. Optimiert wird ausschliesslich die eine
konstante Bahngeschwindigkeit fuer die gesamte Schweissbahn.
