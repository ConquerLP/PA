# Mathematik, Algorithmen und Speicheraufbau

Diese Beschreibung bezieht sich auf die aktuelle prozedurale Implementierung.
Sie erklärt die Rechnung und die Vorbereitung auf eine Portierung nach SIMOTION.

## 1. Zuständigkeiten der Dateien

| Datei | Aufgabe |
|---|---|
| `path_optimizer.py` | Mathematische Datensätze, feste Speicherbereiche und Berechnungen; importiert ausschliesslich `math`. |
| `main.py` | Initialisierung, Excel-Import, Aufruf des Rechenkerns und Excel-Export. |
| `path_diagrams.py` | Darstellung der berechneten Bahn und Winkel mit Qt/pyqtgraph. |

Der Rechenkern liest und schreibt keine Dateien. Seine Funktionen bekommen
Eingabedaten, Arbeitsbereiche und Ausgabedatensätze explizit übergeben.

## 2. Ziel und Annahmen

Gegeben ist eine Bahn aus kubischen Segmentpolynomen. Gesucht ist die grösste
zulässige **konstante** Geschwindigkeit des Bahnparameters `s`:

```text
V = ds/dt > 0
```

Die Geometrie wird nicht optimiert. Der Code erzeugt weder ein variables
Geschwindigkeitsprofil noch Anfahr- oder Bremsrampen. Die lokalen Segmentgrenzen
für die Geschwindigkeit dienen dazu, eine gemeinsame Geschwindigkeit für die
gesamte Schweissbahn zu bestimmen.

`s` wird als Bogenlänge in Metern interpretiert. Sind die Eingangspolynome nur
näherungsweise bogenlängenparametrisiert, ist `V` exakt die konstante
Parametergeschwindigkeit; die tatsächliche geometrische Geschwindigkeit ist
`V * sqrt(x'(s)^2 + y'(s)^2)` und daher nur näherungsweise konstant.
Die Achs- und Winkelableitungen werden aus den tatsächlich vorliegenden
Polynomen berechnet.

Die Diagramme `s(t)`, `s'(t)` und `s''(t)` zeigen die geometrische
Strecke und ihre zeitlichen Ableitungen aus den Ergebnis-Zeitpolynomen:
`s'(t) = sqrt(x_dot(t)^2 + y_dot(t)^2)` und
`s''(t) = (x_dot*x_ddot + y_dot*y_ddot) / s'(t)`.
`s(t)` beginnt bei null und integriert `s'(t)` numerisch mit der Simpson-Regel
zwischen den Plot-Abtastpunkten, kumuliert über alle Segmente.
Dieses Diagramm-`s` kann vom Bahnparameter `s` des Rechenkerns abweichen,
wenn dessen Parametrisierung nur näherungsweise der Bogenlänge entspricht.
Die Ableitungen werden analytisch aus den Polynomen bestimmt; bei null
Geschwindigkeit wird die möglicherweise undefinierte zweite Streckenableitung
als Lücke dargestellt. Segmentgrenzen werden getrennt dargestellt, ohne
zusätzliche Strecke für Positionssprünge oder Impulse für Geschwindigkeitssprünge.

Die Rechnung betrachtet glatte Abschnitte innerhalb der Segmente einschliesslich
ihrer Randwerte. Sie prüft nicht, ob Position, Tangente und Ableitungen zwischen
benachbarten Segmenten zusammenpassen. Physische Sprünge an Segmentübergängen
werden durch die Zeitparametrisierung oder die Winkelzweigwahl nicht beseitigt.

## 3. Koordinaten und Zeiten

| Zeichen / Feld | Bedeutung |
|---|---|
| `s` | Kumulierte Streckenkoordinate ab Beginn der extrahierten Schweissbahn. |
| `sb_i` | Startstrecke des Segments `i`. |
| `u = s - sb_i` | Lokale Streckenkoordinate innerhalb des Segments. |
| `ell` | Segmentlänge: nächster Startwert minus eigener Startwert; beim letzten Segment bis zur Gesamtlänge. |
| `z = u / ell` | Normierte Segmentkoordinate von 0 bis 1. |
| `t` | Zeit ab Schweissbeginn. |
| `tb_i` | Startzeit des Segments. |
| `tau = t - tb_i` | Lokale Zeit seit Segmentbeginn. |
| `L`, `T` | Gesamtlänge und Gesamtzeit der Schweissbahn. |

Die Eingabepolynome verwenden lokale Koordinaten:

```text
x_i(u) = a_x + b_x*u + c_x*u^2 + d_x*u^3
y_i(u) = a_y + b_y*u + c_y*u^2 + d_y*u^3
```

`Polynomial.coefficients[0]` ist der konstante Term; die weiteren Einträge
gehören zu den aufsteigenden Potenzen.

## 4. Extraktion des Schweissbereichs

`extract_weld_path(source, result, offset)` sucht bestehende Segmentgrenzen bei
`offset` und `source.total_length - offset`. Der Standardoffset beträgt 0,15 m
an jedem Ende. Es werden nicht grundsätzlich genau das erste und letzte Segment
entfernt; ein Randbereich kann mehrere Segmente enthalten.

Die Grenzsuche akzeptiert eine absolute Abweichung bis `1e-9 m`. Damit scheitert
der Vergleich nicht allein an kleinen Gleitkommaabweichungen, etwa durch die
Subtraktion des Offsets von der Gesamtlänge. Die Toleranz betrifft die Suche,
nicht eine zusätzliche geometrische Korrektur.

Zwischen den gefundenen Grenzen werden die Segmente in `result` kopiert:

```text
origin = gefundene Startgrenze
neues sb_i = ursprüngliches sb_i - origin
neues L = gefundene Endgrenze - origin
```

Die lokalen x-/y-Koeffizienten bleiben gleich. Der Code schneidet keine Segmente
in der Mitte. Fehlende oder falsch angeordnete Grenzen führen zu einem Fehler.
Eingabe und Ausgabe müssen unterschiedliche Datensätze sein.

## 5. Gemeinsame Polynomoperationen

`Polynomial` enthält Daten, keine überladenen Rechenoperatoren. Die Funktionen
schreiben in vorbereitete Ausgabepolynome.

| Funktion | Berechnung / Zweck |
|---|---|
| `clear_polynomial` | Setzt alle Koeffizienten auf null und den Grad auf 0. |
| `trim_polynomial` | Reduziert den Grad, solange der höchste Koeffizient exakt null ist. Verkleinert kein Array. |
| `copy_polynomial` | Kopiert alle Koeffizienten und den Grad. |
| `polynomial_value` | Wertet mit dem Horner-Schema aus. |
| `derivative_polynomial` | Bildet die Ableitung der angegebenen Ordnung. |
| `combine_polynomials` | Bildet `first + second_factor * second`, also auch Differenzen. |
| `multiply_polynomials` | Multipliziert zwei Polynome durch Summieren der Koeffizientenprodukte bei Index `i+j`. |
| `scale_polynomial` | Bildet `factor * p(u)`. |
| `scale_argument` | Bildet `p(factor*u)`, multipliziert also Koeffizient `i` mit `factor^i`. |
| `polynomial_roots` | Sucht numerische reelle Nullstellen im angegebenen Intervall. |
| `polynomial_min_max` | Bestimmt Rand- und stationäre Werte im normierten Intervall `[0,1]`. |

Horner wertet beispielsweise `a+b*u+c*u^2+d*u^3` als
`((d*u+c)*u+b)*u+a` aus.

Ableitung, Kombination und Multiplikation verlangen getrennte Eingabe- und
Ausgabepolynome: Das Löschen der Ausgabe würde sonst die noch benötigte Eingabe
zerstören. Kopieren und die beiden Skalierungen erlauben denselben Datensatz
als Quelle und Ziel. Koeffizienten oberhalb des belegten Grades bleiben bei
Verwendung dieser Funktionen null.

## 6. Normierung und Nullstellensuche

Für jedes Segment gilt:

```text
u = ell*z
0 <= z <= 1
p(ell*z) = a + b*ell*z + c*ell^2*z^2 + d*ell^3*z^3
```

Die Koeffizienten werden mit umgerechnet. Nullstellen innerhalb des Segments
gehen durch diese Koordinatenumrechnung nicht verloren. Nullstellen ausserhalb
des Segments werden nicht benötigt. `polynomial_roots` führt diese
Koordinatenumrechnung nicht selbst durch; die Aufrufer verwenden
`scale_argument`.

Die Nullstellensuche arbeitet rekursiv:

1. Eingabe in den eigenen `RootFrame` kopieren und exakte führende Nullen entfernen.
2. Bei konstanten Polynomen keine isolierten Nullstellen zurückgeben. Dies gilt
   im Code auch für das Nullpolynom, obwohl es mathematisch überall null ist.
3. Koeffizienten durch ihren grössten Betrag teilen. Diese Werteskalierung
   verändert die Nullstellen nicht und ist von der Koordinatennormierung zu unterscheiden.
4. Ein lineares Polynom direkt mit `-c[0]/c[1]` lösen.
5. Bei höherem Grad rekursiv die Nullstellen der Ableitung bestimmen.
6. Diese Stellen und die Intervallenden bilden Teilintervalle. Zwischen
   aufeinanderfolgenden Ableitungsnullstellen ist das Polynom monoton.
7. Teilungspunkte mit hinreichend kleinem Funktionswert als Nullstellenkandidaten
   übernehmen. Dadurch werden auch berührende Nullstellen ohne Vorzeichenwechsel erfasst.
8. Bei Vorzeichenwechsel im Inneren mit höchstens 60 Bisektionsschritten die
   Nullstelle eingrenzen. Bereits als Nullstelle akzeptierte Endpunkte werden
   nicht erneut über einen benachbarten Vorzeichenwechsel gesucht.
9. Kandidaten sortiert in das feste Ergebnisarray einfügen und nahezu gleiche
   Kandidaten zusammenfassen.

`add_root` verwendet `1e-14` als Abstandstoleranz. Beim linearen Fall werden
Werte bis `1e-14` ausserhalb der Intervallgrenze auf die Grenze gesetzt.
Die Funktionswerttoleranz nach der Koeffizientenskalierung lautet:

```text
tolerance = 64 * math.ulp(1.0) * Summe(abs(c_i))
```

Dies ist ein numerisches Verfahren, kein symbolischer oder zertifizierter
Nullstellenlöser. Sehr nahe oder schlecht konditionierte Nullstellen können
innerhalb der Toleranzen zusammenfallen. Im Optimierer wird die Suche auf
`[0,1]` eingesetzt; die Funktionssignatur erlaubt auch andere endliche Grenzen.

## 7. Extrema der Achsableitungen

Bei konstanter Geschwindigkeit gilt innerhalb eines Segments:

```text
dx/dt   = x'(u)*V
dy/dt   = y'(u)*V
d2x/dt2 = x''(u)*V^2
d2y/dt2 = y''(u)*V^2
```

`apply_axis_limit` bildet zuerst die erste oder zweite Ableitung nach `u` und
normiert erst danach deren Argument auf `z`. Diese Reihenfolge ist wichtig:
Gesucht ist `x'(ell*z)`, nicht die Ableitung von `x(ell*z)` nach `z`, die noch
einen zusätzlichen Faktor `ell` hätte.

`polynomial_min_max` wertet das übergebene Polynom bei 0, 1 und an den Nullstellen
seiner Ableitung aus. Bei kubischen Bahnpolynomen sind erste Ableitungen
quadratisch und zweite Ableitungen linear. Die gemeinsame Extremwertfunktion
deckt beide Fälle ab.

## 8. Winkelableitungen und ihre Extrema

Die Bahnrichtung ist:

```text
alpha(u) = atan2(y'(u), x'(u))
```

`prepare_tangent` bildet die normierten Tangentenpolynome:

```text
X(z) = x'(ell*z) / scale
Y(z) = y'(ell*z) / scale
```

`scale` ist der grösste absolute Koeffizient aus beiden Tangentenpolynomen.
Beide Komponenten werden durch denselben positiven Wert geteilt. Richtung und
Winkelableitungen bleiben dadurch unverändert; die Zahlen werden gemeinsam
skaliert. Sind alle Koeffizienten null, ist die Richtung undefiniert.

In den folgenden Formeln bedeuten Striche Ableitungen nach `z`:

```text
Q = X^2 + Y^2
N = X*Y' - Y*X'
R = N'*Q - N*Q'
H = R'*Q - 2*R*Q'

d(alpha)/dz   = N/Q
d2(alpha)/dz2 = R/Q^2
d3(alpha)/dz3 = H/Q^3
```

Daraus folgen die räumlichen Ableitungen:

```text
alpha'(u)  = (N/Q) / ell
alpha''(u) = (R/Q^2) / ell^2
```

`get_alpha_min_max` verwendet folgende Kandidaten:

| Gesuchte Grösse | Auswertungsstellen |
|---|---|
| Kleinster Tangentenbetrag / Prüfung auf Singularität | 0, 1 und Nullstellen von `Q'`. |
| Minimum und Maximum von `alpha'(u)` | 0, 1 und Nullstellen von `R`. |
| Minimum und Maximum von `alpha''(u)` | 0, 1 und Nullstellen von `H`. |

`angle_derivatives` berechnet die Winkelableitungen an einer konkreten Stelle
über ausgewertete Tangenten und deren Ableitungen. Bei `Q <= 1e-24` nach der
gemeinsamen Skalierung wird die Tangente als null oder numerisch singulär abgelehnt.

Der Nenner wird nicht mit 1 gleichgesetzt. Die Winkelberechnung funktioniert
somit auch für nur näherungsweise bogenlängenparametrisierte Polynome.
Die Extremwertsuche verwendet keine feste Abtastung der Bahn. Die Abtastung
in `path_diagrams.py` dient ausschliesslich der Darstellung.

## 9. Aus Grenzwerten werden Geschwindigkeitsintervalle

Die globalen Grenzwerte werden direkt verwendet. Winkelgrenzen werden bereits
bei ihrer Definition mit `math.radians` in rad/s beziehungsweise rad/s² umgerechnet.

```text
VX_MIN <= x'(u)*V       <= VX_MAX
VY_MIN <= y'(u)*V       <= VY_MAX
AX_MIN <= x''(u)*V^2    <= AX_MAX
AY_MIN <= y''(u)*V^2    <= AY_MAX
ALPHA_V_MIN <= alpha'(u)*V    <= ALPHA_V_MAX
ALPHA_A_MIN <= alpha''(u)*V^2 <= ALPHA_A_MAX
0 <= V <= 12/60 m/s
```

Für jeden Extremwert `d` löst `velocity_limit_from_derivative` die Ungleichung
`lower <= d*V <= upper` mit `V >= 0`:

| Fall | Zulässiger Bereich vor Schnitt mit `V >= 0` |
|---|---|
| `d > 0` | `[lower/d, upper/d]` |
| `d < 0` | `[upper/d, lower/d]` |
| `d = 0` | Keine Einschränkung, wenn 0 zwischen den Grenzen liegt; sonst ungültig. |

Für ein festes nichtnegatives `V` reichen Minimum und Maximum der Ableitung aus.
Die Grenzen müssen nicht symmetrisch sein. Exakt null wird bewusst von sehr
kleinen, aber möglicherweise begrenzenden Ableitungen unterschieden.

Für Beschleunigungen wird dieselbe Rechnung zunächst mit `w = V²` durchgeführt.
`acceleration_limit_from_second_derivative` zieht danach die Quadratwurzel aus
den nichtnegativen Intervallgrenzen.

`intersect_intervals` verändert das erste Intervall direkt:
Die untere Grenze wird maximiert, die endliche obere Grenze minimiert.
Bei `lower > upper` ist der Schnitt ungültig. Leere Intervalle werden nicht
durch eine Toleranz verbreitert.

Zusätzlich gilt eine globale Bahngeschwindigkeitsgrenze
\(V \le 12\,\mathrm{m/min} = 0.2\,\mathrm{m/s}\).

`calculate_segment_limit` schneidet die sechs Bedingungen eines Segments.
`calculate_optimized_path` schneidet danach alle Segmentintervalle und die
globale Bahngeschwindigkeitsgrenze. Die globale obere Grenze wird als
`result.velocity` gewählt.

Ein leerer Schnitt oder eine obere Grenze kleiner/gleich null bedeutet, dass
keine positive gemeinsame Geschwindigkeit existiert. Ein nach oben unbegrenzter
Schnitt bedeutet dagegen, dass kein endliches Maximum festgelegt ist; positive
Geschwindigkeiten können durchaus zulässig sein. Auch diesen Fall lehnt der
Optimierer ab, weil er ein endliches Maximum liefern soll.

## 10. Zeitpolynome und kontinuierlicher Winkel

Nach Bestimmung der globalen Geschwindigkeit:

```text
tb_i = sb_i / V
T = L / V
duration_i = ell_i / V
u = V*tau
```

`scale_argument` erzeugt die Zeitpolynome:

```text
A = a
B = b*V
C = c*V^2
D = d*V^3
x_i(tau) = A_x + B_x*tau + C_x*tau^2 + D_x*tau^3
```

`prepare_angle` speichert im `TangentAngle`-Datensatz die zeitlichen
Ableitungspolynome, die Segmentdauer und Winkelzweige. Die inneren Nullstellen
der y-Tangente teilen das normierte Zeitintervall. Für die Teilintervalle werden
Referenzwinkel gespeichert und am vorherigen Winkel ausgerichtet.

```text
near_angle(angle, reference)
    = angle + 2*pi*round((reference-angle)/(2*pi))
```

`angle_value(angle, time)` erwartet lokale Segmentzeit, bestimmt den passenden
Referenzwinkel und wertet `atan2(dy/dtau, dx/dtau)` aus. Anschliessend wird ein
Vielfaches von 2*pi ergänzt. So wird beispielsweise aus dem Darstellungswechsel
`179° -> -179°` der Verlauf `179° -> 181°`.

Der Endwinkel des vorherigen Segments wird als Bezug für das nächste verwendet.
Das entfernt nur Sprünge durch die Winkelrepräsentation, keine echten Knicke.
Alpha ist im Allgemeinen kein Polynom; deshalb bleibt `TangentAngle` ein eigener
Datensatz. Der Winkel wird direkt aus der angenäherten Bahn bestimmt, nicht aus
einer genaueren externen Geometrie.

Bereits während der Ergebnisberechnung werden `alpha_start_rad` und
`alpha_start_deg` gespeichert. Sie gehören zu `tau = 0`, also zur ausgegebenen
Startzeit `tb`.

## 11. Datenstrukturen und Gründe für ihre Aufteilung

| Datensatz | Inhalt und Entscheidung |
|---|---|
| `Polynomial` | Festes Koeffizientenarray plus Grad. Eine Darstellung für Bahn, Tangente und alle Hilfspolynome verhindert parallele Rechenwege. |
| `Interval` | `lower`, `upper`, `valid`, `unbounded`. Leere und unbegrenzte Mengen brauchen weder `None` noch eine künstlich grosse Ersatzgeschwindigkeit. |
| `Extrema` | `minimum`, `maximum`. Explizites Ergebnis statt Tupel und Entpackung. |
| `TangentAngle` | Zwei Ableitungspolynome, Dauer, feste Arrays `ends`/`anchors` und `count`. Speichert die spätere Winkelauswertung. |
| `Segment` | Strecke, Zeit, x/y, Winkel und lokales Geschwindigkeitsintervall. Derselbe Typ wird für Eingabe und Ergebnis verwendet. |
| `PathData` | Festes Segmentarray, `count`, Gesamtlänge/-zeit, Geschwindigkeit und globales Intervall. |
| `RootFrame` | Eigenes Polynom, Ableitung, Teilungspunkte und Nullstellen je Rekursionstiefe. |
| `Workspace` | Wiederverwendbare Hilfspolynome, Extrema, Kandidatenintervall, Winkelgrenzen und RootFrames. |
| `Optimizer` | Besitzt Eingabe, Schweissbahn, Ergebnis und Workspace; legt sie einmal beim Start an. |

Bei `Interval.valid == False` dürfen seine Grenzen nicht als Lösung verwendet
werden. Bei `unbounded == True` ist `upper` kein gültiger endlicher Grenzwert;
der Initialwert 0 bedeutet dann nicht, dass nur Stillstand möglich ist.

Drei getrennte Bahnspeicher erhalten die Eingabe und verhindern, dass die
Ergebnisberechnung noch benötigte Quelldaten überschreibt. Der gemeinsame
Segmenttyp vereinfacht die Schnittstellen, reserviert aber auch in der Eingabe
Winkel- und Zeitfelder, die dort nicht gebraucht werden. Das ist eine bewusste
Einfachheits-/Speicherabwägung der aktuellen Implementierung.

## 12. Feste Speichergrenzen und Lebensdauer

| Konstante / Bereich | Aktuelle Kapazität |
|---|---:|
| `MAX_SEGMENTS` | 4096 pro Bahn |
| Drei `PathData`-Instanzen | Insgesamt 12288 vorinitialisierte Segmentdatensätze |
| `MAX_POLYNOMIAL_DEGREE` | 10 |
| `MAX_COEFFICIENTS` | 11 pro Polynom |
| `MAX_ROOTS` | 22 pro RootFrame |
| `RootFrame.points` | 24 Einträge |
| `MAX_BRANCHES` | 23 Endwerte und 23 Referenzwinkel pro TangentAngle |
| `Workspace.boundaries` | 24 Einträge |
| `Workspace.frames` | 11 Rekursionsframes |

4096 ist eine konfigurierbare Speichergrenze, kein mathematisch hergeleiteter
Bedarf. Auf dem Zielgerät muss sie zur maximalen Eingabe und zum Speicherbudget
passen. Die Arrays werden vollständig beim Initialisieren angelegt; `count`
beziehungsweise `degree` begrenzen den tatsächlich verwendeten Bereich.

Kubische x-/y-Polynome ergeben quadratische Tangenten. Ohne Ausnutzung
algebraischer Kürzungen ergeben sich folgende Gradobergrenzen:

```text
X, Y: 2
N:    3
Q:    4
R:    6
H:    9
```

In exakter Rechnung hebt sich der höchste Term von `N` auf, sodass manche
Folgegrade kleiner sind. Die Speicherplanung verlässt sich nicht darauf.
Grad 10 bietet für die aktuellen Zwischenprodukte Reserve. Er bedeutet nicht,
dass beliebige Bahnpolynome bis Grad 10 durch den gesamten Optimierer passen:
Deren Produkte würden grössere Arbeitsbereiche benötigen.

Ein nicht identisch verschwindendes Polynom vom Grad 10 hat höchstens zehn
verschiedene reelle Nullstellen. 22 Einträge bieten zusätzliche Reserve für die
numerische Kandidatenbehandlung. Sie sind keine Garantie für jede denkbare
schlecht konditionierte Eingabe. Ein voller Nullstellenbereich wird mit einem
Fehler gemeldet; es wird nichts stillschweigend abgeschnitten.

Jede Rekursionstiefe hat einen eigenen Frame, weil der Elternaufruf seine Daten
noch braucht, während die Ableitung bearbeitet wird. Die Rekursion bleibt also
erhalten, ohne bei jedem Aufruf neue Polynom- oder Listenobjekte anzulegen.
Der abnehmende Polynomgrad begrenzt die Tiefe.

Ergebnisse einer Nullstellensuche liegen in `work.frames[depth]` und werden
beim nächsten Aufruf auf derselben Tiefe überschrieben. Aufrufer verarbeiten
sie vorher oder kopieren benötigte Werte in einen anderen vorhandenen Bereich.
Dasselbe Prinzip gilt für `work.a` bis `work.d`, `work.extrema` und
`work.candidate`: Es sind vorübergehende Ergebnisse, keine dauerhafte Historie.
Ein Workspace ist für eine laufende Berechnung vorgesehen; gleichzeitig
laufende Optimierungen benötigen getrennte Instanzen.

Die Rechenfunktionen vergrössern keine Arrays und erzeugen keine neuen
Polynom-/Segmentdatensätze. Python selbst ist trotzdem keine allokationsfreie
SPS-Laufzeit: Zahlenobjekte, Schleifen und Funktionsaufrufe werden weiterhin von
Python verwaltet. Für SIMOTION sind feste Datensätze/Arrays und ausreichender
Aufrufstack die entsprechende Umsetzung. Die aktuellen Python-Fehler werden
mit `ValueError` gemeldet; Fehlercodes sind noch nicht implementiert.

## 13. Ablauf und Excel-Ergebnis

`main()` führt die Schritte in dieser Reihenfolge aus:

```text
Optimizer()                         -> Speicher initialisieren
load_path(...)                      -> input_path befüllen
extract_weld_path(...)              -> weld_path befüllen
calculate_optimized_path(...)       -> result befüllen
export_optimized_path(...)          -> gespeicherte Ergebnisse schreiben
show_diagrams(...)                  -> Ergebnisfunktionen darstellen
```

`load_path` liest die vier Koeffizienten je Achse. Die abschliessende Excel-Zeile
mit der Gesamtlänge wird nicht als Segment gespeichert. Die Berechnung erzeugt
im ersten Durchlauf die Segmentintervalle und das globale Intervall. Erst danach
werden im zweiten Durchlauf die Zeitpolynome und Winkelinformationen erstellt.

Der Export in `main.py` rechnet keine Winkel oder Geschwindigkeiten neu aus
und schreibt keine Excel-Formeln:

| Spalten | Segmentzeile | Letzte Zeile |
|---|---|---|
| A | `tb` | Gesamtzeit `T` |
| B–E | Vier x-Zeitkoeffizienten | Leer |
| F–I | Vier y-Zeitkoeffizienten | Leer |
| J–K | Gespeicherter Startwinkel in rad und Grad | Leer |
| L | Lokale zulässige Geschwindigkeitsobergrenze | Globale verwendete Geschwindigkeit `V` |

Eine unbegrenzte lokale Obergrenze wird als `unbounded` ausgegeben.
Die lokale Obergrenze ist nicht die tatsächlich verwendete Geschwindigkeit
in diesem Segment: Alle Zeitpolynome verwenden dasselbe globale `V`.
Eine zusätzliche veränderbare Spalte `t` ist nicht nötig, weil jede exportierte
Winkelzahl bereits dem Segmentbeginn `tb` zugeordnet ist.

## 14. Analytische Herleitung des Gesamtverfahrens

Dieser Abschnitt beschreibt die Mathematik unabhängig von Datensätzen,
Programmiersprache und einzelnen Funktionsaufrufen. Ableitungen und Produkte
sind hier mathematische Operationen, die jeweils ausdrücklich hergeleitet werden.

### 14.1 Der Algorithmus in Prosa

Ausgangspunkt ist eine bereits festgelegte Bahn aus aufeinanderfolgenden
Polynomsegmenten. Zunächst wird der eigentliche Schweissbereich ausgewählt.
Die Randbereiche werden entfernt und der Streckennullpunkt an den Beginn der
Schweissbahn gelegt. Weil die Schnittstellen auf vorhandenen Segmentgrenzen
liegen, müssen die lokalen Bahnpolynome dabei nicht verändert werden.

Anschliessend wird untersucht, welche konstante Geschwindigkeit auf jedem
Segment zulässig ist. Dafür werden die räumlichen Ableitungen der beiden
Koordinaten und des Tangentenwinkels benötigt. Ihre kleinsten und grössten
Werte bestimmen, wie stark sich eine gewählte Bahngeschwindigkeit auf die
Achsbewegung und die Drehbewegung auswirkt. Die geometrischen Ableitungen
werden zunächst unabhängig von der noch unbekannten Geschwindigkeit berechnet.

Die Extremwerte werden an den Segmentenden und an inneren stationären Stellen
gesucht. Für die Koordinaten entstehen gewöhnliche Polynomgleichungen. Bei den
Winkelableitungen entstehen Quotienten aus Polynomen. Solange die Tangente
nicht verschwindet, sind deren Nenner positiv; deshalb lassen sich die
stationären Stellen über die Nullstellen der jeweiligen Zähler bestimmen.
Vorher wird geprüft, ob die Tangente auf dem gesamten Segment ausreichend
von null verschieden ist, damit ihre Richtung überhaupt definiert ist.

Die dafür benötigten Polynomnullstellen werden durch die Ableitungen eingegrenzt.
Die Nullstellen der Ableitung unterteilen ein Polynom in monotone Abschnitte.
Ein Vorzeichenwechsel innerhalb eines solchen Abschnitts kennzeichnet eine
Nullstelle, die durch wiederholte Halbierung eingegrenzt wird. Zusätzlich werden
die Teilungspunkte selbst untersucht, um Nullstellen zu erfassen, an denen das
Polynom die Nulllinie nur berührt. Die Suche wird auf die Ableitung rekursiv
angewendet, bis eine lineare Gleichung direkt gelöst werden kann.

Aus jedem Paar von Ableitungsextrema und den zugehörigen Maschinenlimits folgt
ein zulässiges Geschwindigkeitsintervall. Die Intervalle aller Bedingungen eines
Segments werden geschnitten. Danach werden die zulässigen Bereiche sämtlicher
Segmente geschnitten, weil dieselbe konstante Geschwindigkeit überall gelten
soll. Ist dieser gemeinsame Bereich nicht leer und besitzt er eine positive,
endliche obere Grenze, wird diese als optimale Geschwindigkeit gewählt.

Erst danach wird die geometrische Bahn in eine zeitabhängige Bahn umgewandelt.
Die Segmentstartzeiten ergeben sich aus Strecke durch Geschwindigkeit. In die
geometrischen Polynome wird die während der lokalen Segmentzeit zurückgelegte
Strecke eingesetzt. Der Tangentenwinkel wird aus den zeitlichen Ableitungen
bestimmt und mit einer passenden Anzahl voller Umdrehungen ergänzt, damit die
Darstellung beim Überschreiten von 180 Grad nicht künstlich springt. Das
Ergebnis beschreibt dieselbe Geometrie mit einer gemeinsamen Zeitparametrisierung.

### 14.2 Geometrisches Modell und Optimierungsvariable

Für Segment \(i\) sei \(s_i\) seine kumulierte Startstrecke und
\(\ell_i>0\) seine Länge. Mit der lokalen Koordinate

\[
u=s-s_i,\qquad 0\leq u\leq\ell_i
\]

lautet die Bahn

\[
\mathbf r_i(u)=
\begin{pmatrix}x_i(u)\\y_i(u)\end{pmatrix},
\qquad
x_i(u)=a_{x,i}+b_{x,i}u+c_{x,i}u^2+d_{x,i}u^3,
\]

\[
y_i(u)=a_{y,i}+b_{y,i}u+c_{y,i}u^2+d_{y,i}u^3.
\]

Gesucht wird ein einzelner Skalar \(V\), der

\[
\max V\qquad\text{unter}\qquad V>0
\]

und sämtliche Bewegungsgrenzen erfüllt. Da die Gesamtlänge \(L\) feststeht,
ist dies gleichbedeutend mit der Minimierung von \(T=L/V\).
Diese Aussage gilt innerhalb der vorgegebenen Klasse konstanter Geschwindigkeiten;
ein variables Geschwindigkeitsprofil könnte eine andere Gesamtzeit erreichen.

Im Folgenden bezeichnen Striche zunächst Ableitungen nach \(u\). Weil
\(u=s-s_i\), stimmen diese innerhalb eines Segments mit Ableitungen nach \(s\)
überein. Ist \(s\) exakt die Bogenlänge, gilt \(\|\mathbf r_i'(u)\|=1\).
Andernfalls ist \(V\) die Geschwindigkeit des Parameters und die tatsächliche
Betragsgeschwindigkeit beträgt \(V\|\mathbf r_i'(u)\|\).

### 14.3 Herleitung der zeitlichen Ableitungen

Aus der konstanten Parametergeschwindigkeit folgt

\[
\frac{ds}{dt}=V,\qquad s(0)=0
\quad\Longrightarrow\quad s(t)=Vt.
\]

Damit ist \(du/dt=V\) und \(d^2u/dt^2=0\). Die Kettenregel liefert

\[
\dot x=x'(u)V,
\qquad
\ddot x=x''(u)V^2+x'(u)\frac{dV}{dt}=x''(u)V^2.
\]

Entsprechend gilt

\[
\dot y=y'(u)V,\qquad \ddot y=y''(u)V^2.
\]

Für die kubischen Polynome erhält man durch gewöhnliches Ableiten

\[
x'(u)=b_x+2c_xu+3d_xu^2,
\qquad x''(u)=2c_x+6d_xu,
\]

und dieselben Formen für \(y\). Die erste Ableitung ist also quadratisch,
die zweite linear. Der Zusammenhang mit \(V\) ist bei Geschwindigkeiten
linear und bei Beschleunigungen quadratisch. Genau deshalb werden später
Geschwindigkeits- und Beschleunigungsgrenzen unterschiedlich umgerechnet.

### 14.4 Herleitung der Winkelableitungen

Setze für die Tangentenkomponenten

\[
f(u)=x'(u),\qquad g(u)=y'(u),
\qquad Q(u)=f(u)^2+g(u)^2>0.
\]

Die Tangente lässt sich lokal als

\[
f=\rho\cos\alpha,\qquad g=\rho\sin\alpha,
\qquad \rho=\sqrt Q
\]

darstellen. Ableiten ergibt

\[
f'=\rho'\cos\alpha-\rho\sin\alpha\,\alpha',
\qquad
g'=\rho'\sin\alpha+\rho\cos\alpha\,\alpha'.
\]

Bildet man \(fg'-gf'\), heben sich die Terme mit \(\rho'\) auf:

\[
fg'-gf'
=\rho^2(\cos^2\alpha+\sin^2\alpha)\alpha'
=Q\alpha'.
\]

Mit

\[
N=fg'-gf'
\]

folgt daher

\[
\boxed{\alpha'=\frac NQ
=\frac{x'y''-y'x''}{x'^2+y'^2}}.
\]

Die bekannte vereinfachte Form \(\alpha'=x'y''-y'x''\) gilt nur, wenn
\(Q=1\) ist, also eine exakte Bogenlängenparametrisierung vorliegt.
Die Quotientenform benötigt diese Annahme nicht.

Für die zweite Winkelableitung wird die Quotientenregel angewendet:

\[
\alpha''=\left(\frac NQ\right)'
=\frac{N'Q-NQ'}{Q^2}.
\]

Dabei ist durch die Produktregel

\[
N'=f'g'+fg''-g'f'-gf''=fg''-gf'',
\qquad Q'=2(ff'+gg').
\]

Definiert man

\[
R=N'Q-NQ',
\]

so erhält man die kompakte Darstellung

\[
\boxed{\alpha''=\frac R{Q^2}}.
\]

Für die Suche nach Extremstellen von \(\alpha''\) braucht man nochmals
eine Ableitung. Mit Produkt- beziehungsweise Quotientenregel ergibt sich

\[
\alpha'''=(RQ^{-2})'
=R'Q^{-2}-2RQ^{-3}Q'
=\frac{R'Q-2RQ'}{Q^3}.
\]

Daher wird

\[
\boxed{H=R'Q-2RQ',\qquad \alpha'''=\frac H{Q^3}}
\]

definiert. Der Faktor 2 entsteht durch das Ableiten von \(Q^{-2}\).
Die Striche in dieser Formel sind echte Ableitungen: Zuerst werden \(R'\)
und \(Q'\) gebildet, danach die Produkte und zuletzt deren Differenz.

Da auch der Winkel eine Funktion der Streckenkoordinate ist, folgt zeitlich
wiederum aus der Kettenregel

\[
\dot\alpha=\alpha'(u)V,
\qquad \ddot\alpha=\alpha''(u)V^2.
\]

### 14.5 Warum Nullstellen die benötigten Extremwerte liefern

Eine stetig differenzierbare Funktion auf einem abgeschlossenen Intervall
nimmt ihre grössten und kleinsten Werte an den Endpunkten oder an inneren
Stellen mit verschwindender Ableitung an. Für ein Polynom \(p\) genügt daher
die Kandidatenmenge

\[
\mathcal C_p=\{0,\ell\}\cup
\{u\in(0,\ell):p'(u)=0\}.
\]

Bei \(p=x'\) werden also die Nullstellen von \(x''\) gesucht. Ist
\(d_x\neq0\), lautet der einzige mögliche innere Kandidat

\[
u_*=-\frac{c_x}{3d_x},
\]

sofern er im Segment liegt. Bei \(p=x''\) reicht wegen seiner Linearität
die Auswertung an den Endpunkten. Das gilt entsprechend für \(y\).

Für die Winkelableitungen darf man wegen \(Q>0\) ihre Nenner bei der
Nullstellensuche ausser Betracht lassen:

\[
\alpha''=0\iff R=0,
\qquad
\alpha'''=0\iff H=0.
\]

Somit werden die Extrema von \(\alpha'\) an den Endpunkten und den inneren
Nullstellen von \(R\) gesucht. Die Extrema von \(\alpha''\) liegen unter
den Endpunkten und den inneren Nullstellen von \(H\).

Die Voraussetzung \(Q>0\) muss separat geprüft werden. Da \(Q\) selbst
ein Polynom ist, liegen auch seine Minima unter den Endpunkten und den
Nullstellen von \(Q'\). Verschwindet \(Q\), ist die Tangente null und der
Winkel nicht definiert. Numerisch wird bereits ein ausreichend kleiner
Tangentenbetrag als singulär behandelt.

### 14.6 Normierte Koordinate und gemeinsame Tangentenskalierung

Mit \(z=u/\ell\) wird jedes Segment auf \([0,1]\) abgebildet. Für
\(\widetilde p(z)=p(\ell z)\) ist diese Abbildung bei \(\ell>0\)
umkehrbar. Eine Nullstelle \(u_*\) im Segment entspricht eindeutig der
Nullstelle \(z_*=u_*/\ell\). Es gehen durch die Normierung keine inneren
Lösungen verloren.

Die Ableitungsoperatoren hängen wie folgt zusammen:

\[
\frac d{du}=\frac1\ell\frac d{dz},
\qquad
\frac{d^2}{du^2}=\frac1{\ell^2}\frac{d^2}{dz^2}.
\]

Man kann deshalb die Herleitung aus Abschnitt 14.4 ebenso für
\(F(z)=f(\ell z)\) und \(G(z)=g(\ell z)\) durchführen. Dann bedeuten
alle Striche in \(N,Q,R,H\) Ableitungen nach \(z\), und abschliessend gilt

\[
\alpha_u=\frac1\ell\frac NQ,
\qquad
\alpha_{uu}=\frac1{\ell^2}\frac R{Q^2}.
\]

Werden zusätzlich beide Tangentenkomponenten durch denselben positiven
konstanten Faktor \(k\) geteilt, verändert sich der Winkel nicht. Dabei
skalieren \(N\) und \(Q\) jeweils mit \(1/k^2\), und \(R\) mit
\(1/k^4\). In \(N/Q\) und \(R/Q^2\) kürzen sich diese Faktoren heraus.
Die gemeinsame Skalierung kann somit die Zahlenbereiche anpassen, ohne die
mathematischen Winkelableitungen zu verändern.

### 14.7 Herleitung der zulässigen Geschwindigkeitsbereiche

Sei \(d(u)\) eine räumliche Ableitung mit den bekannten Extremwerten
\(d_{\min}\) und \(d_{\max}\). Eine Geschwindigkeitsbedingung lautet

\[
b_{\min}\leq d(u)V\leq b_{\max}
\quad\text{für alle }u.
\]

Für festes \(V\geq0\) ist die Abbildung \(d\mapsto dV\) monoton.
Daher genügt es, die Bedingung für beide Extremwerte zu erfüllen. Für einen
solchen Extremwert \(d\) ergibt sich durch Division

\[
I(d)=
\begin{cases}
[b_{\min}/d,\ b_{\max}/d],&d>0,\\
[b_{\max}/d,\ b_{\min}/d],&d<0,\\
\mathbb R,&d=0\ \text{und}\ b_{\min}\leq0\leq b_{\max},\\
\varnothing,&d=0\ \text{und}\ 0\notin[b_{\min},b_{\max}].
\end{cases}
\]

Der Richtungswechsel der Ungleichungen beim Dividieren durch eine negative
Zahl erklärt die vertauschten Grenzen für \(d<0\). Das zulässige
Geschwindigkeitsintervall dieser Bedingung ist

\[
I_V=[0,\infty)\cap I(d_{\min})\cap I(d_{\max}).
\]

Für Beschleunigungsgrenzen lautet die Ungleichung dagegen

\[
a_{\min}\leq d(u)V^2\leq a_{\max}.
\]

Mit \(w=V^2\geq0\) entsteht dieselbe lineare Intervallaufgabe wie zuvor.
Ist ihr nichtleeres Ergebnis \([w_{\min},w_{\max}]\), so folgt aufgrund
der Monotonie der Quadratwurzel

\[
I_V=[\sqrt{w_{\min}},\sqrt{w_{\max}}].
\]

Eine unbeschränkte obere Grenze bleibt dabei unbeschränkt. Die Vorgehensweise
berücksichtigt auch asymmetrische Limits und gegebenenfalls positive
Geschwindigkeitsuntergrenzen.

Pro Segment gibt es sechs solche Bedingungen: zwei Achsgeschwindigkeiten,
zwei Achsbeschleunigungen, die Winkelgeschwindigkeit und die Winkelbeschleunigung.
Bezeichne ihre Intervalle mit \(I_{i,j}\). Dann ist

\[
I_i=\bigcap_{j=1}^{6} I_{i,j},
\qquad
I_{\mathrm{gesamt}}=\left(\bigcap_i I_i\right)\cap[0,0.2].
\]

Für einen nichtleeren gemeinsamen Bereich mit endlicher oberer Grenze gilt

\[
V_{\min}=\max_{i,j} V_{\min,i,j},
\qquad
V_{\max}=\min\left(0.2,\min_{i,j} V_{\max,i,j}\right).
\]

Ist \(V_{\max}>0\) und \(V_{\min}\leq V_{\max}\), wird
\(V_{\mathrm{opt}}=V_{\max}\) gewählt. Ein leerer Bereich bedeutet
Unvereinbarkeit der Bedingungen. Ein unbeschränkter Bereich bedeutet dagegen,
dass die Bedingungen kein endliches Maximum festlegen, nicht dass keine
positive Geschwindigkeit möglich wäre.

### 14.8 Herleitung des zeitparametrisierten Ergebnisses

Das Segment beginnt, wenn \(s(t)=s_i\) erreicht wird. Deshalb ist

\[
t_{b,i}=\frac{s_i}{V_{\mathrm{opt}}},
\qquad
\Delta t_i=\frac{\ell_i}{V_{\mathrm{opt}}},
\qquad
T=\frac L{V_{\mathrm{opt}}}.
\]

Mit \(\tau=t-t_{b,i}\) folgt innerhalb des Segments

\[
u=s-s_i=V_{\mathrm{opt}}t-s_i=V_{\mathrm{opt}}\tau.
\]

Einsetzen in ein beliebiges Segmentpolynom ergibt

\[
p(u)=a+bu+cu^2+du^3
\quad\Longrightarrow\quad
p(\tau)=a+(bV_{\mathrm{opt}})\tau
 +(cV_{\mathrm{opt}}^2)\tau^2
 +(dV_{\mathrm{opt}}^3)\tau^3.
\]

Es wird also kein neues Polynom angepasst; die vorhandenen Koeffizienten werden
durch eine exakte Variablensubstitution in Zeitkoeffizienten überführt.

Für die Richtung liefern die zeitlichen Tangenten denselben Winkel, weil
\(V_{\mathrm{opt}}>0\) beide Komponenten gleich skaliert:

\[
\operatorname{atan2}(\dot y,\dot x)
=\operatorname{atan2}(Vy',Vx')
\equiv\operatorname{atan2}(y',x')\pmod{2\pi}.
\]

Der Hauptwert von \(\operatorname{atan2}\) beschreibt nur eine Umdrehung.
Für eine fortlaufende Darstellung wird ein ganzzahliges \(k\) so gewählt,
dass \(\alpha+2\pi k\) dem vorherigen Referenzwinkel möglichst nahe liegt:

\[
k=\operatorname{round}\!\left(
\frac{\alpha_{\mathrm{ref}}-\alpha}{2\pi}\right).
\]

Damit ändert sich lediglich die Darstellung derselben Richtung. Echte
geometrische Unstetigkeiten werden nicht entfernt. Die mathematische Aussage
über Beschleunigungen setzt entsprechend geeignete Segmentübergänge voraus;
das Verfahren ergänzt keine Übergangsbögen oder Beschleunigungsrampen.
