# Formalizzazione matematica (7): Hyperbolic Deep Learning

> **Fonte**: slide `10_AML_HyperbolicLearning.pdf` (*Advanced Machine Learning and Computer Vision*, Prof. Fabio Galasso, 119 slide). I riferimenti «slide N» sono i **numeri di pagina del PDF**.
>
> **Convenzione di marcatura**: tutto ciò che è presente nelle slide è riportato senza etichetta; i passaggi aggiunti per rendere completa la formalizzazione sono marcati **[Aggiunta]**, i chiarimenti e le avvertenze **[Nota]**.

## Contenuto / Scopo

| Parte | Argomento | Slide |
|---|---|---|
| 1 | Perché la geometria iperbolica: gerarchie, crescita esponenziale | 2–10 |
| 2 | Geometria iperbolica: assiomi, curvatura, modelli, gyrovector, mappe exp/log, distanza | 13–37 |
| 3 | Reti neurali iperboliche: HNN, MLR, layer lineari, attivazioni, HNN++, Poincaré ResNet | 38–48 |
| 4 | Panorama del campo: supervisionato e non supervisionato | 49–59 |
| 5 | Da Euclide al deep learning iperbolico: embedding, Riemannian SGD, raggio, entailment cones | 60–67 |
| 6 | Le interpretazioni del raggio iperbolico | 68–73 |
| 7 | Incertezza per l'anomaly detection: HypAD | 74–85 |
| 8 | Incertezza per l'SSL *self-paced*: HYSP | 86–93 |
| 9 | Prospettive aperte: HALO (segmentazione) e Hyp2Nav (navigazione) | 94–114 |
| 10 | Conclusioni, collegamenti, quando usare cosa | 115–119 |

**Scopo**: dare a ogni elemento (spazio, operazioni, layer, loss, ottimizzatore) la sua formulazione completa, e verificare i punti critici con esperimenti numerici dello script delle figure (distanze, isometrie, gradienti confrontati con le differenze finite, ecc.).

---

## 0. Convenzioni e notazione

Vettori **colonna** (come nelle note 3–6). Salvo diversa indicazione la **curvatura è $-c$ con $c=1$**.

| Simbolo | Significato | Nota di disambiguazione |
|---|---|---|
| $\mathbb D_c^n$ | **palla di Poincaré**: $\{x\in\mathbb R^n:\ c\|x\|^2<1\}$, di raggio $1/\sqrt c$ | $\mathbb D$ = disco |
| $c$ | modulo della curvatura: la varietà ha curvatura $-c$ | non è il centro $c$ di DINO (nota 6) |
| $x,y,u,v$ | punti della varietà (palla) | |
| $\tilde x$ | vettore **tangente** (spazio euclideo) da cui si parte con $\mathrm{Exp}$ | nelle slide 32–37 |
| $h,\ \tilde h,\ \hat h$ | $h$: embedding iperbolico (punto nella palla); $\tilde h=\mathrm{Exp}_0(\tilde x)$ (slide 37); $\hat h$: embedding del *target* in HYSP | **$h$ non è lo stato nascosto della nota 3** |
| $\oplus_c,\ \otimes_c$ | somma e prodotto per scalare di **Möbius** | non commutativa |
| $\mathrm{Exp}_x,\ \mathrm{Log}_x$ | mappe esponenziale/logaritmica in $x$ ($\mathrm{Exp}_0,\mathrm{Log}_0$ in $x=0$) | |
| $d_{\mathbb D}(u,v)$ | distanza di Poincaré | |
| $\lambda_x^c$ | fattore conforme $\lambda_x^c=\dfrac{2}{1-c\|x\|^2}$ | **non è il coefficiente EMA $\lambda$** della nota 6 |
| $T_x\mathbb D$ | spazio tangente in $x$ | euclideo |
| $p_k,\ a_k$ | parametri della MLR iperbolica: punto $p_k\in\mathbb D_c^n$ e vettore $a_k\in T_{p_k}\mathbb D_c^n\setminus\{0\}$ | **$p_k$ qui non è una probabilità**; le probabilità si scrivono $p(y=k\mid x)$ |
| $A,\ b$ | matrice e bias di un layer lineare iperbolico | $A$ non è la matrice di attention della nota 4 |
| $K$ | costante dei coni di entailment | |
| $\|h\|$ | **raggio iperbolico** (euclideo) dell'embedding | proxy dell'incertezza (slide 37) |
| $\mathcal L$ | loss | calligrafica come nelle note 3, 5, 6 |
| $\mathrm{sg}(\cdot)$ | stop-gradient | come nella nota 6 |

**[Nota]** Con «raggio» si intende sempre la norma euclidea $\|h\|$ del punto nella palla (la distanza dall'origine è $d_{\mathbb D}(0,h)=2\,\mathrm{artanh}\,\|h\|$, vedi §2.5).

---

## 1. Perché la geometria iperbolica (slide 2–10)

### 1.1 Dati che non stanno su griglie regolari (slide 2–4)

La storia delle architetture (slide 2) è un ciclo di reti pensate per un tipo di dato (griglie → sequenze → grafi...). Ma i dati spesso **non** sono rappresentati al meglio nello spazio euclideo (slide 3: esempi in astronomia, nuvole di punti). In particolare, le **gerarchie sono ovunque** (slide 4): semantiche gerarchiche (WordNet, tassonomie), collezioni visive gerarchiche, e anche la **stima dell'incertezza**.

### 1.2 Gerarchie e spazio euclideo: crescita lineare contro esponenziale (slide 5–6)

![crescita](./fig_exponential_growth.svg)

*Figura 1 — Circonferenza, area e numero di nodi di un albero binario.*

Una gerarchia ha **crescita esponenziale** (un albero binario ha $2^k$ nodi a profondità $k$). Nello spazio euclideo la circonferenza di un cerchio di raggio $r$ cresce **linearmente**, l'area **quadraticamente**: lo spazio è «troppo stretto» (slide 6) e gli alberi si distorcono. Nello spazio iperbolico (curvatura $-1$):

$$
\underbrace{2\pi r}_{\text{euclideo}}\quad\text{contro}\quad\underbrace{2\pi\sinh r}_{\text{iperbolico}},\qquad
\underbrace{\pi r^2}_{\text{euclideo}}\quad\text{contro}\quad\underbrace{2\pi(\cosh r-1)}_{\text{iperbolico}}.
$$

**[Aggiunta] Numeri dello script.** A $r=1,\,3,\,5$ la circonferenza euclidea vale $6.3,\ 18.8,\ 31.4$; quella iperbolica $7.4,\ 62.9,\ 466.2$ (rapporti $1.18,\ 3.34,\ 14.84$).

![albero](./fig_tree_embedding.svg)

*Figura 2 — Albero binario di profondità 6 (127 nodi) in due dimensioni.*

**[Aggiunta] Distorsione.** Si misura come $\max/\min$ del rapporto tra distanza nell'embedding e distanza nell'albero (numero di archi). Con layout radiale: **euclideo 2D = 30.0**, **Poincaré = 6.0** (con il passo radiale ottimale $s=0.7$). È un layout semplice, non quello ottimale: i risultati teorici (Sarkar, 2011, slide 20) dicono che gli alberi si inseriscono nello spazio iperbolico con distorsione **arbitrariamente piccola**.

### 1.3 Successi e stato dell'arte (slide 8–10)

Primi successi (slide 8): embedding di gerarchie, grafi e testo (Nickel & Kiela 2017; Tifrea et al. 2019), rappresentazioni molecolari. Perché non è ancora standard (slide 9): i curricula scolastici, i tool di deep learning e i calcolatori sono tutti **euclidei**. La slide 10 introduce la mappa del campo in visione (supervised / unsupervised; Mettes et al., 2023).

---

## 2. Che cos'è la geometria iperbolica (slide 13–37)

### 2.1 Dagli assiomi di Euclide all'iperbolico (slide 14–21)

Cinque assiomi (Euclide, 300 a.C.): segmento tra due punti; prolungamento; cerchio di centro e raggio qualsiasi; angoli retti uguali; **quinto postulato**: data una retta e un punto fuori da essa, passa **al più una** parallela. La geometria iperbolica (Lobachevsky, Bolyai, Gauss; slide 18) sostituisce il quinto con «**almeno due**» parallele. Linea storica (slide 14, 17, 21, 38): Euclide (300 a.C.) → invenzione (1829) → relatività (1905) → *gyrovectors* (Ungar, 1988) → HNN e ottimizzatori (2018) → HNN++ (2020).

### 2.2 Curvatura (slide 22–24)

![curvatura](./fig_curvature_models.svg)

*Figura 3 — Somma degli angoli, iperboloide e i quattro modelli.*

Fatti sulla geometria iperbolica (slide 24): per una retta $l$ e un punto $P$ ci sono **infinite** parallele per $P$; la somma degli angoli di un triangolo è **minore di $180^\circ$**; la circonferenza di un cerchio di raggio $r$ è **maggiore di $2\pi r$**.

**[Aggiunta]** I tre casi sono la stessa formula con la curvatura gaussiana $K$ (Gauss–Bonnet per un triangolo geodetico di area $A$):

$$
\alpha+\beta+\gamma=\pi+K\cdot A,\qquad K=\begin{cases}+1&\text{sfera }(>180^\circ)\\0&\text{piano }(=180^\circ)\\-1&\text{iperbolico }(<180^\circ)\end{cases}
$$

### 2.3 I quattro modelli (slide 23, 25–26)

**Iperboloide** (slide 23): da scuola, $\mathcal H:\ x^2-y^2=-1$ è una linea in $\mathbb R^2$. Con più dimensioni:

$$
\mathcal H^n:\quad x_1^2+x_2^2+\dots+x_n^2-x_{n+1}^2=-1,\qquad \mathcal H^n\subset\mathbb R^{n+1}.
$$

| Modello | Pro | Contro |
|---|---|---|
| Palla di Poincaré | conforme | numericamente instabile |
| Beltrami–Klein | le rette sono diritte | gli angoli non sono preservati |
| Semipiano di Poincaré | conforme | difficile da visualizzare |
| Iperboloide (Lorentz) | numericamente stabile | difficile da interpretare |

**[Aggiunta] Dall'iperboloide alla palla.** Si proietta da $(0,\dots,0,-1)$: $p=\dfrac{(x_1,\dots,x_n)}{1+x_{n+1}}$. Verifica numerica (script): per due punti dell'iperboloide $\mathrm{arcosh}\big(-\langle x,y\rangle_{\mathcal L}\big)=1.608419$ e la distanza di Poincaré dei punti proiettati è la **stessa** ($1.608419$): i modelli sono isometrici.

### 2.4 Perché non basta l'algebra lineare: gyrovector space (slide 27–29)

Uno spazio vettoriale ha somma $v+w$ e prodotto per scalare $a\cdot v$: **non funzionano** nello spazio iperbolico. Ungar le sostituisce con (slide 28):

$$
x\oplus_c y=\frac{\big(1+2c\langle x,y\rangle+c\|y\|^2\big)x+\big(1-c\|x\|^2\big)y}{1+2c\langle x,y\rangle+c^2\|x\|^2\|y\|^2}\qquad\text{(somma di Möbius)}
$$

$$
r\otimes_c x=\frac1{\sqrt c}\tanh\!\Big(r\tanh^{-1}\!\big(\sqrt c\,\|x\|\big)\Big)\frac{x}{\|x\|}\qquad\text{(prodotto per scalare di Möbius)}
$$

**Si perde la commutatività** (slide 29): $x\oplus_cy\neq y\oplus_cx$; «si può comunque fare molto senza».

![mobius](./fig_mobius.svg)

*Figura 4 — Somma e prodotto per scalare di Möbius.*

**[Aggiunta] Esempio numerico** ($c=1$): $a=(0.5,0)$, $b=(0,0.5)$:

$$a\oplus b=(0.588,\ 0.353),\qquad b\oplus a=(0.353,\ 0.588)\qquad(\text{somma euclidea }(0.5,0.5)).$$

Il prodotto per scalare con $\|x\|=0.5$ dà $r\otimes x$ di norma $0.137,\ 0.268,\ 0.500,\ 0.800,\ 0.929$ per $r=0.25,\ 0.5,\ 1,\ 2,\ 3$: $r$ scala la **distanza iperbolica** dall'origine (non la norma euclidea). **Verifica**: la traslazione $x\mapsto a\oplus x$ è un'**isometria**: $d(x,y)=1.368668=d(a\oplus x,\,a\oplus y)$.

### 2.5 La palla di Poincaré (slide 30–37)

![disco](./fig_poincare_disk.svg)

*Figura 5 — Geodetiche e cerchi di eguale raggio iperbolico.*

Proprietà (slide 33–35): i punti stanno in un disco di raggio $1$; le **geodetiche** (le «rette») sono i diametri e gli archi circolari **perpendicolari al bordo**; la distanza dipende **anche dai raggi iperbolici** di $u$ e $v$; il **volume cresce esponenzialmente** verso il bordo (regioni di eguale area: Escher, 1958).

**[Aggiunta] Esempio dello script.** Cerchi di *eguale raggio iperbolico* $\rho=0.55$ centrati a distanza iperbolica $0,\ 1.35,\ 2.70,\ 4.00$ dall'origine hanno **raggio euclideo** $0.268,\ 0.180,\ 0.067,\ 0.020$ (con $1,\ 8,\ 36,\ 135$ cerchi per anello).

**Distanza (slide 34, 37).**

$$
d_{\mathbb D}(u,v)=\mathrm{arcosh}\!\left(1+2\,\frac{\|u-v\|^2}{(1-\|u\|^2)(1-\|v\|^2)}\right).
$$

![distanza](./fig_poincare_distance.svg)

*Figura 6 — La distanza esplode verso il bordo.*

Con $v=0$: $d_{\mathbb D}(0,x)=\mathrm{arcosh}\Big(1+\dfrac{2\|x\|^2}{1-\|x\|^2}\Big)=2\,\mathrm{artanh}\,\|x\|$ (verificato numericamente: scarto $2\cdot10^{-14}$). Valori: $\|x\|=0.5\to1.099$, $0.9\to2.944$, $0.99\to5.293$, $0.999\to7.600$.

**[Aggiunta] Stessa distanza euclidea $0.10$, distanze iperboliche diverse**: $0.267$ a raggio $0.50$; $0.287$ a $0.55$; $0.373$ a $0.68$; **$1.035$ a $0.90$**. Perciò la crescita esponenziale della distanza con il raggio fa del raggio $\|\tilde h\|$ un **proxy dell'incertezza** (slide 37).

### 2.6 Spazio tangente, mappa esponenziale e logaritmica (slide 31–32, 36–37)

Lo spazio tangente in un punto è l'insieme delle direzioni tangenti alla varietà in quel punto, ha **geometria euclidea** e serve per definire direzioni e velocità (slide 31). Le due mappe (slide 32):

$$
\mathrm{Exp}_x(v)=x\oplus_c\Big(\tanh\!\Big(\frac{\lambda_x\|v\|}{2}\Big)\frac{v}{\|v\|}\Big),\qquad
\mathrm{Log}_x(y)=\frac{2}{\lambda_x}\,\mathrm{artanh}\big(\|-x\oplus_cy\|\big)\frac{-x\oplus_cy}{\|-x\oplus_cy\|}
$$

(con $c=1$, $\lambda_x=2/(1-\|x\|^2)$). In $x=0$ (slide 36–37; **mappatura uno a uno e conforme**: gli angoli sono preservati):

$$
\tilde h=\mathrm{Exp}_0^c(\tilde x)=\tanh\!\big(\sqrt c\,\|\tilde x\|\big)\frac{\tilde x}{\sqrt c\,\|\tilde x\|},\qquad
\mathrm{Log}_0^c(h)=\mathrm{artanh}\big(\sqrt c\,\|h\|\big)\frac{h}{\sqrt c\,\|h\|}.
$$

![exp log](./fig_exp_log.svg)

*Figura 7 — $\mathrm{Exp}_0$: cerchi del tangente → cerchi nella palla; effetto della curvatura $c$.*

**[Aggiunta] Saturazione.** $\tanh$ satura: $\|\tilde x\|=1,2,3,4,5$ finisce a raggio $0.7616,\ 0.9640,\ 0.9951,\ 0.9993,\ 0.9999$. Quindi embedding con norma tangente grande si schiacciano contro il bordo: è la causa dell'**instabilità numerica** del modello a palla (tabella §2.3). Con curvatura $c$ la palla ha raggio $1/\sqrt c$ (figura, pannello destro). Verifica: $\mathrm{Exp}_x(\mathrm{Log}_x(y))=y$ (errore $10^{-16}$).

---

## 3. Reti neurali iperboliche (slide 38–48)

### 3.1 HNN (slide 38–39)

Introdotte da **Ganea et al. (NeurIPS 2018)**: usano il modello a palla di Poincaré, formalizzano **tutte le operazioni di base** e propongono una **versione iperbolica della regressione logistica multinomiale (MLR)**; definiscono le prime reti di computer vision con spazi latenti iperbolici.

### 3.2 La MLR iperbolica (slide 40–42)

![mlr](./fig_hyp_mlr.svg)

*Figura 8 — MLR euclidea contro iperbolica (4 classi).*

**Interpretazione geometrica (slide 40).** I logit euclidei $Ax-b=(\langle a_k,x\rangle-b_k)_k$ sono **proporzionali a distanze con segno scalate dall'iperpiano**: la distanza con segno è $\dfrac{\langle a,x\rangle-b}{\|a\|}$. Lo stesso si può fare in altre geometrie, ma serve un modo di calcolare queste distanze.

**Formulazione iperbolica (slide 41).** Per ogni classe $k$: $p_k\in\mathbb D_c^n$ e $a_k\in T_{p_k}\mathbb D_c^n\setminus\{0\}$:

$$
p(y=k\mid x)\ \propto\ \exp\!\left(\frac{\lambda_{p_k}^c\,\|a_k\|}{\sqrt c}\ \sinh^{-1}\!\left(\frac{2\sqrt c\,\langle-p_k\oplus_cx,\ a_k\rangle}{\big(1-c\,\|-p_k\oplus_cx\|^2\big)\|a_k\|}\right)\right)
$$

Il termine nell'esponente è la **distanza con segno scalata** dall'iperpiano (**gyropiano**), cioè dalla geodetica per $p_k$ ortogonale ad $a_k$.

**[Aggiunta] Esempio numerico** ($c=1$, 4 classi con $p_k$ a raggio $0.55$ e $a_k$ radiale; punto $x=(0.2,0.1)$): logit $=[-2.339,\ -4.166,\ -4.804,\ -3.370]\Rightarrow p(y\mid x)=[0.624,\ 0.100,\ 0.053,\ 0.223]$. Per la classe 0 la distanza con segno è $-0.8156$, e $\lambda_{p}\|a\|\cdot(-0.8156)=-2.3387$, esattamente il logit.

**Uso (slide 42).** Pipeline tipica (Khrulkov et al., 2020): immagini → **backbone euclideo** → $\mathrm{Exp}_0$ → MLR iperbolica.

### 3.3 Layer lineari, attivazioni, convoluzioni (slide 43–46)

![layer](./fig_hnn_layers.svg)

*Figura 9 — I mattoni di una rete iperbolica.*

**Layer lineare (slide 43).** Non esiste la nozione di matrice nello spazio iperbolico; la soluzione di HNN (Shimizu et al., 2020):

$$
y=\mathrm{Exp}_0^c\big(A\,\mathrm{Log}_0^c(x)\big)\oplus_cb .
$$

**Attivazione (slide 44).** Si applica nello spazio tangente in 0 (non usa esplicitamente la geometria):

$$
f^{\otimes_c}(x):=\mathrm{Exp}_0^c\big(f(\mathrm{Log}_0^c(x))\big).
$$

**[Aggiunta] Esempio numerico** ($c=1$): $x=(0.3,0.4)$ ($\|x\|=0.5$), $A=\mathrm{diag}(1.5,0.5)$, $b=(0.2,-0.1)$:

$$\mathrm{Log}_0(x)=(0.3296,\,0.4394)\ \to\ A\,\mathrm{Log}_0(x)=(0.4944,\,0.2197)\ \to\ \mathrm{Exp}_0=(0.4512,\,0.2005)\ \to\ \oplus b:\ y=(0.5972,\,0.1415),$$

con $\|y\|=0.6138<1$: l'output resta nella palla.

**Convoluzione e $\beta$-concatenazione (slide 45–46, HNN++).** Si possono usare i layer lineari per definire le convoluzioni, ma la **concatenazione normale non funziona**. La soluzione è la **$\beta$-concatenazione**, che mantiene la media della norma degli ingressi: dati $\{x_i\in\mathbb B_c^{n_i}\}_{i=1}^N$ (con $n=\sum_in_i$):

1. nel tangente in 0: $x_i\mapsto v_i=\mathrm{Log}_0^c(x_i)$;
2. scala e concatena: $v:=\big(\beta_n\beta_{n_1}^{-1}v_1^\top,\dots,\beta_n\beta_{n_N}^{-1}v_N^\top\big)^\top$;
3. torna nella palla: $y=\mathrm{Exp}_0^c(v)$.

**[Nota]** Nel paper HNN++ i coefficienti sono $\beta_n=B(n/2,\,1/2)$ (funzione Beta): $\beta_1=\pi$, $\beta_2=2$, $\beta_4=4/3$.

### 3.4 Poincaré ResNet e libreria (slide 47–48)

Van Spengler et al. (2023) costruiscono una **ResNet completamente iperbolica**: sostituiscono layer lineari e convoluzioni con le versioni HNN++, la batch-norm con la versione di Lou et al. (2020), le skip-connection con la **somma di Möbius**. La libreria **HypLL** si installa con `pip install hypll` (GitHub: `maxvanspengler/hyperbolic_learning_library`).

---

## 4. Panorama del campo (slide 49–59)

![paradigmi](./fig_learning_paradigms.svg)

*Figura 10 — Tre modi di usare la geometria nel supervisionato.*

**Supervisionato (slide 52–55).**

| Paradigma | Cosa si fa | Riferimenti e vantaggi |
|---|---|---|
| **Sample-to-gyroplane** | regressione logistica iperbolica sopra le rappresentazioni | Khrulkov 2020, Guo 2022, Ghadimi Atigh 2022: classificazione gerarchica, robustezza, predizione strutturata |
| **Sample-to-prototype** | prototipi da (1) media dei campioni (few-shot) o (2) embedding gerarchici | Long 2020, Gao 2021; ideale con conoscenza gerarchica a priori e zero-shot |
| **Sample-to-sample** | avvicinare/allontanare coppie, come contrastivo e metric learning | Hyperbolic CLIP (Desai 2023), Hyperbolic ViT (Ermolov 2022): fine-grained e multimodale, anche su larga scala |

**Non supervisionato (slide 56–58).** Gli obiettivi SSL si trasferiscono naturalmente (Surís 2021; Franco 2023): rappresentazioni gerarchiche **senza etichette** e **quantificazione dell'incertezza**. In 3D (Chen 2020; Yue 2023): scene-oggetti, nuvole di punti e LiDAR hanno gerarchie e incertezza.

**Pro e contro (slide 59).** Più efficace per: apprendimento gerarchico, stima end-to-end dell'incertezza, few-sample, robustezza. Sfide aperte: reti **completamente iperboliche**, difficoltà computazionali, sviluppo open-source, apprendimento su larga scala e in bassa dimensione.

---

## 5. Da Euclide al deep learning iperbolico (slide 60–67)

### 5.1 Embedding iperbolici di immagini (slide 62)

Tre passi (Ermolov et al., 2022): (1) calcolare gli embedding con un **backbone** euclideo; (2) **mapparli** nella palla di Poincaré ($h=\mathrm{Exp}_0(\tilde x)$); (3) eseguire il **task downstream** con distanze/loss iperboliche.

### 5.2 Riemannian SGD (slide 63)

Bécigneul et al. introducono versioni riemanniane di vari ottimizzatori, basate sulla Riemannian SGD di Bonnabel (2013): connettono HNN e ottimizzatori e sono «**gli ottimizzatori da usare con le HNN**».

![rsgd](./fig_rsgd.svg)

*Figura 11 — RSGD contro SGD euclideo su $d_{\mathbb D}(x,t)^2$.*

**[Aggiunta] Formulazione.** Per la palla di Poincaré la metrica è $g_x=(\lambda_x)^2g^{E}$, quindi il gradiente riemanniano si ottiene riscalando quello euclideo, e il passo si fa con la mappa esponenziale:

$$
\nabla_R\mathcal L(x)=\frac{(1-\|x\|^2)^2}{4}\,\nabla_E\mathcal L(x),\qquad
x\leftarrow\mathrm{Exp}_x\!\big(-\eta\,\nabla_R\mathcal L(x)\big)\quad(c=1).
$$

Il passo **resta sulla varietà** e il fattore $(1-\|x\|^2)^2/4$ smorza il gradiente euclideo (che esplode verso il bordo).

**Esperimento** (script): minimizzare $\mathcal L=d_{\mathbb D}(x,t)^2$ da $x_0=(-0.6,0.3)$ a $t=(0.9,0.1)$ ($d_0=4.549$). Il gradiente analitico della distanza coincide con quello per differenze finite ($(-1.62698,-1.89814)$). **RSGD** ($\eta=0.3$) raggiunge $d<0.05$ in **5 passi**. L'**SGD euclideo con proiezione** sulla palla *non converge* per $\eta=0.2$ e $0.05$ (si blocca contro il bordo, $d\approx10.5$), converge lentamente per $\eta=0.01$ ($d=0.68$ dopo 150 passi) e solo con $\eta=0.002$ arriva a $d<0.05$ (passo 64).

### 5.3 Il raggio iperbolico (slide 64–65)

Surís et al. definiscono la prima rete con spazi latenti iperbolici per la **predizione di azioni** (saluti: *greeting, high five, handshake*): come nei prototipi, azioni simili sono vicine, con metric learning. Dopo di loro, vari lavori studiano la proprietà del raggio come **incertezza del modello**: un metodo semplice per valutarla permette al modello di **astenersi** se è troppo incerto.

### 5.4 Entailment cones (slide 66–67)

![coni](./fig_entailment_cones.svg)

*Figura 12 — Coni di entailment nella palla di Poincaré.*

Gli spazi iperbolici sono lo spazio giusto per alberi; tassonomie e gerarchie sono grafi ad albero. Ganea et al. (2018) propongono gli **entailment cones**: regioni coniche nella palla con **vertice** nell'embedding del concetto **genitore** $x$; l'**apertura dipende solo dalla norma** del genitore; tutti i concetti **figli** $y$ devono stare nel cono; si ottiene con metric learning, costringendo gli oggetti «implicati» a ruotare nella regione scelta.

Versione delle slide (modello iperboloide, MERU: Desai et al., 2023), con $x_{space}$ la parte spaziale:

$$
\mathrm{aper}(x)=\sin^{-1}\!\left(\frac{2K}{\sqrt c\,\|x_{space}\|}\right),\qquad
\mathcal L(x,y)=\mathrm{ext}(x,y)-\mathrm{aper}(x)
$$

(la loss è $0$ quando $y$ è nel cono).

**[Aggiunta] Versione nella palla di Poincaré** (Ganea et al.): semi-apertura $\psi(x)=\arcsin\!\Big(K\,\dfrac{1-\|x\|^2}{\|x\|}\Big)$ e loss $\max\big(0,\ \mathrm{ext}(x,y)-\psi(x)\big)$, con $\mathrm{ext}(x,y)$ l'angolo tra l'asse del cono (direzione radiale in $x$) e la geodetica $x\to y$ (cioè la direzione di $\mathrm{Log}_x(y)$). Con $K=0.15$: $\psi=27.1^\circ$ a raggio $0.30$ e $8.6^\circ$ a $0.62$: **più il genitore è vicino al bordo, più il cono è stretto** (radice al centro, foglie vicino al bordo). Nella figura, i punti campionati nel cono sono $197/2500$ (raggio $0.30$) e $26/2500$ e $19/2500$ (raggio $0.62$).

---

## 6. Le interpretazioni del raggio iperbolico (slide 68–73, 96)

![raggio](./fig_radius_meanings.svg)

*Figura 13 — Quattro letture del raggio $\|h\|$.*

- **Raggio → certezza** (slide 70–71): pesare i campioni nell'SSL con il raggio (Franco et al., ICLR'23) e rilevare anomalie con astensione se incerti (Flaborea et al., CVPRw'23): errore maggiore quando c'è più incertezza.
- **Raggio → gerarchia genitore-figlio** (slide 72–73): nella classificazione gerarchica le classi **genitore hanno raggio minore** (Ghadimi Atigh, CVPR'22); le gerarchie immagine-testo si impongono con una *entailment loss* (Desai, PMLR'23).
- **Raggio → complessità della classe** (HALO, slide 99–100, §9.1).
- **Raggio → complessità della scena** (Hyp2Nav, slide 111, §9.2).

**[Nota]** Il **segno** del legame dipende da come è addestrato il modello: in HYSP/HypAD raggio grande = più certo; in Hyp2Nav raggio **piccolo** = situazione più complessa (cioè più incerta); in HALO raggio più grande = **errore più grande**. Non è una proprietà universale.

---

## 7. HypAD: incertezza iperbolica per l'anomaly detection (slide 74–85)

![hypad](./fig_hypad.svg)

*Figura 14 — Pipeline di HypAD e perdita iperbolica.*

**Contesto (slide 74–78).** Applicazioni: esplorazione spaziale con rover (texture sconosciute), video-sorveglianza, finanza (frodi), sanità (isolamento sociale negli anziani), ispezione industriale. Due approcci: (i) **ricostruire la normalità** e confrontare input e ricostruzione; (ii) **vincolare la normalità in un'ipersfera** e misurare la distanza dal centro. Esempio con movimento di scheletri e GCN spaziali/temporali (slide 77).

**Baseline: TadGAN (Geiger et al., 2020; slide 79).** Con $\tilde x$ la ricostruzione e $C$ il critic dell'addestramento avversario:

$$
\epsilon_{recon}=\mathrm{Dist}(x,\tilde x),\qquad \text{anomalia}=\epsilon_{recon}\cdot C .
$$

**Proposta HypAD (slide 80–84).** *Fidarsi dell'errore di ricostruzione solo se si è certi del campione* ⇒ stimare l'incertezza dei campioni. Si mappano $x$ e $\tilde x$ nella palla con $\mathrm{Exp}$ (Ganea 2018; si ottengono $h$ e $\tilde h$) e si confrontano con la distanza di Poincaré:

$$
Z_{RE}(x)=\cosh^{-1}\!\left(1+2\,\frac{\|h-\tilde h\|^2}{(1-\|h\|^2)(1-\|\tilde h\|^2)}\right),\qquad
\text{anomalia}=\epsilon_{recon}\cdot C\cdot\|\tilde h\|.
$$

Due effetti (slide 81–82): c'è **esponenzialmente più volume** verso il bordo della palla e **la loss è esponenzialmente più grande a raggi grandi**.

**[Aggiunta] Numeri.** Con un errore euclideo fisso $\|h-\tilde h\|=0.05$ (punti allineati sul raggio), $Z_{RE}=0.100,\ 0.108,\ 0.129,\ 0.184,\ 0.251,\ 0.432,\ 0.719,\ 1.278$ per raggi $0,\ 0.3,\ 0.5,\ 0.7,\ 0.8,\ 0.9,\ 0.95,\ 0.98$: la stessa discrepanza pesa **$12.8$ volte di più** a raggio $0.98$ che nell'origine.

**Valutazione (slide 85).** Supera lo stato dell'arte sui benchmark di anomaly detection consolidati e su dataset medici (anomalie nelle attività quotidiane di anziani; CASAS).

---

## 8. HYSP: SSL *self-paced* con incertezza iperbolica (slide 86–93)

![hysp](./fig_hysp.svg)

*Figura 15 — HYSP e il fattore evidenziato nel gradiente.*

**Contesto (slide 87).** Apprendimento di rappresentazioni di **azioni su scheletri** (Franco, Mandica, Munjal, Galasso, ICLR'23). Lo stato dell'arte si basa su SkeletonCLR (Li et al., CVPR'21): due viste di un'azione si avvicinano ($z\to\hat z$), tutte le altre azioni si respingono ($z^-$), in spazio euclideo.

**Proposta (slide 88–89).** *I campioni più certi dovrebbero guidare di più l'apprendimento.* Si adotta **BYOL** (ramo online con predictor, ramo target con stop-gradient), si **mappa nello spazio iperbolico** e si usa la **loss di Poincaré**: l'embedding online $h$ deve avvicinarsi al target $\hat h$ e la spinta dipende dalla certezza di $\hat h$.

$$
\mathcal L_{poin}(h,\hat h)=\cosh^{-1}\!\left(1+2\,\frac{\|h-\hat h\|^2}{(1-\|h\|^2)(1-\|\hat h\|^2)}\right)
$$

$$
\nabla\mathcal L_{poin}(h,\hat h)=\frac{(1-\|h\|^2)^2}{2\sqrt{(1-\|h\|^2)(1-\|\hat h\|^2)+\|h-\hat h\|^2}}\left(\frac{h-\hat h}{\|h-\hat h\|}+\frac{h\,\|h-\hat h\|}{1-\|h\|^2}\right)
$$

La slide 90 sottolinea che il fattore con $(1-\|\hat h\|^2)$ (evidenziato) fa dipendere l'apprendimento dalla certezza: «più grande è il raggio di $\hat h$, più il target è certo, più forti sono i gradienti; i target più certi guidano di più l'apprendimento».

**[Aggiunta] Verifica numerica e precisazione.** (1) La formula di slide 90 è il **gradiente riemanniano**: coincide con $\frac{(1-\|h\|^2)^2}{4}\nabla_E\mathcal L$ calcolato per differenze finite (errore $2\cdot10^{-11}$). (2) Con $h=(0.6,0)$ e $\|h-\hat h\|=0.3$ fissa, il **fattore scalare** $\dfrac{(1-\|h\|^2)^2}{2\sqrt{\cdots}}$ passa da $0.250$ (target a raggio $0.30$) a $0.445$ (a $0.90$), cioè $\times1.78$: cresce con il raggio di $\hat h$, come dice la slide. (3) **Attenzione**: la *norma totale* del vettore gradiente, includendo la parentesi, è **costante** e vale $(1-\|h\|^2)/2=0.320$ (il gradiente riemanniano della distanza ha norma unitaria nella metrica). L'effetto self-paced si legge dunque come **peso relativo dei due termini** del gradiente (attrazione verso $\hat h$ contro termine radiale), oltre al fatto che la *loss* vale di più per target a raggio alto (stessa idea di §7). Le slide non danno ulteriori dettagli.

**Risultati (slide 91).** Migliore su quasi tutti i protocolli SSL su NTU60, NTU120, PKUMMD; su NTU60: **+1.4%** (linear), **+3.8%** (semi-supervised), **+2.4%** (fine-tuning).

**Dopo il training (slide 92–93).** L'incertezza appresa end-to-end rispetta l'intuizione: incertezza grande ⇔ errore di predizione maggiore (distanza coseno maggiore); **azioni ambigue** hanno incertezza più grande. Qualitativamente: a livello **inter-classe** i movimenti piccoli o ambigui hanno raggio piccolo; a livello **intra-classe** i movimenti ampi e non ambigui ottengono raggi più grandi.

---

## 9. Prospettive aperte sul raggio iperbolico (slide 94–114)

### 9.1 HALO: active learning per la segmentazione con domain shift (slide 95–101)

**Problema (slide 98).** *Active domain adaptation*: sorgente sintetica **GTA V**, target reale **Cityscapes**. Invece di annotare automaticamente tutti i pixel sorgente e adattare, si adatta il modello e si **etichettano manualmente pochi pixel** del target in più **round di labelling**. (Franco, Mandica, Kallidromitis, Guillory, Li, Darrell, Galasso; ICML'24.)

**Il raggio «sorprendente» (slide 99).** Si addestra un segmentatore allo stato dell'arte **senza imporre gerarchie**, con gli embedding dei pixel appresi tramite **MLR iperbolica** (§3.2). Si osserva che:

1. **non emerge** una gerarchia di oggetti;
2. il raggio **non** corrisponde all'incertezza del pixel/della classe;
3. il modello associa **raggi caratteristici a ciascuna classe**: le classi sono *compatte*.

**Interpretazione dai dati (slide 100).** Il raggio medio di classe è **correlato negativamente con l'accuratezza** (raggio maggiore ⇒ errore maggiore) e **negativamente con il numero di pixel selezionati** (più pixel etichettati ⇒ raggio minore). Quindi: **raggio → complessità della classe** (complessità intrinseca + scarsità di dati).

**[Nota]** Le slide non riportano valori numerici di correlazione né il criterio di selezione dei pixel: qui si riportano solo le tre osservazioni e la conclusione.

### 9.2 Hyp2Nav: navigazione tra la folla (slide 102–114)

![hyp2nav](./fig_hyp2nav.svg)

*Figura 16 — HyperPlanner e HyperCuriosity.*

**Motivazioni (slide 102–103).** Il robot deve essere **veloce** (raggiungere l'obiettivo nel minor tempo) e **sicuro** (ricalibrare dinamicamente il percorso rispetto agli ostacoli mobili). Vincoli: sistemi attuali con rappresentazioni di **alta dimensione** (collo di bottiglia computazionale) e **imprevedibilità** del comportamento umano (fallimenti della policy, richiesta di interpretabilità).

**Perché l'iperbolico (slide 104–105).** (1) Spazio di embedding conveniente per **grafi** (gli MDP: Cetin et al., 2023); (2) embedding efficaci a **bassa dimensione**; (3) **interpretabilità** migliore (il raggio).

**Formulazione (slide 106).** Stato dell'umano $i$: $s_h^i=(p_x^i,p_y^i,v_x^i,v_y^i,r)$; stato del robot: $s^r=(p_x,p_y,v_x,v_y,\theta,v_M,r)$; **azioni**: 16 direzioni, 5 velocità, [STOP] (quindi $16\times5+1=81$ azioni). Scenari: **Semplice** (train 5 / test 5 ostacoli), **Complesso** (10 / 10), **Complesso+** (10 / 20).

**Architettura (slide 107–108).**

- **HyperPlanner**: usa la mappa esponenziale per portare le rappresentazioni nello spazio iperbolico e un **h-MLP** per estrazione e raffinamento delle feature; sfrutta la geometria iperbolica per mantenere potere espressivo con **bassa dimensione** (calcolo efficiente) e la capacità di codificare **strutture gerarchiche**.
- **HyperCuriosity**: estende l'**Intrinsic Curiosity Module (ICM)** (forward e inverse network); calcola ricompense intrinseche dalla **discrepanza** tra la rappresentazione reale e quella **predetta** dello stato successivo, **in spazio iperbolico**; affina il compromesso esplorazione/sfruttamento.

**[Aggiunta]** Nella notazione di questa nota la ricompensa è una funzione crescente della distanza $d_{\mathbb D}(h_{t+1},\widehat h_{t+1})$ (le slide non danno la forma esatta).

**Raggio come incertezza dell'agente (slide 110–114).** Il raggio iperbolico è una misura **interpretabile** della certezza dell'agente e della complessità della situazione:

- **raggio piccolo** ⇒ situazione **più complessa**: più attenzione alle possibili collisioni, maggiore incertezza nella decisione;
- **raggio grande** ⇒ situazione più semplice: il percorso verso l'obiettivo è libero, alta confidenza;
- il modello predice correttamente le **intenzioni degli ostacoli** e anticipa i rischi di collisione.

Le slide 109 e 112–114 mostrano confronti qualitativi con SafeCrowdNav e Intrinsic-SGD3QN e la dinamica del raggio nelle scene complesse (dischi di Poincaré, probabilità per direzione).

---

## 10. Chiusura, riepilogo, collegamenti (slide 115–119)

### 10.1 Messaggi finali (slide 117)

- I dati visivi e le etichette sono spesso **gerarchici**: lo spazio euclideo **distorce** le gerarchie; lo spazio iperbolico è **compatto** e una geometria **naturale** per le gerarchie.
- La **stima dell'incertezza** è un obiettivo storico del ML; la geometria iperbolica la permette **end-to-end**.
- **Crescita esponenziale** dei paper nelle conferenze di CV/ML e molte sfide teoriche e sperimentali aperte.

Codice (slide 118): `paolomandica/hysp` e `aleflabo/HypAD`; HALO su `pinlab.org`; letture: Mettes et al. 2023 (survey), Ganea et al. 2018, Shimizu et al. 2021 (HNN++); crediti a Pascal Mettes, Max van Spengler, Yunhui Guo, Stella Yu (tutorial CVPR'23).

### 10.2 Formule chiave

| Concetto | Formula |
|---|---|
| Crescita (curv. $-1$) | circonferenza $2\pi\sinh r$, area $2\pi(\cosh r-1)$ |
| Somma di Möbius | $x\oplus_cy=\dfrac{(1+2c\langle x,y\rangle+c\|y\|^2)x+(1-c\|x\|^2)y}{1+2c\langle x,y\rangle+c^2\|x\|^2\|y\|^2}$ |
| Prodotto per scalare | $r\otimes_cx=\tfrac1{\sqrt c}\tanh(r\tanh^{-1}(\sqrt c\|x\|))\tfrac{x}{\|x\|}$ |
| Mappa esponenziale in 0 | $\mathrm{Exp}_0^c(\tilde x)=\tanh(\sqrt c\|\tilde x\|)\dfrac{\tilde x}{\sqrt c\|\tilde x\|}$ |
| Distanza | $d_{\mathbb D}(u,v)=\mathrm{arcosh}\Big(1+2\dfrac{\|u-v\|^2}{(1-\|u\|^2)(1-\|v\|^2)}\Big)$; $d_{\mathbb D}(0,x)=2\,\mathrm{artanh}\|x\|$ |
| MLR iperbolica | $\exp\!\Big(\frac{\lambda_{p_k}\|a_k\|}{\sqrt c}\sinh^{-1}\!\big(\frac{2\sqrt c\langle-p_k\oplus x,a_k\rangle}{(1-c\|-p_k\oplus x\|^2)\|a_k\|}\big)\Big)$ |
| Layer lineare | $y=\mathrm{Exp}_0^c(A\,\mathrm{Log}_0^c(x))\oplus_cb$ |
| Attivazione | $f^{\otimes_c}(x)=\mathrm{Exp}_0^c(f(\mathrm{Log}_0^c(x)))$ |
| RSGD | $\nabla_R=\frac{(1-\|x\|^2)^2}{4}\nabla_E$; $x\leftarrow\mathrm{Exp}_x(-\eta\nabla_R)$ |
| Cono (MERU) | $\mathrm{aper}(x)=\sin^{-1}\big(\tfrac{2K}{\sqrt c\|x_{space}\|}\big)$ |
| HypAD | anomalia $=\epsilon_{recon}\cdot C\cdot\|\tilde h\|$; $Z_{RE}=d_{\mathbb D}(h,\tilde h)$ |
| HYSP | $\mathcal L_{poin}=d_{\mathbb D}(h,\hat h)$, gradiente con fattore $\frac{(1-\|h\|^2)^2}{2\sqrt{\cdots}}$ |

![mappa](./fig_landscape_hyp.svg)

*Figura 17 — Mappa dei metodi: cosa è iperbolico e come si legge il raggio.*

### 10.3 Quando usare cosa

| Situazione | Scelta | Motivo |
|---|---|---|
| Etichette con **tassonomia** nota | MLR iperbolica / prototipi gerarchici | la gerarchia entra nella geometria |
| Pochi campioni, gerarchia a priori, zero-shot | sample-to-prototype | prototipi da embedding gerarchici |
| Serve una **misura di incertezza** gratuita | raggio $\|h\|$ (HYSP, HypAD) | proxy end-to-end, nessun modulo extra |
| Anomaly detection con ricostruzione | HypAD | pesa l'errore con la certezza |
| SSL con campioni di qualità diversa | HYSP (self-paced) | i target certi guidano di più |
| Embedding a bassa dimensione di grafi/MDP | HNN, Hyp2Nav | la crescita esponenziale compensa le poche dimensioni |
| Reti molto profonde, stabilità numerica critica | **attenzione**: modello a palla instabile | valutare l'iperboloide o il clipping |

### 10.4 Collegamenti con le note precedenti

- **Nota 1** (softmax, cross-entropy): la MLR iperbolica è una softmax i cui logit sono **distanze con segno dai gyropiani**.
- **Nota 2** (training): gli ottimizzatori iperbolici sono la versione riemanniana di SGD/Adam; la normalizzazione richiede una versione iperbolica (Lou et al.).
- **Note 3–4** (sequenze, Transformer): l'embedding finale di un ViT può essere mappato nella palla con $\mathrm{Exp}_0$ (Hyperbolic ViT, Ermolov 2022).
- **Nota 5** (segmentazione): HALO usa pixel embedding iperbolici per segmentazione semantica.
- **Nota 6** (SSL): HYSP è un **BYOL iperbolico** (predictor, momentum, stop-gradient) con loss di Poincaré; il contrastivo iperbolico sample-to-sample riprende la formulazione InfoNCE con $d_{\mathbb D}$ al posto della similarità coseno.

### 10.5 Come si collega tutto

```
Gerarchie e incertezza ──► spazio euclideo troppo "stretto" (crescita lineare)
        │
        ▼
Geometria iperbolica (curvatura -c) ── 4 modelli ── palla di Poincaré
   ├─ operazioni: Möbius ⊕, ⊗  (gyrovector space)
   ├─ Exp_x / Log_x  (tangente euclideo <-> varieta')
   └─ distanza d_D, volume esponenziale  ──► raggio ||h|| = proxy dell'incertezza
        │
        ▼
Reti iperboliche: HNN (MLR, lineare, attivazione) -> HNN++ (β-concat, ResNet)
   + ottimizzatori riemanniani (RSGD)
        │
        ▼
Supervisionato: gyroplane / prototype / sample-to-sample     Non sup.: SSL, 3D
        │
        ▼
Interpretazioni del raggio:  certezza (HypAD, HYSP) · gerarchia (cones)
                             complessità classe (HALO) · complessità scena (Hyp2Nav)
```

### 10.6 Esercizi (con soluzione)

1. **Distanza dall'origine.** Quanto vale $d_{\mathbb D}(0,x)$ con $\|x\|=0.9$? *Sol.*: $2\,\mathrm{artanh}(0.9)=2.944$ (euclidea: $0.9$).
2. **Crescita.** Circonferenza di raggio $3$ in $\mathbb R^2$ contro curvatura $-1$? *Sol.*: $2\pi\cdot3=18.8$ contro $2\pi\sinh3=62.9$.
3. **Non commutatività.** Calcola $a\oplus b$ e $b\oplus a$ per $a=(0.5,0)$, $b=(0,0.5)$. *Sol.*: denominatore $1+0+0.25\cdot0.25=1.0625$; $a\oplus b=\frac{1.25\,(0.5,0)+0.75\,(0,0.5)}{1.0625}=(0.588,0.353)$; $b\oplus a=(0.353,0.588)$.
4. **Layer lineare.** Con $x=(0.3,0.4)$, $A=\mathrm{diag}(1.5,0.5)$, $b=(0.2,-0.1)$ calcola $y$. *Sol.*: $\mathrm{Log}_0(x)=\mathrm{artanh}(0.5)\,(0.6,0.8)=0.5493\,(0.6,0.8)$; $A$: $(0.4944,0.2197)$; $\mathrm{Exp}_0$: $(0.4512,0.2005)$; $\oplus b$: $(0.5972,0.1415)$.
5. **Saturazione.** Dove finisce $\|\tilde x\|=5$ con $c=1$? Con $c=4$? *Sol.*: $\tanh5=0.99991$ (praticamente sul bordo $1$); con $c=4$ la palla ha raggio $1/\sqrt4=0.5$ e $\tanh(2\cdot5)/2=0.5000$.
6. **Cono.** $K=0.15$, genitore a raggio $0.6$ (Poincaré): semi-apertura? *Sol.*: $\psi=\arcsin(0.15\cdot0.64/0.6)=\arcsin(0.16)=9.2^\circ$.
7. **RSGD.** Per $\|x\|=0.9$ di quanto riscala il gradiente euclideo? *Sol.*: $(1-0.81)^2/4=0.009$ (smorza di oltre $100\times$).
8. **Gradiente HYSP.** Qual è la norma (euclidea) del gradiente riemanniano $\nabla\mathcal L_{poin}$ con $\|h\|=0.6$? *Sol.*: $(1-\|h\|^2)/2=0.32$, indipendente da $\hat h$ (verificato numericamente): l'effetto del target sta nel peso relativo dei due termini e nel valore della loss.

### 10.7 File generati

- `nota7_hyperbolic_learning.md` — questa nota.
- `genera_figure_hyperbolic.py` — script con **tutto** il codice delle figure (17 SVG): libreria di geometria di Poincaré ($\oplus$, $\otimes$, $\mathrm{Exp}$, $\mathrm{Log}$, distanza, geodetiche, gyropiani, coni, MLR, gradienti) e figure calcolate con quella. Eseguendolo si riscrivono gli `.svg` nella stessa cartella e si stampano i numeri citati nella nota. Richiede solo `numpy` e `matplotlib`; formule in sintassi LaTeX con font Computer Modern.
- `fig_*.svg` — le figure referenziate nel testo: `fig_exponential_growth`, `fig_tree_embedding`, `fig_curvature_models`, `fig_poincare_disk`, `fig_poincare_distance`, `fig_mobius`, `fig_exp_log`, `fig_hyp_mlr`, `fig_hnn_layers`, `fig_rsgd`, `fig_learning_paradigms`, `fig_entailment_cones`, `fig_hypad`, `fig_hysp`, `fig_radius_meanings`, `fig_hyp2nav`, `fig_landscape_hyp`.
