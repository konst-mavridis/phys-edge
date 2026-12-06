παμ### 1. Συνάρτηση `generate_environment` (Περιβαλλοντικό Μοντέλο)

| Μαθηματική Πράξη / Τύπος | Εξίσωση | Μεταβλητές Εισόδου | Αποτέλεσμα & Φυσική Σημασία |
| --- | --- | --- | --- |
| **Γραμμική Κλιμάκωση Χρόνου** | $t_{\text{hours}} = i \cdot \frac{\Delta t}{3600}$ | $i \in [0, N-1]$ (βήμα), $\Delta t = 300\text{ s}$ | Μετατρέπει τον ακέραιο δείκτη βήματος σε συνεχόμενο χρόνο σε **ώρες** ($0.0, 0.0833, \dots$). |
| **Ημερήσιος Αρμονικός Κύκλος** (*Diurnal Oscillation*) | $D(t) = -\cos\left(\frac{2\pi(t_{\text{hours}} - 6)}{24}\right)$ | $t_{\text{hours}}$ (ώρες) | Αδιάστατο κύμα στο $[-1, 1]$ με περίοδο $24\text{ h}$, ελάχιστο στις 06:00 και μέγιστο στις 18:00. |
| **Συνοπτικό Κύμα Καιρού** (*Synoptic Wave*) | $S(t) = \sin\left(\frac{2\pi \cdot t_{\text{hours}}}{24 \times 5.5}\right)$ | $t_{\text{hours}}$ (ώρες) | Αδιάστατο κύμα περιόδου $5.5$ ημερών που προσομοιώνει εναλλαγές θερμών/ψυχρών ημερών. |
| **Γραμμικός Συνδυασμός + Gaussian Θόρυβος** | $T_{\text{air}}(t) = 20 + 4.5 D(t) + 2.0 S(t) + \mathcal{N}(0, 0.2^2)$ | $D(t), S(t)$, τυχαίος θόρυβος $\sigma=0.2$ | Θερμοκρασία αέρα $T_{\text{air}}$ σε **$^\circ\text{C}$**. |
| **Αποκοπή Ορίων** (*Clamping / Clipping*) | $RH(t) = \operatorname{clip}\big(62 - 14 D(t) - 5 S(t) + \mathcal{N}(0, 1), 25, 95\big)$ | $D(t), S(t)$, θόρυβος $\sigma=1.0$ | Σχετική υγρασία αέρα σε **$\%$**, αυστηρά περιορισμένη στο $[25\%, 95\%]$. |
| **Πράξη Υπολοίπου** (*Modulo*) | $h = t_{\text{hours}} \bmod 24$ | $t_{\text{hours}}$ (ώρες) | Η ώρα της ημέρας στο $[0, 24)$ ανεξάρτητα από τη μέρα του πειράματος. |
| **Ημιτονοειδής Ηλιακή Καμπύλη με Εκθέτη** | $L(t) = 45000 \cdot \left[\sin\left(\frac{\pi(h - 6.5)}{12}\right)\right]^{1.3} \cdot C(t)$ | $h \in [6.5, 18.5]$, συντελεστής νέφωσης $C(t) \in [0.2, 1]$ | Ένταση φωτισμού σε **$\text{lux}$** ($\ge 0$), μηδενική τη νύχτα. |

---

### 2. Συνάρτηση `simulate_pot` (Υδρολογικό & Φυσικό Μοντέλο)

#### Α. Υπολογισμός Ατμοσφαιρικής Ζήτησης & Φωτός

| Μαθηματική Πράξη / Τύπος | Εξίσωση | Μεταβλητές Εισόδου | Αποτέλεσμα & Φυσική Σημασία |
| --- | --- | --- | --- |
| **Εξίσωση Tetens** (*Saturated Vapor Pressure*) | $e_s(T) = 0.6108 \cdot \exp\left(\frac{17.27 \cdot T_{\text{air}}}{T_{\text{air}} + 237.3}\right)$ | $T_{\text{air}}$ ($^\circ\text{C}$) | Πίεση κορεσμένων υδρατμών στον αέρα σε **$\text{kPa}$**. |
| **Έλλειμμα Τάσης Υδρατμών** (*Vapor Pressure Deficit - VPD*) | $\text{VPD} = \max\left(0,\; e_s(T) \cdot \left(1 - \frac{RH}{100}\right)\right)$ | $e_s(T)$ ($\text{kPa}$), $RH$ ($\%$) | Η «ξηραντική δύναμη» του αέρα σε **$\text{kPa}$**. Όσο μεγαλύτερο το VPD, τόσο πιο γρήγορα εξατμίζεται το νερό. |
| **Κανονικοποίηση** (*Min-Max Normalization*) | $L_{\text{norm}} = \operatorname{clip}\left(\frac{\text{lux}}{45000}, 0, 1\right)$ | $\text{lux}$ ($\text{lx}$) | Αδιάστατη ένταση φωτός στο $[0, 1]$ ώστε να συνδυάζεται γραμμικά με το VPD. |

#### Β. Κρυφές Καταστάσεις & Μη-Μοντελοποιημένη Φυσική (Unmodeled Physics)

| Μαθηματική Πράξη / Τύπος | Εξίσωση | Μεταβλητές Εισόδου | Αποτέλεσμα & Φυσική Σημασία |
| --- | --- | --- | --- |
| **Εκθετικός Κινητός Μέσος** (*1st-Order Low-Pass Filter / IIR*) | $T_{\text{soil}, t} = 0.96\, T_{\text{soil}, t-1} + 0.04\, T_{\text{air}, t}$ | Προηγούμενη $T_{\text{soil}}$, τρέχουσα $T_{\text{air}}$ ($^\circ\text{C}$) | Θερμοκρασία εδάφους σε **$^\circ\text{C}$** με χρονική υστέρηση (~2 ώρες αδράνεια). |
| **Τετραγωνικός Θερμικός Παράγοντας** (*Quadratic Perturbation*) | $\Phi_{\text{soil}} = 1 + 0.0025 \cdot (T_{\text{soil}} - 20)^2$ | $T_{\text{soil}}$ ($^\circ\text{C}$) | Αδιάστατος πολλαπλασιαστής ($>1$) που αυξάνει ελαφρώς την εξάτμιση όταν το χώμα ζεσταίνεται/ψύχεται από τους $20^\circ\text{C}$ *(Unmodeled term #2)*. |
| **Γραμμική Δεξαμενή 1ης Τάξης** (*Exponential Decay Reservoir*) | $q_{\text{inf}} = \frac{k_{\text{inf}}}{N_{\text{sub}}} \cdot W_{\text{surf}}$ | $W_{\text{surf}}$ ($\text{mm}$), $k_{\text{inf}}=0.30$, $N_{\text{sub}}=5$ | Ροή νερού σε **$\text{mm/min}$** που κατεβαίνει από την επιφάνεια στο χώμα *(Unmodeled term #1 — infiltration lag)*. |

#### Γ. Ισοζύγιο Μάζας Νερού (Water Balance ODE)

| Μαθηματική Πράξη / Τύπος | Εξίσωση | Μεταβλητές Εισόδου | Αποτέλεσμα & Φυσική Σημασία |
| --- | --- | --- | --- |
| **Συνάρτηση Softplus** (*Smooth ReLU*) | $E_p = 0.045 \cdot \ln\big(1 + \exp(a_0 + a_1 \text{VPD} + a_2 L_{\text{norm}})\big)$ | $\text{VPD}, L_{\text{norm}}$, σταθερές $a_0, a_1, a_2$ | Δυνητική εξάτμιση $E_p$ σε **$\text{mm}$ ανά 5λεπτο** (πάντα θετική και παραγωγίσιμη). |
| **Κλιμακωτή Συνάρτηση Καταπόνησης** (*Power-Law Stress Function*) | $f(\theta) = \left[\operatorname{clip}\left(\frac{\theta - \theta_r}{\theta_{fc} - \theta_r}, 0, 1\right)\right]^p$ | $\theta, \theta_r=0.06, \theta_{fc}=0.30, p=1.4$ | Αδιάστατος συντελεστής στο $[0, 1]$ που μειώνει την εξάτμιση καθώς στεγνώνει το χώμα. |
| **Πραγματική Εξάτμιση** (*Actual Evaporation*) | $E = \frac{E_p}{N_{\text{sub}}} \cdot f(\theta) \cdot \Phi_{\text{soil}}$ | $E_p, f(\theta), \Phi_{\text{soil}}$ | Απώλεια νερού λόγω εξάτμισης σε **$\text{mm}$ ανά υπο-βήμα**. |
| **Γραμμική Αποστράγγιση Κατωφλίου** (*Threshold Drainage*) | $D = \frac{k_d}{N_{\text{sub}}} \cdot \max(0, \theta - \theta_{fc}) \cdot Z$ | $\theta, \theta_{fc}, k_d=0.035, Z=150\text{ mm}$ | Απώλεια νερού από τον πάτο της γλάστρας σε **$\text{mm}$** όταν ξεπεραστεί το *field capacity*. |
| **Αριθμητική Ολοκλήρωση Euler** (*Forward Euler Sub-stepping*) | $\theta_{k+1} = \operatorname{clip}\left(\theta_k + \frac{q_{\text{inf}} - E - D}{Z},\; \theta_r,\; \theta_{\text{sat}}\right)$ | $q_{\text{inf}}, E, D$ ($\text{mm}$), $Z$ ($\text{mm}$) | Η ενημερωμένη **ογκομετρική υγρασία εδάφους $\theta_{\text{true}}$** ($\text{m}^3/\text{m}^3$) εντός $[\theta_r, \theta_{\text{sat}}]$. |
| **Προσθετικός Λευκός Θόρυβος** (*Additive White Gaussian Noise - AWGN*) | $\theta_{\text{raw}} = \operatorname{clip}\big(\theta_{\text{true}} + \mathcal{N}(0, \sigma^2),\; 0,\; 0.60\big)$ | $\theta_{\text{true}}$, $\sigma \in \{0.005, 0.012\}$ | Η θορυβώδης μέτρηση του capacitive αισθητήρα σε **$\text{m}^3/\text{m}^3$**. |
