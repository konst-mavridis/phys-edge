## WATYIELD (Fahey et al., 2004) — Lumped Water Balance
- **Physics Model:** ΔS = P - E - Q (lumped conceptual model). Επιβεβαιώνει ότι η εξάτμιση από γυμνό έδαφος (bare ground) ελέγχεται είτε από τον καιρό είτε από το διαθέσιμο νερό (E = Ep * f(θ)) και η αποστράγγιση ξεκινά πάνω από το field capacity (θ_fc).
- **Coupling:** Κανένα (καθαρά φυσικό/εννοιολογικό μοντέλο).
- **Time step:** Daily (πολύ αργό για real-time sensor dynamics).
- **Gap για το PHYS-EDGE:** (1) Δεν μοντελοποιεί sub-hourly δυναμική (5-min sampling), (2) Αγνοεί μη-γραμμικά φαινόμενα διήθησης (infiltration excess) τα οποία θα αναλάβει το Residual MLP μας, (3) Δεν αντιμετωπίζει sensor noise/drift.

## Bandai & Ghezzehei (2021) — PINNs with Monotonicity Constraints for Richards Equation (Water Resources Research)
- **Physics Model:** 1D Richardson-Richards PDE (RRE) με 3 συνδεδεμένα feedforward NNs (matric potential ψ, hydraulic conductivity K, water content θ) και Automatic Differentiation.
- **Coupling:** Pure PINN — η φυσική μπαίνει μόνο ως PDE residual στη loss function, χωρίς ξεχωριστό baseline physical solver.
- **Key Finding:** Η επιβολή μονοτονικότητας (nonnegative weights) είναι κρίσιμη για να μην καταρρέει το μοντέλο στον θόρυβο των αισθητήρων (σ = 0.005–0.02). Αποτυγχάνει όμως σε απότομες μεταβολές (π.χ. έντονη άρδευση) και στα άκρα (πολύ ξηρό/πολύ υγρό).
- **Limitations / Gap για το PHYS-EDGE:** (1) Απαιτεί πυκνό array 10 αισθητήρων βάθους ανά 2 cm, (2) Τεράστιο υπολογιστικό κόστος εκπαίδευσης (350k iterations) και ακατάλληλο για real-time microcontroller inference, (3) Δεν αντιμετωπίζει sensor drift/anomalies.

## Yang et al. (2024) — Combining Physical Hydrological Model with Explainable ML for Water Balance Assessment (Water, MDPI)
- **Physics Model:** SEGSWAT+ (semi-distributed hydrological water-balance model με βελτιωμένη εξίσωση εξάτμισης/εξάχνωσης βάσει VPD).
- **Coupling:** Residual Learning — το ML μοντέλο εκπαιδεύεται να προβλέπει το σφάλμα του φυσικού μοντέλου (Q_res = Q_obs - Q_sim) και διορθώνει τους επιμέρους όρους του water balance (ΔSW, ET).
- **Key Finding:** Η διόρθωση μέσω residuals μείωσε το σφάλμα στο ΔSW από ~14% σε ~9% και στο ET από 8.7% σε 5.5%. Επίσης επιβεβαιώνεται ότι σε λίγα δεδομένα τα μεγάλα νευρωνικά δίκτυα (180k παράμετροι) κάνουν overfit.
- **Limitations / Gap για το PHYS-EDGE:** (1) Δουλεύει σε μηνιαίο βήμα και κλίμακα λεκάνης απορροής (όχι sub-hourly sensor dynamics), (2) Δεν ενσωματώνει physics/bounds constraints μέσα στη loss function του NN, (3) Δεν τρέχει σε resource-constrained edge hardware και δεν ανιχνεύει sensor drift/anomalies.