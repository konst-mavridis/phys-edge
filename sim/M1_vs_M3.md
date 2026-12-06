Χαρακτηριστικό,M1 (SoilWaterPhysics),M3 (HybridSoilModel)
Εξίσωση Βήματος,Καθαρό ισοζύγιο μάζας: θt+1​=Fphys​(⋅),Προσθετική διόρθωση: θt+1​=Fphys​(⋅)+gNN​(xt​)
Είσοδοι Αισθητήρων,"Υγρασία, Πότισμα, VPD, Φως (4 μεταβλητές)",Προσθέτει Θερμοκρασία & Μνήμη Ποτίσματος irr_cum (6 μεταβλητές)
Πρωτόκολλο Training,"1 στάδιο (500 epochs, Adam lr=0.02)",2 στάδια: Frozen Physics Warm-up (150 ep) + Joint Fine-Tuning (150 ep)
Συνάρτηση Κόστους,Απλό Trajectory MSE,Trajectory MSE + Residual Penalty + Geometric Prior (Z≈150 mm)
Συμπεριφορά Z,Διογκώνεται στα 198.8 mm (parameter compensation),Επιστρέφει προς τα 191.7 mm καθώς το MLP απορροφά το infiltration lag
Test RMSE (1h / 6h),0.01204 / 0.01181,0.01167 / 0.01147 (βελτίωση σε βραχύ/μεσαίο ορίζοντα)