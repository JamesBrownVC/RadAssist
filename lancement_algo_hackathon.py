from dcm_seg_nodules import extract_seg

seg_path = extract_seg("C:\\Users\\coren\\MonDrive\\HackathonCentraleLyon\\RadAssist\\input\\PATIENT_FOLDER\\17A76C2A 17A76C2A\\98426752 TC TRAX\\CT 1.25mm Pulmn", output_dir="results")
print(f"SEG saved to: {seg_path}")